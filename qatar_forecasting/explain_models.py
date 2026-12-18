"""Explain frozen Qatar demand models using native CatBoost SHAP.

Run from repository root:
    python -m qatar_forecasting.explain_models
Optional:
    python -m qatar_forecasting.explain_models --sample-hours 80

Explanation uses validation rows only, after final-test evaluation.
It never refits models, changes selection or changes test scores.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from . import config as c
from .select_models import (
    ROOT, EVAL, MANIFEST, MODES, require, sha256,
    read_json, write_json, relative,
)

FINAL_REPORT = EVAL / "final_test" / "final_test_report.json"
OUT = EVAL / "explainability"
KEYS = ["origin_timestamp", "target_timestamp", "zone_id", "zone_name", "split"]
SEED = 42


def feature_group(feature, policy):
    """Conservative provenance-based grouping; don't guess ambiguous domains."""
    if feature == "zone_code":
        return "Zone identity"
    if feature.startswith("origin_"):
        return "Demand history"
    if feature.startswith("target_"):
        raw = feature.removeprefix("target_")
        if raw in policy["weather_dependent_features"]:
            return "Environmental context"
        if raw in policy["fixed_context_forecast_candidates"]:
            return "Fixed context (calendar / cultural / geography)"
    return "Other / review"


def load_sample(item, sample_hours):
    path = ROOT / item["dataset"]
    require(sha256(path) == item["dataset_sha256"], f"Dataset changed: {path}")
    features = item["feature_columns"]
    require(len(features) == len(set(features)), "Duplicate features")
    require(not set(features).intersection(KEYS + ["target_demand", "demand_count"]),
            "Metadata/target included in features")
    data = pd.read_parquet(
        path, columns=KEYS + features, filters=[("split", "==", "validation")]
    )
    require(data["split"].eq("validation").all(), "Non-validation rows detected")
    require(len(data) == item["split_counts"]["validation"], "Validation count mismatch")
    require(not data.duplicated(["origin_timestamp", "zone_id"]).any(), "Duplicate keys")
    for col in ("origin_timestamp", "target_timestamp"):
        data[col] = pd.to_datetime(data[col], errors="raise")
    require(not data[KEYS].isna().any().any(), "Missing sample metadata")
    require(data["target_timestamp"].sub(data["origin_timestamp"]).eq(
        pd.Timedelta(hours=item["horizon"])).all(), "Wrong forecast horizon")
    panels = data.groupby("target_timestamp")["zone_id"].agg(["size", "nunique"])
    require(panels["size"].eq(5).all() and panels["nunique"].eq(5).all(),
            "Incomplete five-zone validation panels")
    require(data["zone_id"].nunique() == 5, "Unexpected zone count")
    timestamps = panels.index.sort_values()
    require(len(timestamps) > 0, "No validation timestamps")
    # Same seed + same hourly inventory = identical sample across paired modes.
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(timestamps), size=min(sample_hours, len(timestamps)), replace=False)
    chosen = timestamps.take(np.sort(idx))
    sample = data.loc[data["target_timestamp"].isin(chosen)].sort_values(
        ["target_timestamp", "zone_id", "origin_timestamp"]).reset_index(drop=True)
    require(len(sample) == 5 * len(chosen), "Sample row count mismatch")
    x = sample[features].astype(float)
    require(np.isfinite(x.to_numpy()).all(), "Non-finite explanation input")
    return sample, x


def load_model(item):
    require(item["model"] == "catboost" and item["artifact"] is not None,
            "This explainer supports selected CatBoost checkpoints only")
    path = ROOT / item["artifact"]
    require(sha256(path) == item["artifact_sha256"], f"Model changed: {path}")
    bundle = joblib.load(path)  # Trusted project-generated artifact only.
    for field, expected in (
        ("mode", item["mode"]), ("horizon", item["horizon"]),
        ("model_name", item["model"]), ("synthetic_only", True),
        ("training_data_sha256", item["dataset_sha256"]),
    ):
        require(bundle.get(field) == expected, f"Checkpoint metadata mismatch: {field}")
    require(list(bundle["feature_columns"]) == item["feature_columns"],
            "Feature order changed")
    require(bool(bundle.get("optimized", False)) == (item["version"] == "optimized"),
            "Model version changed")
    return bundle["model"]


def explain(model, x, threads):
    from catboost import Pool

    pool = Pool(x)
    # Last column of CatBoost's native SHAP result is the expected value.
    result = np.asarray(model.get_feature_importance(
        data=pool, type="ShapValues", thread_count=threads
    ), dtype=float)
    require(result.shape == (len(x), x.shape[1] + 1), "Unexpected SHAP output shape")
    require(np.isfinite(result).all(), "Non-finite SHAP output")
    values, base = result[:, :-1], result[:, -1]
    # Native SHAP is additive in the raw model formula, not necessarily
    # in demand units. CatBoost's default output for Poisson/Tweedie
    # is exp(raw), which was the source of the previous mismatch.
    raw = np.asarray(model.predict(x, prediction_type="RawFormulaVal",
                                   thread_count=threads), dtype=float).reshape(-1)
    demand = np.asarray(model.predict(x, thread_count=threads), dtype=float).reshape(-1)
    require(raw.shape == demand.shape == (len(x),) and
            np.isfinite(raw).all() and np.isfinite(demand).all(), "Invalid predictions")
    loss = str(model.get_all_params().get("loss_function", "unknown"))
    log_link = loss.split(":", 1)[0] in {"Poisson", "Tweedie"}
    scale = "log expected demand" if log_link else "raw demand"
    expected_demand = np.exp(raw) if log_link else raw
    require(np.allclose(expected_demand, demand, rtol=1e-6, atol=1e-5),
            f"Unexpected CatBoost prediction link: {loss}")
    reconstructed = base + values.sum(axis=1)
    error = float(np.max(np.abs(raw - reconstructed)))
    require(np.allclose(reconstructed, raw, rtol=1e-6, atol=1e-5),
            f"SHAP raw-formula additivity check failed: {error}; loss={loss}")
    return values, base, raw, demand, error, loss, scale


def importance_frame(values, features, policy):
    result = pd.DataFrame({
        "feature": features,
        "group": [feature_group(f, policy) for f in features],
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_signed_shap": values.mean(axis=0),
    })
    total = float(result["mean_abs_shap"].sum())
    result["importance_share_pct"] = (
        100.0 * result["mean_abs_shap"] / total if total > 0 else 0.0
    )
    return result.sort_values(["mean_abs_shap", "feature"], ascending=[False, True]).reset_index(drop=True)


def run(sample_hours=120, threads=4):
    require(sample_hours >= 1 and threads >= 1, "Sample hours and threads must be positive")
    selection = read_json(MANIFEST)
    final = read_json(FINAL_REPORT)
    require(selection.get("validation_status") == "PASS", "Selection did not pass")
    require(selection.get("test_evaluated") is False, "Unexpected selection test status")
    require(final.get("validation_status") == "PASS" and final.get("test_evaluated") is True,
            "Final test evaluation must pass first")
    require(sha256(MANIFEST) == final["selection_manifest_sha256"],
            "Selected manifest differs from final test")
    require(selection.get("synthetic_only") is True and final.get("synthetic_only") is True,
            "Expected a synthetic-only experiment")
    expected = {(m, int(h)) for m in MODES for h in c.HORIZONS}
    selected = selection["selected_models"]
    require(len(selected) == len(expected) and
            {(i["mode"], i["horizon"]) for i in selected} == expected,
            "Unexpected selected model inventory")
    policy = read_json(c.POLICY)
    for col in ("fixed_context_forecast_candidates", "weather_dependent_features"):
        require(col in policy, f"Missing feature policy: {col}")

    import plotly.express as px

    OUT.mkdir(parents=True, exist_ok=True)
    paired = {}
    global_results, group_results, local_results, zone_results, sample_rows, summaries = [], [], [], [], [], []
    outputs = []

    for item in selected:
        mode, horizon = item["mode"], int(item["horizon"])
        task = f"{mode}_h{horizon}"
        print(f"Explaining {task} ({item['version']})...", flush=True)
        sample, x = load_sample(item, sample_hours)
        val_end = pd.Timestamp(selection["validation_end_exclusive"])
        train_end = pd.Timestamp(selection["train_end_exclusive"])
        require(sample["origin_timestamp"].ge(train_end).all() and
                sample["target_timestamp"].lt(val_end).all(), "Validation boundary mismatch")
        if horizon in paired:
            require(sample[KEYS].equals(paired[horizon]), "Paired validation samples differ")
        else:
            paired[horizon] = sample[KEYS].copy()
        model = load_model(item)
        values, base, raw, demand, error, loss, scale = explain(model, x, threads)
        features = list(x.columns)
        common = dict(mode=mode, horizon=horizon, model=item["model"], version=item["version"],
                      task=task, loss_function=loss, shap_scale=scale)
        imp = importance_frame(values, features, policy)
        imp.insert(0, "rank", np.arange(1, len(imp) + 1))
        global_results.append(imp.assign(**common))
        groups = imp.groupby("group", as_index=False).agg(
            feature_count=("feature", "size"),
            mean_abs_shap_sum=("mean_abs_shap", "sum"),
            importance_share_pct=("importance_share_pct", "sum"),
        )
        group_results.append(groups.assign(**common))

        for zone_name, index in sample.groupby("zone_name").groups.items():
            zone_imp = importance_frame(values[np.asarray(index)], features, policy)
            zone_imp.insert(0, "rank", np.arange(1, len(zone_imp) + 1))
            zone_results.append(zone_imp.assign(zone_name=zone_name, **common))

        sample_keys = sample[KEYS].assign(
            **common, expected_value=base, raw_prediction=raw, demand_prediction=demand,
            clipped_prediction=np.maximum(demand, 0.0),
            shap_sum=values.sum(axis=1), synthetic_only=True,
        )
        sample_rows.append(sample_keys)

        # Deterministic illustrative example: highest raw predicted demand
        # among the sampled validation rows. This does not use observed targets.
        idx = int(np.argmax(demand))
        example = pd.DataFrame({
            "feature": features, "feature_value": x.iloc[idx].to_numpy(dtype=float),
            "shap_value": values[idx],
            "group": [feature_group(f, policy) for f in features],
        })
        example["abs_shap"] = example["shap_value"].abs()
        example = example.sort_values(["abs_shap", "feature"], ascending=[False, True])
        example = example.assign(
            **common, zone_name=str(sample.iloc[idx]["zone_name"]),
            origin_timestamp=str(sample.iloc[idx]["origin_timestamp"]),
            target_timestamp=str(sample.iloc[idx]["target_timestamp"]),
            expected_value=float(base[idx]), raw_prediction=float(raw[idx]),
            demand_prediction=float(demand[idx]), clipped_prediction=float(max(demand[idx], 0.0)),
            example_rule="highest prediction in validation sample",
        )
        local_results.append(example)

        fig = px.bar(
            imp.head(20).sort_values("mean_abs_shap"),
            x="mean_abs_shap", y="feature", color="group", orientation="h",
            title=f"{task}: top feature importance",
            labels={"mean_abs_shap": f"Mean absolute SHAP ({scale})", "feature": "Feature"},
        )
        fig.update_layout(height=750, margin=dict(l=260, r=40, t=70, b=60))
        filename = f"{task}_global_importance.html"
        fig.write_html(OUT / filename, include_plotlyjs="directory")
        outputs.append(filename)

        top_local = example.head(12).copy()
        # Preserve omitted contributions explicitly so the displayed terms
        # still reconstruct the raw prediction when added to the base value.
        other_sum = float(example.iloc[12:]["shap_value"].sum())
        top_local = pd.concat([top_local[["feature", "shap_value"]],
                               pd.DataFrame([{"feature": "Other features", "shap_value": other_sum}])],
                              ignore_index=True)
        top_local["direction"] = np.where(top_local["shap_value"] >= 0, "Increases forecast", "Decreases forecast")
        fig = px.bar(
            top_local.sort_values("shap_value"), x="shap_value", y="feature",
            color="direction", orientation="h",
            color_discrete_map={"Increases forecast": "#0b9488", "Decreases forecast": "#c75b45"},
            title=f"{task}: illustrative high-demand scenario",
            labels={"shap_value": f"Contribution ({scale})", "feature": "Feature"},
        )
        fig.update_layout(height=620, margin=dict(l=260, r=40, t=90, b=90))
        fig.add_annotation(
            x=0, y=1.08, xref="paper", yref="paper", showarrow=False, xanchor="left",
            text=f"{sample.iloc[idx]['zone_name']} | Base {base[idx]:.2f} + SHAP = raw {raw[idx]:.2f}"
                 f" | Demand forecast {max(demand[idx], 0.0):.2f}",
        )
        filename = f"{task}_local_explanation.html"
        fig.write_html(OUT / filename, include_plotlyjs="directory")
        outputs.append(filename)

        summaries.append({
            **common, "sample_rows": len(sample), "sample_hours": int(sample["target_timestamp"].nunique()),
            "feature_count": len(features), "max_additivity_error": error,
            "negative_raw_predictions": int((raw < 0).sum()),
            "negative_demand_predictions": int((demand < 0).sum()),
            "top_feature": str(imp.iloc[0]["feature"]),
            "top_feature_mean_abs_shap": float(imp.iloc[0]["mean_abs_shap"]),
            "unclassified_features": int(imp["group"].eq("Other / review").sum()),
        })
        print(f"[PASS] {task}: {len(sample)} rows, {len(features)} features, "
              f"loss={loss}, scale={scale}, max reconstruction error={error:.3g}", flush=True)

    global_df = pd.concat(global_results, ignore_index=True)
    groups_df = pd.concat(group_results, ignore_index=True)
    tables = {
        "shap_feature_importance.csv": global_df,
        "shap_group_importance.csv": groups_df,
        "shap_zone_importance.csv": pd.concat(zone_results, ignore_index=True),
        "shap_local_explanations.csv": pd.concat(local_results, ignore_index=True),
        "shap_sample_predictions.csv": pd.concat(sample_rows, ignore_index=True),
        "shap_model_summary.csv": pd.DataFrame(summaries),
    }
    for filename, table in tables.items():
        table.to_csv(OUT / filename, index=False, encoding="utf-8-sig")
        outputs.append(filename)

    fig = px.bar(
        groups_df, x="task", y="importance_share_pct", color="group",
        barmode="stack", title="Grouped absolute SHAP attribution by forecasting task",
        labels={"task": "Forecasting task", "importance_share_pct": "Share of absolute attribution (%)"},
    )
    fig.update_layout(height=600, xaxis_tickangle=-25)
    filename = "group_importance_comparison.html"
    fig.write_html(OUT / filename, include_plotlyjs="directory")
    outputs.append(filename)
    if (OUT / "plotly.min.js").exists():
        outputs.append("plotly.min.js")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_status": "PASS",
        "source_audit_status": selection.get("source_audit_status", "PENDING"),
        "synthetic_only": True, "operational_forecast_ready": False,
        "explanation_split": "validation",
        "test_re_evaluated": False, "refit": False, "model_selection_changed": False,
        "selection_manifest_sha256": sha256(MANIFEST),
        "final_test_report_sha256": sha256(FINAL_REPORT),
        "sample_seed": SEED, "requested_sample_hours_per_task": sample_hours,
        "explained_models": len(summaries),
        "explained_rows_total": int(sum(s["sample_rows"] for s in summaries)),
        "models": summaries,
        "artifacts": [{"file": relative(OUT / name), "sha256": sha256(OUT / name)} for name in outputs],
        "limitations": [
            "SHAP describes fitted model predictions, not causal effects or actual Doha passenger demand.",
            "Validation sample uses complete randomly selected hour panels; not an exhaustive explanation.",
            "Weather-scenario explanations use realized target weather, not operational forecasts.",
            "SHAP explains the raw model formula. For Poisson/Tweedie, contributions are additive in log expected demand, and demand = exp(base + sum(SHAP)).",
            "For identity-link models, raw formula equals demand forecast. Zero clipping applies to demand forecasts only.",
            "Absolute SHAP values on different scales must not be directly compared across tasks; grouped percentages are descriptive.",
            "Grouped shares sum absolute feature attributions; not independent group SHAP values.",
            "Correlated features can share attribution.",
            "Fixed context combines temporal, cultural and geographic inputs; domain subgroups are not inferred.",
            "Local examples are highest predicted samples, not observed demand peaks."
        ],
    }
    write_json(OUT / "shap_report.json", report)
    print(f"EXPLAINABILITY: SUCCESS | {len(summaries)} models | {report['explained_rows_total']} explained rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-hours", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.sample_hours, args.threads)


if __name__ == "__main__":
    main()
