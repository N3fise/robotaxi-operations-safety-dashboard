"""Evaluate frozen validation winners on the held-out synthetic test set.

Run from project root: python -m qatar_forecasting.evaluate_final_models
Do not use these test scores to reselect or tune models.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json

import joblib
import numpy as np
import pandas as pd

from .select_models import (
    ROOT, EVAL, MANIFEST, MODES, BASELINES,
    require, sha256, read_json, write_json, relative,
)
from . import config as c

OUT = EVAL / "final_test"
REPORT = OUT / "final_test_report.json"
KEYS = ["origin_timestamp", "target_timestamp", "zone_id", "zone_name", "split", "target_demand"]


def metrics(y, p, peak_threshold):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    require(y.shape == p.shape and y.ndim == 1 and y.size > 0, "Invalid metric arrays")
    require(np.isfinite(y).all() and np.isfinite(p).all(), "Non-finite metrics input")
    err = p - y
    abs_err = np.abs(err)
    sst = float(np.sum((y - y.mean()) ** 2))
    peak = y >= peak_threshold
    return {
        "rows": int(y.size),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "wape_pct": float(100 * abs_err.sum() / y.sum()) if y.sum() > 0 else None,
        "r2": float(1 - np.sum(err ** 2) / sst) if sst > 0 else None,
        "mean_bias": float(err.mean()),
        "peak_mae": float(abs_err[peak].mean()) if peak.any() else None,
        "peak_rows": int(peak.sum()),
        "peak_threshold": float(peak_threshold),
    }


def historical_mean(train, test):
    """Training-only zone × weekday × hour mean, with zone/global fallback."""
    def keys(frame):
        return pd.DataFrame({
            "zone_id": frame["zone_id"].to_numpy(),
            "weekday": frame["target_timestamp"].dt.day_of_week.to_numpy(),
            "hour": frame["target_timestamp"].dt.hour.to_numpy(),
        })
    tr = keys(train).assign(demand=train["target_demand"].to_numpy())
    by_slot = tr.groupby(["zone_id", "weekday", "hour"])["demand"].mean()
    by_zone = tr.groupby("zone_id")["demand"].mean()
    te = keys(test)
    p = by_slot.reindex(pd.MultiIndex.from_frame(te)).to_numpy(dtype=float)
    fallback = te["zone_id"].map(by_zone).fillna(tr["demand"].mean()).to_numpy(dtype=float)
    return np.where(np.isnan(p), fallback, p)


def load_dataset(item, manifest):
    path = ROOT / item["dataset"]
    require(sha256(path) == item["dataset_sha256"], f"Dataset checksum changed: {path}")
    features = item["feature_columns"]
    require(len(features) == len(set(features)), "Duplicate feature columns")
    require(not set(features).intersection(KEYS + list(BASELINES)), "Forbidden feature column")
    cols = KEYS + list(BASELINES)
    # Train rows are used solely for training-only reference and peak thresholds.
    train = pd.read_parquet(path, columns=cols, filters=[("split", "==", "train")])
    test = pd.read_parquet(path, columns=cols + features, filters=[("split", "==", "test")])
    for name, frame in (("train", train), ("test", test)):
        require(frame["split"].eq(name).all(), f"Unexpected {name} split")
        require(len(frame) == item["split_counts"][name], f"{name} row count mismatch")
        for column in ("origin_timestamp", "target_timestamp"):
            frame[column] = pd.to_datetime(frame[column], errors="raise")
        require(not frame[cols].isna().any().any(), f"Missing {name} values")
        require(not frame.duplicated(["origin_timestamp", "target_timestamp", "zone_id"]).any(),
                f"Duplicate {name} keys")
        require(frame["target_timestamp"].sub(frame["origin_timestamp"]).eq(
            pd.Timedelta(hours=item["horizon"])).all(), "Forecast horizon mismatch")
        require(np.isfinite(frame[["target_demand", *BASELINES]].to_numpy(dtype=float)).all(),
                f"Invalid {name} numeric values")
        require(frame["target_demand"].ge(0).all(), "Negative synthetic demand")
        require(frame.groupby("target_timestamp")["zone_id"].nunique().eq(5).all(),
                f"Incomplete five-zone {name} coverage")
        require(frame["zone_id"].nunique() == 5, f"Unexpected {name} zones")
    train_end = pd.Timestamp(manifest["train_end_exclusive"])
    val_end = pd.Timestamp(manifest["validation_end_exclusive"])
    require(train["target_timestamp"].lt(train_end).all(), "Training crosses split boundary")
    require(test["origin_timestamp"].ge(val_end).all(), "Test origin crosses validation boundary")
    require(not test[features].isna().any().any(), "Missing test features")
    require(np.isfinite(test[features].to_numpy(dtype=float)).all(), "Non-finite test features")
    order = ["target_timestamp", "zone_id", "origin_timestamp"]
    return train.sort_values(order).reset_index(drop=True), test.sort_values(order).reset_index(drop=True)


def model_prediction(item, test, references):
    model = item["model"]
    if item["artifact"] is None:
        require(model in references, f"Unknown reference model: {model}")
        return references[model].copy()
    # Only load trusted local checkpoints previously produced by this project.
    artifact = ROOT / item["artifact"]
    require(sha256(artifact) == item["artifact_sha256"], f"Checkpoint changed: {artifact}")
    bundle = joblib.load(artifact)
    for key, expected in (
        ("mode", item["mode"]), ("horizon", item["horizon"]),
        ("model_name", model), ("synthetic_only", True),
        ("training_data_sha256", item["dataset_sha256"]),
    ):
        require(bundle.get(key) == expected, f"Checkpoint metadata mismatch: {key}")
    require(list(bundle["feature_columns"]) == item["feature_columns"],
            "Checkpoint feature order mismatch")
    require(bool(bundle.get("optimized", False)) == (item["version"] == "optimized"),
            "Checkpoint version mismatch")
    prediction = np.asarray(bundle["model"].predict(test[item["feature_columns"]].astype(float)), dtype=float)
    require(prediction.shape == (len(test),) and np.isfinite(prediction).all(),
            "Invalid model predictions")
    # Preserve fractional forecasts, enforcing the non-negative target domain.
    return np.maximum(prediction, 0.0)


def run():
    require(MANIFEST.exists(), "Run select_models first")
    require(not REPORT.exists(),
            "Final test was already evaluated. Preserve its scores; do not retune on it.")
    manifest = read_json(MANIFEST)
    require(manifest.get("validation_status") == "PASS", "Selection did not pass")
    require(manifest.get("test_evaluated") is False, "Selection has contaminated test status")
    require(manifest.get("synthetic_only") is True, "Expected synthetic demand")
    manifest_hash = sha256(MANIFEST)
    for path, digest in manifest["evidence_sha256"].items():
        require(sha256(ROOT / path) == digest, f"Selection evidence changed: {path}")
    selected = manifest["selected_models"]
    expected = {(m, int(h)) for m in MODES for h in c.HORIZONS}
    require(len(selected) == len(expected) and
            {(s["mode"], s["horizon"]) for s in selected} == expected,
            "Selected task inventory mismatch")

    OUT.mkdir(parents=True, exist_ok=True)
    overall, zone_results, network_results, prediction_frames = [], [], [], []
    paired = {}
    for item in selected:
        mode, horizon = item["mode"], item["horizon"]
        train, test = load_dataset(item, manifest)
        shared_cols = KEYS + list(BASELINES)
        if horizon in paired:
            require(test[shared_cols].equals(paired[horizon]),
                    f"Calendar/weather comparison uses different test rows: h{horizon}")
        else:
            paired[horizon] = test[shared_cols].copy()

        references = {name: test[name].to_numpy(dtype=float) for name in BASELINES}
        references["historical_mean"] = historical_mean(train, test)
        prediction = model_prediction(item, test, references)

        peak_threshold = float(train["target_demand"].quantile(0.95))
        train_network = train.groupby("target_timestamp")["target_demand"].sum()
        network_threshold = float(train_network.quantile(0.95))
        cases = [("selected", item["model"], item["version"], prediction)]
        cases += [("reference", name, "baseline" if name in BASELINES else "train_only", p)
                  for name, p in references.items()]

        weekly = metrics(test["target_demand"], references["weekly_naive"], peak_threshold)["mae"]
        for role, model, version, p in cases:
            require(np.isfinite(p).all() and np.all(p >= 0), f"Invalid forecast: {model}")
            common = {"mode": mode, "horizon": horizon, "role": role,
                      "model": model, "version": version, "split": "test"}
            score = metrics(test["target_demand"], p, peak_threshold)
            overall.append({**common, **score,
                            "weekly_reference_mae": weekly,
                            "improvement_vs_weekly_pct": 100 * (weekly - score["mae"]) / weekly
                            if weekly > 0 else None})
            forecast = test[KEYS].assign(prediction=p)
            for zone_id, part in forecast.groupby("zone_id"):
                zone_train = train.loc[train["zone_id"].eq(zone_id), "target_demand"]
                require(len(zone_train) > 0, "Unknown test zone")
                zone_results.append({
                    **common, "zone_id": zone_id, "zone_name": str(part["zone_name"].iloc[0]),
                    **metrics(part["target_demand"], part["prediction"], float(zone_train.quantile(.95)))
                })
            network = forecast.groupby("target_timestamp")[["target_demand", "prediction"]].sum()
            network_results.append({
                **common, **metrics(network["target_demand"], network["prediction"], network_threshold)
            })
            prediction_frames.append(forecast.assign(
                mode=mode, horizon=horizon, role=role, model=model, version=version,
                synthetic_only=True, operational_forecast=False,
            ))

        print(f"{mode:18s} h{horizon:<2} {item['model']:16s} "
              f"test MAE={metrics(test['target_demand'], prediction, peak_threshold)['mae']:.6f}")

    overall_df = pd.DataFrame(overall)
    winners = overall_df[overall_df["role"].eq("selected")].copy()
    require(len(winners) == len(expected), "Missing test evaluation")
    require(len(overall_df) == 5 * len(expected), "Incomplete test comparisons")
    pd.DataFrame(zone_results).to_csv(OUT / "final_test_zone_metrics.csv", index=False)
    pd.DataFrame(network_results).to_csv(OUT / "final_test_network_metrics.csv", index=False)
    overall_df.to_csv(OUT / "final_test_metrics.csv", index=False)
    winners.to_csv(OUT / "selected_test_metrics.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_parquet(
        OUT / "final_test_predictions.parquet", index=False)

    outputs = ["final_test_zone_metrics.csv", "final_test_network_metrics.csv",
               "final_test_metrics.csv", "selected_test_metrics.csv", "final_test_predictions.parquet"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_status": "PASS",
        "source_audit_status": manifest.get("source_audit_status", "PENDING"),
        "synthetic_only": True, "operational_forecast_ready": False,
        "test_evaluated": True, "refit": False, "model_selection_changed": False,
        "selection_manifest_sha256": manifest_hash,
        "selected_count": len(selected), "comparison_count": int(len(overall_df)),
        "validation_end_exclusive": manifest["validation_end_exclusive"],
        "selected_test_metrics": json.loads(winners.to_json(orient="records")),
        "artifacts": [{"file": relative(OUT / f), "sha256": sha256(OUT / f)} for f in outputs],
        "limitations": [
            "Held-out test uses synthetic outcomes; accuracy on real Qatar demand is unverified.",
            "Calendar/static and weather-scenario modes are evaluated on identical test targets per horizon.",
            "Weather scenario uses realized target weather: retrospective scenario, not operational forecast.",
            "Rolling-origin past synthetic demand is assumed available at each origin.",
            "The selected checkpoint is evaluated unchanged; no train/validation refitting.",
            "Peak thresholds and historical mean reference use train rows only.",
            "Do not tune, reselect, or report a new winner based on these held-out scores."
        ],
    }
    write_json(REPORT, report)
    print(f"FINAL TEST: SUCCESS | {len(selected)} selected models | {len(overall_df)} comparisons")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    run()
