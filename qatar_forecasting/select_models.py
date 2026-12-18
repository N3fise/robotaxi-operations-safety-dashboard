"""Freeze the best validation candidate for each Qatar forecasting task.

Run from the project root: python -m qatar_forecasting.select_models
This module never reads or scores the held-out test rows.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as c

ROOT = Path(c.ROOT)
EVAL = Path(c.OUTPUT).parent / "evaluation"
MODELS = ROOT / "models" / "qatar_demand"
OUT = EVAL / "model_selection"
SELECTED = MODELS / "selected"
MANIFEST = OUT / "selected_models.json"
BASELINES = ("naive", "daily_naive", "weekly_naive")
MODES = ("calendar_static", "weather_scenario")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def read_metrics(path, version, tasks, expected_models=None):
    df = pd.read_csv(path)
    required = {"horizon", "model", "split", "rows", "mae", "rmse"}
    require(required <= set(df), f"Missing metric columns: {path}")
    require(df["split"].eq("validation").all(), f"Non-validation rows: {path}")
    require(len(df) > 0, f"Empty metrics file: {path}")
    df["horizon"] = pd.to_numeric(df["horizon"], errors="raise").astype(int)
    for col in ("mae", "rmse"):
        df[col] = pd.to_numeric(df[col], errors="raise")
        require(np.isfinite(df[col]).all() and df[col].ge(0).all(),
                f"Invalid {col}: {path}")
    if version == "baseline":
        require(set(df["model"]) == set(BASELINES), "Unexpected baseline names")
        require(not df.duplicated(["horizon", "model"]).any(), "Duplicate baselines")
        df = pd.concat([df.assign(mode=mode) for mode in MODES], ignore_index=True)
    require("mode" in df, f"Missing mode: {path}")
    require(not df.duplicated(["mode", "horizon", "model"]).any(),
            f"Duplicate metric rows: {path}")
    require(set(zip(df["mode"], df["horizon"])) == set(tasks),
            f"Unexpected task inventory: {path}")
    for key, part in df.groupby(["mode", "horizon"]):
        if expected_models is not None:
            require(len(part) == expected_models, f"Incomplete {version} candidates: {key}")
        require(part["rows"].eq(tasks[key]["split_counts"]["validation"]).all(),
                f"Validation row count mismatch: {version}, {key}")
    df["version"] = version
    return df


def verify_report(path):
    report = read_json(path)
    require(report.get("validation_status") == "PASS", f"Report failed: {path}")
    require(report.get("test_evaluated") is False, f"Test status not clean: {path}")
    require(report.get("synthetic_only") is True, f"Unexpected data scope: {path}")
    return report


def artifact_index(report):
    result = {}
    for entry in report["artifacts"]:
        name = Path(entry["file"]).name
        require(name not in result, f"Duplicate artifact: {name}")
        result[name] = entry
    return result


def run():
    final_report = EVAL / "final_test" / "final_test_report.json"
    require(not final_report.exists(),
            "Final test report already exists. Do not reselect after seeing the test results.")
    OUT.mkdir(parents=True, exist_ok=True)
    SELECTED.mkdir(parents=True, exist_ok=True)

    prep_path = Path(c.OUTPUT) / "forecast_preparation_report.json"
    prep = read_json(prep_path)
    require(prep.get("validation_status") == "PASS", "Feature preparation did not pass")
    require(prep.get("synthetic_only") is True, "Expected synthetic data")
    tasks = {(d["mode"], int(d["horizon"])): d for d in prep["datasets"]}
    expected = {(m, int(h)) for m in MODES for h in c.HORIZONS}
    require(len(prep["datasets"]) == len(expected) and set(tasks) == expected,
            "Unexpected feature dataset inventory")

    sources = {
        "initial": (EVAL / "initial_models" / "model_metrics.csv",
                    EVAL / "initial_models" / "training_report.json", 6),
        "optimized": (EVAL / "optimization" / "optimized_metrics.csv",
                      EVAL / "optimization" / "optimization_report.json", 3),
        "baseline": (EVAL / "baselines" / "baseline_metrics.csv",
                     EVAL / "baselines" / "baseline_report.json", 3),
    }
    reports, frames, evidence = {}, [], {relative(prep_path): sha256(prep_path)}
    for version, (metrics_path, report_path, count) in sources.items():
        reports[version] = verify_report(report_path)
        frames.append(read_metrics(metrics_path, version, tasks, count))
        for path in (metrics_path, report_path):
            evidence[relative(path)] = sha256(path)

    artifacts = {v: artifact_index(reports[v]) for v in ("initial", "optimized")}
    candidates = pd.concat(frames, ignore_index=True)
    # Prefer simpler benchmark / initial checkpoint if MAE and RMSE tie exactly.
    candidates["tie_priority"] = candidates["version"].map(
        {"baseline": 0, "initial": 1, "optimized": 2}
    )
    candidates = candidates.sort_values(
        ["mode", "horizon", "mae", "rmse", "tie_priority", "model"],
        kind="stable"
    ).reset_index(drop=True)
    candidates["validation_rank"] = candidates.groupby(["mode", "horizon"]).cumcount() + 1

    selected = []
    for (mode, horizon), group in candidates.groupby(["mode", "horizon"], sort=True):
        winner = group.iloc[0]
        weekly = group[(group["version"] == "baseline") & (group["model"] == "weekly_naive")]
        require(len(weekly) == 1, f"Missing weekly reference: {mode}, {horizon}")
        best_baseline = group[group["version"] == "baseline"].iloc[0]
        weekly_mae = float(weekly.iloc[0]["mae"])
        model, version = str(winner["model"]), str(winner["version"])
        d = tasks[(mode, horizon)]
        selected_path, artifact_sha = None, None
        if version != "baseline" and model != "historical_mean":
            name = f"{mode}_h{horizon}_{model}.joblib"
            require(name in artifacts[version], f"Missing artifact in report: {name}")
            source = MODELS / version / name
            artifact_sha = artifacts[version][name]["sha256"]
            require(sha256(source) == artifact_sha, f"Artifact checksum mismatch: {source}")
            destination = SELECTED / f"{mode}_h{horizon}_{model}_{version}.joblib"
            shutil.copy2(source, destination)
            require(sha256(destination) == artifact_sha, f"Copied artifact mismatch: {destination}")
            selected_path = relative(destination)
        item = {
            "mode": mode, "horizon": int(horizon), "model": model, "version": version,
            "validation_mae": float(winner["mae"]),
            "validation_rmse": float(winner["rmse"]),
            "validation_rows": int(winner["rows"]),
            "weekly_reference_mae": weekly_mae,
            "best_baseline": str(best_baseline["model"]),
            "improvement_vs_weekly_pct": (
                100 * (weekly_mae - float(winner["mae"])) / weekly_mae
                if weekly_mae > 0 else None
            ),
            "artifact": selected_path, "artifact_sha256": artifact_sha,
            "dataset": relative(Path(c.OUTPUT) / d["file"]),
            "dataset_sha256": d["sha256"],
            "feature_columns": list(d["feature_columns"]),
            "split_counts": {k: int(v) for k, v in d["split_counts"].items()},
        }
        selected.append(item)
        print(f"{mode:18s} h{horizon:<2} {model:16s} {version:10s} MAE={winner['mae']:.6f}")

    require(len(selected) == len(expected), "Selection count mismatch")
    candidates.drop(columns="tie_priority").to_csv(OUT / "all_validation_candidates.csv", index=False)
    pd.DataFrame([{k: v for k, v in s.items() if k not in ("feature_columns", "split_counts")}
                  for s in selected]).to_csv(OUT / "selected_models.csv", index=False)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_status": "PASS",
        "source_audit_status": prep.get("source_audit_status", "PENDING"),
        "synthetic_only": True, "operational_forecast_ready": False,
        "test_evaluated": False, "refit": False,
        "selection_metric": "validation MAE; RMSE; version priority; model name",
        "candidate_rows": int(len(candidates)),
        "selected_count": len(selected),
        "train_end_exclusive": prep["train_end_exclusive"],
        "validation_end_exclusive": prep["validation_end_exclusive"],
        "evidence_sha256": evidence,
        "selected_models": selected,
        "limitations": [
            "Only synthetic demand is modeled.",
            "Weather scenario uses realized target weather, not live forecasts.",
            "No test scores were used for model selection.",
            "Selected checkpoints are not refitted."
        ],
    }
    write_json(MANIFEST, report)
    print(f"MODEL SELECTION: SUCCESS | {len(selected)} tasks | {len(candidates)} candidates")
    print(f"Selection manifest: {MANIFEST}")


if __name__ == "__main__":
    run()
