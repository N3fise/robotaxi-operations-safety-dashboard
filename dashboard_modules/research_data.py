import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FORECAST_ROOT = ROOT / "data" / "qatar" / "forecasting"
EVAL = FORECAST_ROOT / "evaluation"

FINAL_TEST = EVAL / "final_test"
MODEL_SELECTION = EVAL / "model_selection"
EXPLAINABILITY = EVAL / "explainability"
REBALANCING = EVAL / "fleet_rebalancing"
SENSITIVITY = EVAL / "sensitivity_analysis"

EXPECTED_MODES = {
    "calendar_static",
    "weather_scenario",
}

EXPECTED_HORIZONS = {1, 6, 24}

EXPECTED_ZONES = {
    "Education City",
    "Lusail",
    "Msheireb",
    "The Pearl",
    "West Bay",
}


# ============================================================
# VALIDATION UTILITIES
# ============================================================

class ResearchDataError(RuntimeError):
    """Raised when research artifacts cannot be trusted."""


def require(condition, message):
    if not condition:
        raise ResearchDataError(message)


def sha256(path):
    path = Path(path)

    require(
        path.is_file(),
        f"Missing artifact: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    path = Path(path)

    require(
        path.is_file(),
        f"Missing JSON file: {path}"
    )

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:
        return json.load(file)


def require_columns(df, columns, name):
    missing = set(columns) - set(df.columns)

    require(
        not missing,
        f"{name}: missing columns {sorted(missing)}"
    )


def validate_report(report, name):

    require(
        report.get("validation_status") == "PASS",
        f"{name}: validation status is not PASS"
    )

    require(
        report.get("synthetic_only") is True,
        f"{name}: synthetic data flag is invalid"
    )

    require(
        report.get("operational_forecast_ready") is False,
        f"{name}: unexpected operational readiness flag"
    )


def verify_artifacts(report):

    artifacts = report.get("artifacts", [])

    require(
        bool(artifacts),
        "No fingerprinted artifacts found"
    )

    for artifact in artifacts:

        path = (ROOT / artifact["file"]).resolve()

        require(
            path.is_relative_to(ROOT.resolve()),
            f"Invalid artifact path: {path}"
        )

        require(
            sha256(path) == artifact["sha256"],
            f"Artifact integrity failure: {path.name}"
        )

    return len(artifacts)


# ============================================================
# CACHED DATA READERS
# ============================================================

@st.cache_data(show_spinner=False)
def _read_csv_cached(path, fingerprint):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


@st.cache_data(show_spinner=False)
def _read_parquet_cached(path, fingerprint):

    return pd.read_parquet(path)


def load_csv(path):

    path = Path(path)

    return _read_csv_cached(
        str(path),
        sha256(path)
    )


def load_parquet(path):

    path = Path(path)

    return _read_parquet_cached(
        str(path),
        sha256(path)
    )


# ============================================================
# MODEL SELECTION
# ============================================================

def load_model_selection():

    path = MODEL_SELECTION / "selected_models.json"

    report = read_json(path)

    validate_report(
        report,
        "Model selection"
    )

    require(
        report.get("test_evaluated") is False,
        "Test data was used during model selection"
    )

    require(
        report.get("refit") is False,
        "Unexpected model refitting"
    )

    models = pd.DataFrame(
        report["selected_models"]
    )

    require_columns(
        models,
        [
            "mode",
            "horizon",
            "model",
            "version",
            "validation_mae",
            "validation_rmse",
            "improvement_vs_weekly_pct",
        ],
        "Selected models"
    )

    require(
        len(models) == 6,
        "Expected six selected configurations"
    )

    require(
        set(models["mode"]) == EXPECTED_MODES,
        "Unexpected forecast modes"
    )

    require(
        set(models["horizon"]) == EXPECTED_HORIZONS,
        "Unexpected forecast horizons"
    )

    require(
        not models.duplicated(
            ["mode", "horizon"]
        ).any(),
        "Duplicate selected configurations"
    )

    return report, models


# ============================================================
# FINAL TEST REPORT
# ============================================================

def load_final_test_report():

    report = read_json(
        FINAL_TEST / "final_test_report.json"
    )

    validate_report(
        report,
        "Final test"
    )

    require(
        report.get("test_evaluated") is True,
        "Final test has not been evaluated"
    )

    require(
        report.get("refit") is False,
        "Unexpected model refitting"
    )

    require(
        report.get("model_selection_changed") is False,
        "Model selection changed during final test"
    )

    manifest_path = (
        MODEL_SELECTION / "selected_models.json"
    )

    require(
        sha256(manifest_path)
        == report["selection_manifest_sha256"],
        "Model selection fingerprint mismatch"
    )

    verified_count = verify_artifacts(report)

    return report, verified_count


# ============================================================
# FINAL TEST METRICS
# ============================================================

def load_final_test_metrics():

    report, _ = load_final_test_report()

    selected = pd.DataFrame(
        report["selected_test_metrics"]
    )

    require_columns(
        selected,
        [
            "mode",
            "horizon",
            "model",
            "version",
            "mae",
            "rmse",
            "wape_pct",
            "r2",
            "mean_bias",
            "peak_mae",
            "weekly_reference_mae",
            "improvement_vs_weekly_pct",
        ],
        "Selected test metrics"
    )

    require(
        len(selected) == 6,
        "Expected six final test configurations"
    )

    require(
        not selected.duplicated(
            ["mode", "horizon"]
        ).any(),
        "Duplicate final test configurations"
    )

    metrics = load_csv(
        FINAL_TEST / "final_test_metrics.csv"
    )

    zone_metrics = load_csv(
        FINAL_TEST / "final_test_zone_metrics.csv"
    )

    network_metrics = load_csv(
        FINAL_TEST / "final_test_network_metrics.csv"
    )

    return {
        "selected": selected,
        "all_metrics": metrics,
        "zone_metrics": zone_metrics,
        "network_metrics": network_metrics,
    }


# ============================================================
# FINAL TEST PREDICTIONS
# ============================================================

def load_final_test_predictions():

    load_final_test_report()

    df = load_parquet(
        FINAL_TEST / "final_test_predictions.parquet"
    )

    required = [
        "origin_timestamp",
        "target_timestamp",
        "zone_id",
        "zone_name",
        "split",
        "target_demand",
        "prediction",
        "mode",
        "horizon",
        "role",
        "model",
        "version",
        "synthetic_only",
        "operational_forecast",
    ]

    require_columns(
        df,
        required,
        "Final test predictions"
    )

    require(
        not df.empty,
        "Prediction dataset is empty"
    )

    require(
        not df[required].isna().any().any(),
        "Missing prediction values"
    )

    require(
        set(df["split"]) == {"test"},
        "Unexpected dataset split"
    )

    require(
        set(df["mode"]) == EXPECTED_MODES,
        "Unexpected prediction modes"
    )

    require(
        set(df["horizon"]) == EXPECTED_HORIZONS,
        "Unexpected prediction horizons"
    )

    require(
        set(df["zone_name"]) == EXPECTED_ZONES,
        "Unexpected prediction zones"
    )

    require(
        pd.api.types.is_bool_dtype(
            df["synthetic_only"]
        )
        and df["synthetic_only"].all(),
        "Non-synthetic prediction rows found"
    )

    require(
        pd.api.types.is_bool_dtype(
            df["operational_forecast"]
        )
        and not df["operational_forecast"].any(),
        "Unexpected operational forecast rows"
    )

    numeric = df[
        ["target_demand", "prediction"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(numeric).all(),
        "Non-finite prediction values"
    )

    require(
        (numeric >= 0).all(),
        "Negative prediction or demand values"
    )

    df["origin_timestamp"] = pd.to_datetime(
        df["origin_timestamp"]
    )

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"]
    )

    horizon_hours = (
        df["target_timestamp"]
        - df["origin_timestamp"]
    ).dt.total_seconds() / 3600

    require(
        (horizon_hours == df["horizon"]).all(),
        "Forecast horizon mismatch"
    )

    unique_keys = [
        "mode",
        "horizon",
        "role",
        "model",
        "version",
        "zone_id",
        "origin_timestamp",
        "target_timestamp",
    ]

    require(
        not df.duplicated(unique_keys).any(),
        "Duplicate prediction records"
    )

    return df


# ============================================================
# SMOKE TEST
# ============================================================

def smoke_test():

    print("\n===== RESEARCH DATA LOADER =====\n")

    selection_report, selected_models = (
        load_model_selection()
    )

    print(
        "Selected configurations:",
        len(selected_models)
    )

    final_report, verified_count = (
        load_final_test_report()
    )

    print(
        "Final test validation:",
        final_report["validation_status"]
    )

    print(
        "Verified final test artifacts:",
        verified_count
    )

    metrics = load_final_test_metrics()

    print(
        "Selected metric rows:",
        len(metrics["selected"])
    )

    print(
        "All metric rows:",
        len(metrics["all_metrics"])
    )

    print(
        "Zone metric rows:",
        len(metrics["zone_metrics"])
    )

    print(
        "Network metric rows:",
        len(metrics["network_metrics"])
    )

    predictions = load_final_test_predictions()

    print(
        "Prediction shape:",
        predictions.shape
    )

    print(
        "Missing values:",
        predictions.isna().sum().sum()
    )

    print(
        "Forecast modes:",
        sorted(predictions["mode"].unique())
    )

    print(
        "Forecast horizons:",
        sorted(predictions["horizon"].unique())
    )

    print(
        "Zones:",
        sorted(predictions["zone_name"].unique())
    )

    print(
        "Source audit:",
        final_report.get("source_audit_status")
    )

    print(
        "Synthetic only:",
        final_report["synthetic_only"]
    )

    print(
        "Operational forecast ready:",
        final_report["operational_forecast_ready"]
    )

    print("\nRESEARCH DATA LOADER: SUCCESS")
# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

def load_shap_data():

    report = read_json(
        EXPLAINABILITY / "shap_report.json"
    )

    validate_report(report, "SHAP")

    require(
        report.get("explanation_split") == "validation",
        "Unexpected SHAP explanation split"
    )

    for flag in [
        "refit",
        "test_re_evaluated",
        "model_selection_changed",
    ]:
        require(
            report.get(flag) is False,
            f"Unexpected SHAP flag: {flag}"
        )

    require(
        sha256(MODEL_SELECTION / "selected_models.json")
        == report["selection_manifest_sha256"],
        "SHAP selection manifest mismatch"
    )

    require(
        sha256(FINAL_TEST / "final_test_report.json")
        == report["final_test_report_sha256"],
        "SHAP final test report mismatch"
    )

    verified_count = verify_artifacts(report)

    files = {
        "features": "shap_feature_importance.csv",
        "groups": "shap_group_importance.csv",
        "models": "shap_model_summary.csv",
        "zones": "shap_zone_importance.csv",
    }

    schemas = {
        "features": [
            "rank",
            "feature",
            "group",
            "mean_abs_shap",
            "importance_share_pct",
        ],
        "groups": [
            "group",
            "feature_count",
            "mean_abs_shap_sum",
            "importance_share_pct",
        ],
        "models": [
            "sample_rows",
            "sample_hours",
            "feature_count",
            "top_feature",
            "max_additivity_error",
        ],
        "zones": [
            "rank",
            "feature",
            "group",
            "zone_name",
            "mean_abs_shap",
            "importance_share_pct",
        ],
    }

    common = [
        "mode",
        "horizon",
        "model",
        "version",
        "shap_scale",
    ]

    result = {}

    for name, filename in files.items():

        df = load_csv(
            EXPLAINABILITY / filename
        )

        required = common + schemas[name]

        require_columns(
            df,
            required,
            filename
        )

        require(
            not df.empty,
            f"{filename}: empty dataset"
        )

        require(
            not df[required].isna().any().any(),
            f"{filename}: missing values"
        )

        require(
            set(df["mode"]) == EXPECTED_MODES,
            f"{filename}: unexpected modes"
        )

        require(
            set(df["horizon"]) == EXPECTED_HORIZONS,
            f"{filename}: unexpected horizons"
        )

        require(
            set(df["shap_scale"])
            == {"log expected demand"},
            f"{filename}: unexpected SHAP scale"
        )

        result[name] = df

    require(
        len(result["models"]) == 6,
        "Expected six explained models"
    )

    require(
        not result["models"].duplicated(
            ["mode", "horizon"]
        ).any(),
        "Duplicate explained models"
    )

    require(
        set(result["zones"]["zone_name"])
        == EXPECTED_ZONES,
        "Unexpected SHAP zones"
    )

    for name in ["features", "zones"]:

        values = result[name][
            "mean_abs_shap"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(values).all()
            and (values >= 0).all(),
            f"{name}: invalid SHAP importance"
        )

    result["report"] = report
    result["verified_artifacts"] = verified_count

    return result
# ============================================================
# FLEET REBALANCING DATA
# ============================================================

REBALANCING_STRATEGIES = (
    "static",
    "historical",
    "predictive",
    "constrained_predictive",
)

REBALANCING_REPORT = (
    REBALANCING / "fleet_rebalancing_report.json"
)


def load_rebalancing_report():

    report = read_json(REBALANCING_REPORT)

    validate_report(
        report,
        "Fleet Rebalancing"
    )

    for flag in (
        "actual_dispatch_performed",
        "route_feasibility_validated",
        "test_models_refitted",
        "policies_tuned_on_test",
    ):
        require(
            report.get(flag) is False,
            f"Invalid rebalancing flag: {flag}"
        )

    require(
        set(report["comparison_strategies"])
        == set(REBALANCING_STRATEGIES),
        "Unexpected rebalancing strategies"
    )

    require(
        report["forecast_mode"] == "calendar_static"
        and report["horizon"] == 1,
        "Unexpected rebalancing forecast configuration"
    )

    require(
        report["fleet_total"] == 50
        and report["eligible_vehicles"] == 12
        and report["excluded_vehicles"] == 38,
        "Unexpected fleet configuration"
    )

    require(
        report["test_hours"] == 2516,
        "Unexpected replay duration"
    )

    assumptions = report["assumptions"]

    require(
        assumptions["request_capacity_per_vehicle_hour"] == 2
        and assumptions[
            "constrained_max_virtual_reassignments_per_hour"
        ] == 2,
        "Unexpected baseline assumptions"
    )

    source_files = {
        "selection_manifest_sha256":
            MODEL_SELECTION / "selected_models.json",

        "final_test_report_sha256":
            FINAL_TEST / "final_test_report.json",

        "forecast_sha256":
            FINAL_TEST / "final_test_predictions.parquet",

        "fleet_source_sha256":
            ROOT / "data" / "synthetic" / "robotaxi_fleet.csv",
    }

    for field, path in source_files.items():

        require(
            sha256(path) == report[field],
            f"Source integrity failure: {path.name}"
        )

    verified = verify_artifacts(report)

    expected_files = {
        "eligible_fleet_snapshot.csv",
        "fleet_zone_inventory.csv",
        "rebalancing_hourly.csv",
        "rebalancing_zone_hour.csv",
        "rebalancing_summary.csv",
        "rebalancing_zone_summary.csv",
    }

    verified_paths = {
        (ROOT / item["file"]).resolve()
        for item in report["artifacts"]
    }

    for filename in expected_files:

        require(
            (REBALANCING / filename).resolve()
            in verified_paths,
            f"Unverified rebalancing file: {filename}"
        )

    report["verified_artifact_count"] = verified

    return report


# ============================================================
# SHARED REBALANCING VALIDATION
# ============================================================

def _validate_rebalancing_strategies(df):

    require(
        set(df["strategy"])
        == set(REBALANCING_STRATEGIES),
        "Unexpected strategy values"
    )


def _validate_rebalancing_zones(df):

    require(
        set(df["zone_name"]) == EXPECTED_ZONES,
        "Unexpected rebalancing zones"
    )


def _validate_synthetic_flag(df):

    require(
        pd.api.types.is_bool_dtype(df["synthetic_only"])
        and df["synthetic_only"].all(),
        "Invalid synthetic-only flag"
    )


def _validate_nonnegative(df, columns, name):

    values = df[columns].to_numpy(dtype=float)

    require(
        np.isfinite(values).all(),
        f"{name}: non-finite numeric values"
    )

    require(
        (values >= 0).all(),
        f"{name}: negative numeric values"
    )


def _validate_integer_counts(df, columns, name):

    _validate_nonnegative(df, columns, name)

    values = df[columns].to_numpy(dtype=float)

    require(
        np.equal(values, np.floor(values)).all(),
        f"{name}: non-integer count values"
    )


def _validate_coverage_balance(df):

    require(
        (
            df["potential_covered"]
            + df["uncovered_requests"]
            == df["synthetic_demand"]
        ).all(),
        "Demand balance failure"
    )

    require(
        (
            df["potential_covered"]
            + df["unused_capacity"]
            == df["potential_capacity"]
        ).all(),
        "Capacity balance failure"
    )


def _parse_rebalancing_timestamps(df, report):

    df = df.copy()

    for column in (
        "target_timestamp",
        "origin_timestamp",
    ):
        df[column] = pd.to_datetime(
            df[column],
            errors="raise"
        )

    require(
        (
            df["target_timestamp"]
            - df["origin_timestamp"]
            == pd.Timedelta(hours=report["horizon"])
        ).all(),
        "Forecast horizon mismatch"
    )

    expected = pd.date_range(
        start=report["start_target_hour"],
        end=report["end_target_hour"],
        freq="h"
    )

    actual = pd.DatetimeIndex(
        df["target_timestamp"].unique()
    ).sort_values()

    require(
        len(expected) == report["test_hours"]
        and actual.equals(expected),
        "Incomplete or invalid replay timeline"
    )

    return df


# ============================================================
# FLEET SNAPSHOT
# ============================================================

def load_eligible_fleet_snapshot():

    report = load_rebalancing_report()

    df = load_csv(
        REBALANCING / "eligible_fleet_snapshot.csv"
    )

    require_columns(
        df,
        [
            "vehicle_id",
            "zone",
            "status",
            "risk_level",
            "odd_compliance",
            "eligible_for_planning",
            "synthetic_only",
        ],
        "Eligible Fleet Snapshot"
    )

    require(
        not df.isna().any().any(),
        "Missing fleet snapshot values"
    )

    require(
        len(df) == report["fleet_total"],
        "Fleet snapshot size mismatch"
    )

    require(
        df["vehicle_id"].is_unique,
        "Duplicate vehicle IDs"
    )

    require(
        set(df["zone"]) == EXPECTED_ZONES,
        "Unexpected fleet snapshot zones"
    )

    _validate_synthetic_flag(df)

    require(
        pd.api.types.is_bool_dtype(
            df["eligible_for_planning"]
        ),
        "Invalid eligibility data type"
    )

    expected_eligibility = (
        df["status"].eq("Available")
        & df["risk_level"].eq("Low")
        & df["odd_compliance"].eq("Compliant")
    )

    require(
        df["eligible_for_planning"]
        .eq(expected_eligibility).all(),
        "Fleet eligibility rule mismatch"
    )

    require(
        int(df["eligible_for_planning"].sum())
        == report["eligible_vehicles"],
        "Eligible fleet count mismatch"
    )

    return df


# ============================================================
# FLEET ZONE INVENTORY
# ============================================================

def load_fleet_zone_inventory():

    report = load_rebalancing_report()

    df = load_csv(
        REBALANCING / "fleet_zone_inventory.csv"
    )

    columns = [
        "total_vehicles",
        "available_vehicles",
        "eligible_vehicles",
    ]

    require_columns(
        df,
        ["zone_name", *columns],
        "Fleet Zone Inventory"
    )

    require(
        not df.isna().any().any(),
        "Missing fleet inventory values"
    )

    _validate_rebalancing_zones(df)

    require(
        df["zone_name"].is_unique,
        "Duplicate inventory zones"
    )

    _validate_integer_counts(
        df,
        columns,
        "Fleet Zone Inventory"
    )

    require(
        (
            df["eligible_vehicles"]
            <= df["available_vehicles"]
        ).all()
        and (
            df["available_vehicles"]
            <= df["total_vehicles"]
        ).all(),
        "Invalid fleet inventory hierarchy"
    )

    require(
        df["total_vehicles"].sum()
        == report["fleet_total"]
        and df["eligible_vehicles"].sum()
        == report["eligible_vehicles"],
        "Fleet inventory totals mismatch"
    )

    snapshot = load_eligible_fleet_snapshot()

    expected = (
        snapshot.assign(
            available=snapshot["status"].eq("Available")
        )
        .groupby("zone")
        .agg(
            total_vehicles=("vehicle_id", "size"),
            available_vehicles=("available", "sum"),
            eligible_vehicles=("eligible_for_planning", "sum"),
        )
        .sort_index()
    )

    actual = (
        df.set_index("zone_name")[columns]
        .sort_index()
    )

    require(
        np.array_equal(
            actual.to_numpy(),
            expected[columns].to_numpy()
        ),
        "Inventory does not match fleet snapshot"
    )

    return df.sort_values("zone_name").reset_index(drop=True)


# ============================================================
# STRATEGY SUMMARY
# ============================================================

def load_rebalancing_summary():

    report = load_rebalancing_report()

    df = load_csv(
        REBALANCING / "rebalancing_summary.csv"
    )

    expected = pd.DataFrame(
        report["strategy_summaries"]
    )

    require_columns(
        df,
        expected.columns,
        "Rebalancing Summary"
    )

    require(
        not df.isna().any().any(),
        "Missing strategy summary values"
    )

    _validate_rebalancing_strategies(df)

    require(
        len(df) == 4
        and df["strategy"].is_unique,
        "Invalid strategy summary size"
    )

    actual = df.set_index("strategy").loc[
        list(REBALANCING_STRATEGIES)
    ]

    expected = expected.set_index("strategy").loc[
        list(REBALANCING_STRATEGIES)
    ]

    for column in expected.columns:

        require(
            np.allclose(
                actual[column].to_numpy(dtype=float),
                expected[column].to_numpy(dtype=float),
                rtol=0,
                atol=1e-8
            ),
            f"Strategy summary mismatch: {column}"
        )

    require(
        actual["hours"].eq(
            report["test_hours"]
        ).all(),
        "Strategy duration mismatch"
    )

    require(
        actual["potential_coverage_pct"]
        .between(0, 100).all(),
        "Invalid coverage percentage"
    )

    require(
        (
            actual["total_potential_covered"]
            + actual["total_uncovered_requests"]
            == actual["total_synthetic_demand"]
        ).all(),
        "Strategy demand balance failure"
    )

    require(
        (
            actual["total_potential_covered"]
            + actual["total_unused_capacity"]
            == actual["total_potential_capacity"]
        ).all(),
        "Strategy capacity balance failure"
    )

    return actual.reset_index()


# ============================================================
# HOURLY REBALANCING RESULTS
# ============================================================

def load_rebalancing_hourly():

    report = load_rebalancing_report()

    df = load_csv(
        REBALANCING / "rebalancing_hourly.csv"
    )

    numeric_columns = [
        "allocated_vehicles",
        "synthetic_demand",
        "potential_capacity",
        "potential_covered",
        "uncovered_requests",
        "unused_capacity",
        "virtual_reassignments",
    ]

    require_columns(
        df,
        [
            "strategy",
            "target_timestamp",
            "origin_timestamp",
            "synthetic_only",
            *numeric_columns,
        ],
        "Hourly Rebalancing"
    )

    require(
        not df.isna().any().any(),
        "Missing hourly rebalancing values"
    )

    _validate_rebalancing_strategies(df)
    _validate_synthetic_flag(df)

    df = _parse_rebalancing_timestamps(
        df,
        report
    )

    require(
        len(df) == report["test_hours"] * 4,
        "Unexpected hourly row count"
    )

    require(
        not df.duplicated(
            ["strategy", "target_timestamp"]
        ).any(),
        "Duplicate hourly strategy records"
    )

    _validate_integer_counts(
        df,
        numeric_columns,
        "Hourly Rebalancing"
    )

    require(
        df["allocated_vehicles"]
        .eq(report["eligible_vehicles"]).all(),
        "Hourly fleet conservation failure"
    )

    capacity = report["assumptions"][
        "request_capacity_per_vehicle_hour"
    ]

    require(
        (
            df["allocated_vehicles"] * capacity
            == df["potential_capacity"]
        ).all(),
        "Hourly capacity mismatch"
    )

    _validate_coverage_balance(df)

    require(
        df.groupby("target_timestamp")[
            "synthetic_demand"
        ].nunique().eq(1).all(),
        "Strategies use different synthetic demand"
    )

    static = df["strategy"].eq("static")

    require(
        df.loc[static, "virtual_reassignments"]
        .eq(0).all(),
        "Static strategy contains virtual moves"
    )

    constrained = df["strategy"].eq(
        "constrained_predictive"
    )

    move_limit = report["assumptions"][
        "constrained_max_virtual_reassignments_per_hour"
    ]

    require(
        df.loc[
            constrained,
            "virtual_reassignments"
        ].le(move_limit).all(),
        "Constrained move limit exceeded"
    )

    summary = (
        load_rebalancing_summary()
        .set_index("strategy")
        .sort_index()
    )

    hourly_totals = (
        df.groupby("strategy")
        .agg(
            total_synthetic_demand=("synthetic_demand", "sum"),
            total_potential_capacity=("potential_capacity", "sum"),
            total_potential_covered=("potential_covered", "sum"),
            total_uncovered_requests=("uncovered_requests", "sum"),
            total_unused_capacity=("unused_capacity", "sum"),
            total_virtual_reassignments=("virtual_reassignments", "sum"),
        )
        .sort_index()
    )

    require(
        np.array_equal(
            hourly_totals.to_numpy(),
            summary[hourly_totals.columns].to_numpy()
        ),
        "Hourly results do not match strategy summary"
    )

    return df.sort_values(
        ["target_timestamp", "strategy"]
    ).reset_index(drop=True)


# ============================================================
# ZONE-HOUR REBALANCING RESULTS
# ============================================================

def load_rebalancing_zone_hour():

    report = load_rebalancing_report()

    df = load_csv(
        REBALANCING / "rebalancing_zone_hour.csv"
    )

    count_columns = [
        "initial_eligible_vehicles",
        "min_allocated_vehicles",
        "allocated_vehicles",
        "virtual_in",
        "virtual_out",
        "synthetic_demand",
        "potential_capacity",
        "potential_covered",
        "uncovered_requests",
        "unused_capacity",
    ]

    require_columns(
        df,
        [
            "strategy",
            "target_timestamp",
            "origin_timestamp",
            "zone_name",
            "zone_id",
            "prediction_used",
            "catboost_forecast",
            "historical_forecast",
            "synthetic_only",
            *count_columns,
        ],
        "Zone-Hour Rebalancing"
    )

    require(
        not df.drop(
            columns=["prediction_used"]
        ).isna().any().any(),
        "Unexpected missing zone-hour values"
    )

    _validate_rebalancing_strategies(df)
    _validate_rebalancing_zones(df)
    _validate_synthetic_flag(df)

    df = _parse_rebalancing_timestamps(
        df,
        report
    )

    require(
        len(df)
        == report["test_hours"] * 4 * 5,
        "Unexpected zone-hour row count"
    )

    require(
        not df.duplicated(
            [
                "strategy",
                "target_timestamp",
                "zone_name",
            ]
        ).any(),
        "Duplicate zone-hour records"
    )

    static = df["strategy"].eq("static")

    require(
        df["prediction_used"].isna().eq(static).all(),
        "Unexpected prediction_used missing values"
    )

    _validate_integer_counts(
        df,
        count_columns,
        "Zone-Hour Rebalancing"
    )

    _validate_nonnegative(
        df,
        ["catboost_forecast", "historical_forecast"],
        "Frozen Forecasts"
    )

    _validate_nonnegative(
        df.loc[~static],
        ["prediction_used"],
        "Allocation Forecast"
    )

    historical = df["strategy"].eq("historical")

    predictive = df["strategy"].isin(
        ["predictive", "constrained_predictive"]
    )

    require(
        np.allclose(
            df.loc[historical, "prediction_used"],
            df.loc[historical, "historical_forecast"],
            rtol=0,
            atol=1e-8
        ),
        "Historical allocation forecast mismatch"
    )

    require(
        np.allclose(
            df.loc[predictive, "prediction_used"],
            df.loc[predictive, "catboost_forecast"],
            rtol=0,
            atol=1e-8
        ),
        "Predictive allocation forecast mismatch"
    )

    require(
        (
            df["allocated_vehicles"]
            >= df["min_allocated_vehicles"]
        ).all(),
        "Zone allocation floor violated"
    )

    inventory = (
        load_fleet_zone_inventory()
        .set_index("zone_name")
    )

    initial = df["zone_name"].map(
        inventory["eligible_vehicles"]
    )

    require(
        df["initial_eligible_vehicles"].eq(initial).all(),
        "Initial zone allocation mismatch"
    )

    require(
        df["min_allocated_vehicles"]
        .eq(initial.clip(upper=1)).all(),
        "Zone floor mismatch"
    )

    require(
        df.loc[static, "allocated_vehicles"]
        .eq(initial.loc[static]).all(),
        "Static allocation changed"
    )

    capacity = report["assumptions"][
        "request_capacity_per_vehicle_hour"
    ]

    require(
        (
            df["allocated_vehicles"] * capacity
            == df["potential_capacity"]
        ).all(),
        "Zone-hour capacity mismatch"
    )

    require(
        np.array_equal(
            df["potential_covered"].to_numpy(),
            np.minimum(
                df["synthetic_demand"],
                df["potential_capacity"]
            ).to_numpy()
        ),
        "Zone-hour potential coverage mismatch"
    )

    _validate_coverage_balance(df)

    group_keys = [
        "strategy",
        "target_timestamp",
    ]

    totals = (
        df.groupby(group_keys)[
            [
                "allocated_vehicles",
                "synthetic_demand",
                "potential_capacity",
                "potential_covered",
                "uncovered_requests",
                "unused_capacity",
                "virtual_in",
                "virtual_out",
            ]
        ]
        .sum()
        .sort_index()
    )

    require(
        totals["allocated_vehicles"]
        .eq(report["eligible_vehicles"]).all(),
        "Zone-hour fleet conservation failure"
    )

    require(
        totals["virtual_in"]
        .eq(totals["virtual_out"]).all(),
        "Virtual transfer balance failure"
    )

    hourly = (
        load_rebalancing_hourly()
        .set_index(group_keys)
        .sort_index()
    )

    shared_columns = [
        "allocated_vehicles",
        "synthetic_demand",
        "potential_capacity",
        "potential_covered",
        "uncovered_requests",
        "unused_capacity",
    ]

    require(
        totals.index.equals(hourly.index)
        and np.array_equal(
            totals[shared_columns].to_numpy(),
            hourly[shared_columns].to_numpy()
        ),
        "Zone-hour totals do not match hourly results"
    )

    require(
        totals["virtual_in"]
        .eq(hourly["virtual_reassignments"]).all(),
        "Virtual reassignment count mismatch"
    )

    return df.sort_values(
        [
            "target_timestamp",
            "strategy",
            "zone_name",
        ]
    ).reset_index(drop=True)


# ============================================================
# ZONE SUMMARY
# ============================================================

def load_rebalancing_zone_summary():

    load_rebalancing_report()

    df = load_csv(
        REBALANCING / "rebalancing_zone_summary.csv"
    )

    numeric_columns = [
        "mean_allocated_vehicles",
        "total_synthetic_demand",
        "total_potential_covered",
        "total_uncovered_requests",
        "total_unused_capacity",
        "total_virtual_in",
        "total_virtual_out",
        "potential_coverage_pct",
    ]

    require_columns(
        df,
        [
            "strategy",
            "zone_name",
            *numeric_columns,
        ],
        "Zone Summary"
    )

    require(
        not df.isna().any().any(),
        "Missing zone summary values"
    )

    _validate_rebalancing_strategies(df)
    _validate_rebalancing_zones(df)

    require(
        len(df) == 20
        and not df.duplicated(
            ["strategy", "zone_name"]
        ).any(),
        "Invalid zone summary records"
    )

    _validate_nonnegative(
        df,
        numeric_columns,
        "Zone Summary"
    )

    require(
        df["potential_coverage_pct"]
        .between(0, 100).all(),
        "Invalid zone coverage percentage"
    )

    zone_hour = load_rebalancing_zone_hour()

    expected = (
        zone_hour.groupby(
            ["strategy", "zone_name"]
        )
        .agg(
            mean_allocated_vehicles=("allocated_vehicles", "mean"),
            total_synthetic_demand=("synthetic_demand", "sum"),
            total_potential_covered=("potential_covered", "sum"),
            total_uncovered_requests=("uncovered_requests", "sum"),
            total_unused_capacity=("unused_capacity", "sum"),
            total_virtual_in=("virtual_in", "sum"),
            total_virtual_out=("virtual_out", "sum"),
        )
        .sort_index()
    )

    expected["potential_coverage_pct"] = (
        expected["total_potential_covered"]
        / expected["total_synthetic_demand"]
        * 100
    )

    actual = (
        df.set_index(["strategy", "zone_name"])
        .sort_index()
    )

    require(
        actual.index.equals(expected.index),
        "Zone summary index mismatch"
    )

    require(
        np.allclose(
            actual[numeric_columns].to_numpy(dtype=float),
            expected[numeric_columns].to_numpy(dtype=float),
            rtol=0,
            atol=1e-8
        ),
        "Zone summary does not match zone-hour results"
    )

    return actual.reset_index()


# ============================================================
# REBALANCING LOADER SMOKE TEST
# ============================================================

def rebalancing_smoke_test():

    report = load_rebalancing_report()
    snapshot = load_eligible_fleet_snapshot()
    inventory = load_fleet_zone_inventory()
    summary = load_rebalancing_summary()
    hourly = load_rebalancing_hourly()
    zone_hour = load_rebalancing_zone_hour()
    zone_summary = load_rebalancing_zone_summary()

    print("\nFLEET REBALANCING DATA LOADER")
    print("=" * 60)

    print("Report validation:", report["validation_status"])
    print("Source audit:", report["source_audit_status"])
    print("Verified artifacts:", report["verified_artifact_count"])

    print("\nDATASET SHAPES")
    print("Fleet snapshot:", snapshot.shape)
    print("Zone inventory:", inventory.shape)
    print("Strategy summary:", summary.shape)
    print("Hourly results:", hourly.shape)
    print("Zone-hour results:", zone_hour.shape)
    print("Zone summary:", zone_summary.shape)

    print("\nEXPECTED MISSING PREDICTIONS:")
    print(zone_hour["prediction_used"].isna().sum())

    print("\nSTRATEGY PERFORMANCE")

    print(
        summary[
            [
                "strategy",
                "potential_coverage_pct",
                "total_potential_covered",
                "total_virtual_reassignments",
            ]
        ].to_string(index=False)
    )

    print("\nREBALANCING DATA LOADER: SUCCESS")
    

# ============================================================
# SENSITIVITY ANALYSIS DATA LOADERS
# ============================================================

SENSITIVITY_REPORT = SENSITIVITY / "sensitivity_report.json"

SENSITIVITY_EXPERIMENT_COUNTS = {
    "baseline": 1,
    "fleet_size": 6,
    "demand_pressure": 5,
    "vehicle_capacity": 4,
    "move_constraints": 6,
    "forecast_robustness": 41,
    "interaction": 30,
}

SENSITIVITY_SCENARIO_COLUMNS = [
    "scenario_id",
    "experiment",
    "fleet_size",
    "capacity",
    "max_moves",
    "demand_multiplier",
    "forecast_noise",
    "repetition",
    "seed",
]


def load_sensitivity_report():

    report = read_json(SENSITIVITY_REPORT)

    validate_report(report, "Sensitivity Analysis")

    for flag in [
        "actual_dispatch_performed",
        "route_feasibility_validated",
        "test_models_refitted",
        "policies_tuned_on_test",
    ]:
        require(
            report.get(flag) is False,
            f"Invalid sensitivity research flag: {flag}",
        )

    require(
        report["scenario_count"] == 93,
        "Unexpected sensitivity scenario count",
    )

    require(
        report["strategy_evaluations"] == 372,
        "Unexpected strategy evaluation count",
    )

    verified = verify_artifacts(report)

    require(
        verified == 20,
        "Unexpected sensitivity artifact count",
    )

    artifact_paths = {
        (ROOT / item["file"]).resolve()
        for item in report["artifacts"]
    }

    for name in [
        "sensitivity_results.csv",
        "scenario_manifest.csv",
        "baseline_validation_report.json",
    ]:
        require(
            (SENSITIVITY / name).resolve() in artifact_paths,
            f"Missing verified sensitivity artifact: {name}",
        )

    baseline_validation = read_json(
        SENSITIVITY / "baseline_validation_report.json"
    )

    require(
        baseline_validation.get("validation_status") == "PASS",
        "Sensitivity baseline validation failed",
    )

    report["verified_artifact_count"] = verified

    return report


def load_sensitivity_manifest():

    df = load_csv(
        SENSITIVITY / "scenario_manifest.csv"
    )

    require_columns(
        df,
        SENSITIVITY_SCENARIO_COLUMNS,
        "Sensitivity Scenario Manifest",
    )

    require(
        not df.isna().any().any(),
        "Missing scenario manifest values",
    )

    require(
        len(df) == 93,
        "Invalid scenario manifest size",
    )

    require(
        df["scenario_id"].is_unique,
        "Duplicate sensitivity scenario IDs",
    )

    require(
        df["experiment"].value_counts().to_dict()
        == SENSITIVITY_EXPERIMENT_COUNTS,
        "Invalid experiment distribution",
    )

    allowed_values = {
        "fleet_size": [6, 9, 12, 15, 18, 24],
        "capacity": [1, 2, 3, 4],
        "max_moves": [0, 1, 2, 3, 4, 6],
        "demand_multiplier": [0.8, 1.0, 1.2, 1.5, 2.0],
        "forecast_noise": [0.0, 0.05, 0.10, 0.20, 0.30],
    }

    for column, values in allowed_values.items():
        require(
            df[column].isin(values).all(),
            f"Invalid scenario parameter: {column}",
        )

    baseline = df.loc[
        df["experiment"] == "baseline"
    ].iloc[0]

    baseline_parameters = {
        "fleet_size": 12,
        "capacity": 2,
        "max_moves": 2,
        "demand_multiplier": 1.0,
        "forecast_noise": 0.0,
        "repetition": 0,
        "seed": 42,
    }

    for column, value in baseline_parameters.items():
        require(
            baseline[column] == value,
            f"Invalid baseline parameter: {column}",
        )

    interaction = df.loc[
        df["experiment"] == "interaction"
    ]

    expected_pairs = {
        (fleet, demand)
        for fleet in allowed_values["fleet_size"]
        for demand in allowed_values["demand_multiplier"]
    }

    actual_pairs = set(
        zip(
            interaction["fleet_size"],
            interaction["demand_multiplier"],
        )
    )

    require(
        actual_pairs == expected_pairs,
        "Incomplete fleet-demand interaction grid",
    )

    require(
        (
            (interaction["capacity"] == 2)
            & (interaction["max_moves"] == 2)
            & (interaction["forecast_noise"] == 0)
        ).all(),
        "Invalid interaction assumptions",
    )

    robustness = df.loc[
        df["experiment"] == "forecast_robustness"
    ]

    require(
        robustness["forecast_noise"].value_counts().to_dict()
        == {
            0.0: 1,
            0.05: 10,
            0.10: 10,
            0.20: 10,
            0.30: 10,
        },
        "Invalid forecast robustness repetitions",
    )

    require(
        (
            (robustness["fleet_size"] == 12)
            & (robustness["capacity"] == 2)
            & (robustness["max_moves"] == 2)
            & (robustness["demand_multiplier"] == 1.0)
        ).all(),
        "Invalid forecast robustness assumptions",
    )

    return df.reset_index(drop=True)


def load_sensitivity_results():

    report = load_sensitivity_report()
    manifest = load_sensitivity_manifest()

    df = load_csv(
        SENSITIVITY / "sensitivity_results.csv"
    )

    required_columns = SENSITIVITY_SCENARIO_COLUMNS + [
        "strategy",
        "hours",
        "total_synthetic_demand",
        "total_potential_capacity",
        "total_potential_covered",
        "total_uncovered_requests",
        "total_unused_capacity",
        "potential_coverage_pct",
        "capacity_utilization_proxy_pct",
        "total_virtual_reassignments",
        "additional_potential_covered_vs_static",
        "synthetic_only",
        "actual_dispatch_performed",
        "operational_forecast_ready",
        "hypothetical_fleet_size",
    ]

    require_columns(
        df,
        required_columns,
        "Sensitivity Results",
    )

    require(
        not df.isna().any().any(),
        "Missing sensitivity result values",
    )

    require(
        len(df) == report["strategy_evaluations"],
        "Invalid sensitivity results size",
    )

    require(
        not df.duplicated(
            ["scenario_id", "strategy"]
        ).any(),
        "Duplicate scenario-strategy evaluations",
    )

    expected_strategies = set(REBALANCING_STRATEGIES)

    require(
        set(df["strategy"]) == expected_strategies,
        "Unexpected sensitivity strategies",
    )

    require(
        df.groupby("scenario_id")["strategy"]
        .apply(lambda values: set(values) == expected_strategies)
        .all(),
        "Incomplete scenario strategy evaluations",
    )

    result_manifest = (
        df[SENSITIVITY_SCENARIO_COLUMNS]
        .drop_duplicates()
        .sort_values("scenario_id")
        .reset_index(drop=True)
    )

    expected_manifest = (
        manifest[SENSITIVITY_SCENARIO_COLUMNS]
        .sort_values("scenario_id")
        .reset_index(drop=True)
    )

    require(
        result_manifest.equals(expected_manifest),
        "Sensitivity results do not match scenario manifest",
    )

    for flag, expected in {
        "synthetic_only": True,
        "actual_dispatch_performed": False,
        "operational_forecast_ready": False,
    }.items():

        require(
            pd.api.types.is_bool_dtype(df[flag])
            and df[flag].eq(expected).all(),
            f"Invalid sensitivity flag: {flag}",
        )

    require(
        pd.api.types.is_bool_dtype(
            df["hypothetical_fleet_size"]
        )
        and df["hypothetical_fleet_size"]
        .eq(df["fleet_size"] != 12)
        .all(),
        "Invalid hypothetical fleet flag",
    )

    count_columns = [
        "hours",
        "total_synthetic_demand",
        "total_potential_capacity",
        "total_potential_covered",
        "total_uncovered_requests",
        "total_unused_capacity",
        "total_virtual_reassignments",
    ]

    for column in count_columns:
        values = df[column].to_numpy()

        require(
            np.isfinite(values).all()
            and (values >= 0).all()
            and (values == np.floor(values)).all(),
            f"Invalid sensitivity counts: {column}",
        )

    require(
        df["hours"].eq(2516).all(),
        "Invalid sensitivity replay hours",
    )

    require(
        df["total_potential_capacity"].eq(
            df["fleet_size"]
            * df["capacity"]
            * df["hours"]
        ).all(),
        "Invalid sensitivity capacity",
    )

    require(
        (
            df["total_potential_covered"]
            + df["total_uncovered_requests"]
        ).eq(df["total_synthetic_demand"]).all(),
        "Sensitivity demand balance failed",
    )

    require(
        (
            df["total_potential_covered"]
            + df["total_unused_capacity"]
        ).eq(df["total_potential_capacity"]).all(),
        "Sensitivity capacity balance failed",
    )

    require(
        df["total_synthetic_demand"].gt(0).all(),
        "Invalid zero-demand sensitivity scenario",
    )

    calculated_coverage = (
        100
        * df["total_potential_covered"]
        / df["total_synthetic_demand"]
    )

    require(
        np.allclose(
            df["potential_coverage_pct"],
            calculated_coverage,
            rtol=0,
            atol=1e-8,
        ),
        "Sensitivity coverage calculation mismatch",
    )

    require(
        df["potential_coverage_pct"].between(0, 100).all(),
        "Invalid sensitivity coverage percentage",
    )

    require(
        df.groupby("scenario_id")["total_synthetic_demand"]
        .nunique().eq(1).all(),
        "Demand differs between strategies",
    )

    static = df.loc[df["strategy"] == "static"]

    require(
        static["total_virtual_reassignments"].eq(0).all(),
        "Static strategy contains virtual moves",
    )

    static_covered = static.set_index(
        "scenario_id"
    )["total_potential_covered"]

    expected_gain = (
        df["total_potential_covered"]
        - df["scenario_id"].map(static_covered)
    )

    require(
        df["additional_potential_covered_vs_static"]
        .eq(expected_gain).all(),
        "Invalid sensitivity gain versus static",
    )

    constrained = df.loc[
        df["strategy"] == "constrained_predictive"
    ]

    require(
        (
            constrained["total_virtual_reassignments"]
            <= constrained["max_moves"]
            * constrained["hours"]
        ).all(),
        "Constrained strategy exceeds aggregate move bound",
    )

    baseline = df.loc[
        df["experiment"] == "baseline"
    ].set_index("strategy")

    for strategy, coverage in (
        report["baseline"]["coverage_by_strategy"].items()
    ):

        require(
            np.isclose(
                baseline.loc[strategy, "potential_coverage_pct"],
                coverage,
                rtol=0,
                atol=1e-8,
            ),
            f"Baseline coverage mismatch: {strategy}",
        )

    return df.reset_index(drop=True)


def sensitivity_smoke_test():

    report = load_sensitivity_report()
    manifest = load_sensitivity_manifest()
    results = load_sensitivity_results()

    print("\n===== SENSITIVITY DATA VALIDATION =====")

    print(
        "Validation Status:",
        report["validation_status"],
    )

    print(
        "Verified Artifacts:",
        report["verified_artifact_count"],
    )

    print("Scenario Manifest:", manifest.shape)
    print("Sensitivity Results:", results.shape)

    print("\nExperiment Distribution:")
    print(manifest["experiment"].value_counts())

    print("\nStrategy Distribution:")
    print(results["strategy"].value_counts())

    print("\nBaseline Coverage:")

    print(
        results.loc[
            results["experiment"] == "baseline",
            [
                "strategy",
                "potential_coverage_pct",
                "total_virtual_reassignments",
            ],
        ].to_string(index=False)
    )

    print("\nInteraction Scenarios:")

    print(
        results.loc[
            results["experiment"] == "interaction",
            "scenario_id",
        ].nunique()
    )

    print("\nSENSITIVITY DATA LOADER: SUCCESS")


if __name__ == "__main__":
    smoke_test()