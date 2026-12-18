"""Validate sensitivity baseline against original fleet replay."""

import numpy as np
import pandas as pd

from . import sensitivity_config as c

from .sensitivity_scenarios import Scenario

from .sensitivity_analysis import run_scenario

from .fleet_rebalancing import (
    OUT as REBALANCING_OUT,
    FLEET,
    PREDICTIONS,
    FINAL_REPORT,
    MANIFEST,
    load_frozen_forecasts,
    load_fleet_snapshot,
)

from .select_models import (
    require,
    read_json,
    write_json,
    sha256,
)


def main():

    report_path = (
        REBALANCING_OUT
        / "fleet_rebalancing_report.json"
    )

    summary_path = (
        REBALANCING_OUT
        / "rebalancing_summary.csv"
    )

    report = read_json(report_path)

    require(
        report["validation_status"] == "PASS",
        "Original rebalancing validation failed",
    )

    require(
        report["synthetic_only"] is True,
        "Unexpected original data provenance",
    )

    # Verify original source fingerprints.
    source_checks = {
        "fleet_source_sha256": FLEET,
        "forecast_sha256": PREDICTIONS,
        "final_test_report_sha256": FINAL_REPORT,
        "selection_manifest_sha256": MANIFEST,
    }

    for key, path in source_checks.items():

        require(
            sha256(path) == report[key],
            f"Original source changed: {key}",
        )

    # Verify original summary artifact.
    matches = [
        artifact
        for artifact in report["artifacts"]
        if artifact["file"].endswith(
            "/rebalancing_summary.csv"
        )
    ]

    require(
        len(matches) == 1,
        "Original summary artifact missing",
    )

    require(
        sha256(summary_path) == matches[0]["sha256"],
        "Original summary file changed",
    )

    assumptions = report["assumptions"]

    require(
        assumptions["request_capacity_per_vehicle_hour"]
        == c.BASELINE_CAPACITY,
        "Baseline capacity mismatch",
    )

    require(
        assumptions[
            "constrained_max_virtual_reassignments_per_hour"
        ] == c.BASELINE_MAX_MOVES,
        "Baseline move limit mismatch",
    )

    original = pd.read_csv(summary_path)

    replay, zones, _ = load_frozen_forecasts()

    _, _, initial = load_fleet_snapshot(zones)

    require(
        int(initial.sum())
        == c.BASELINE_ELIGIBLE_VEHICLES,
        "Baseline fleet size mismatch",
    )

    baseline = Scenario(
        scenario_id="baseline",
        experiment="baseline",
    )

    print(
        "\nRunning full baseline validation...",
        flush=True,
    )

    reproduced = run_scenario(
        replay,
        zones,
        initial,
        baseline,
    )

    original = (
        original
        .set_index("strategy")
        .sort_index()
    )

    reproduced = (
        reproduced
        .set_index("strategy")
        .sort_index()
    )

    require(
        original.index.equals(reproduced.index),
        "Strategy mismatch",
    )

    integer_metrics = [
        "hours",
        "total_synthetic_demand",
        "total_potential_capacity",
        "total_potential_covered",
        "total_uncovered_requests",
        "total_unused_capacity",
        "total_virtual_reassignments",
    ]

    float_metrics = [
        "potential_coverage_pct",
        "capacity_utilization_proxy_pct",
        "mean_virtual_reassignments_per_hour",
        "uncovered_reduction_vs_static_pct",
    ]

    checks = []

    for metric in integer_metrics:

        passed = np.array_equal(
            original[metric].to_numpy(),
            reproduced[metric].to_numpy(),
        )

        require(
            passed,
            f"Baseline mismatch: {metric}",
        )

        checks.append(metric)

        print(f"PASS | {metric}")

    for metric in float_metrics:

        passed = np.allclose(
            original[metric].to_numpy(dtype=float),
            reproduced[metric].to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
            equal_nan=True,
        )

        require(
            passed,
            f"Baseline mismatch: {metric}",
        )

        checks.append(metric)

        print(f"PASS | {metric}")

    comparison = pd.DataFrame({
        "original_coverage_pct":
            original["potential_coverage_pct"],

        "reproduced_coverage_pct":
            reproduced["potential_coverage_pct"],
    })

    comparison["difference_pp"] = (
        comparison["reproduced_coverage_pct"]
        - comparison["original_coverage_pct"]
    )

    print("\n===== BASELINE COMPARISON =====\n")

    print(comparison.to_string())

    c.OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        c.OUT / "baseline_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        encoding="utf-8-sig",
    )

    validation_report = {
        "validation_status": "PASS",
        "synthetic_only": True,
        "strategies_validated": len(original),
        "metrics_validated": len(checks),
        "validated_metrics": checks,
        "test_hours": int(original["hours"].iloc[0]),
        "eligible_vehicles": int(initial.sum()),
        "original_report_sha256": sha256(report_path),
        "original_summary_sha256": sha256(summary_path),
        "comparison_sha256": sha256(comparison_path),
        "test_models_refitted": False,
        "policies_tuned_on_test": False,
        "actual_dispatch_performed": False,
    }

    write_json(
        c.OUT / "baseline_validation_report.json",
        validation_report,
    )

    print("\nMetrics validated:", len(checks))

    print("Strategies validated:", len(original))

    print("\nBASELINE REPRODUCIBILITY: PASS")


if __name__ == "__main__":
    main()