"""Offline synthetic fleet sensitivity analysis.

Uses frozen test forecasts and hypothetical capacity scenarios.
No model refitting, operational dispatch or policy tuning.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import sensitivity_config as c

from .sensitivity_scenarios import (
    Scenario,
    generate_scenarios,
)

from .fleet_rebalancing import (
    STRATEGIES,
    load_frozen_forecasts,
    load_fleet_snapshot,
    replay_policies,
    summarize,
)

from .select_models import require


# ============================================================
# FLEET SIZE TRANSFORMATION
# ============================================================

def scale_fleet(initial, target_size):

    initial = np.asarray(initial, dtype=int)

    require(initial.ndim == 1, "Invalid fleet dimensions")
    require(np.all(initial >= 0), "Negative fleet inventory")
    require(initial.sum() > 0, "Empty eligible fleet")
    require(target_size > 0, "Invalid target fleet size")

    if target_size == initial.sum():
        return initial.copy()

    proportions = initial / initial.sum()

    quotas = proportions * target_size

    allocation = np.floor(quotas).astype(int)

    remaining = int(target_size - allocation.sum())

    remainders = quotas - allocation

    order = np.argsort(
        -remainders,
        kind="stable",
    )

    for index in order[:remaining]:
        allocation[index] += 1

    require(
        allocation.sum() == target_size,
        "Fleet scaling conservation failed",
    )

    require(
        np.all(allocation >= 0),
        "Negative scaled allocation",
    )

    require(
        np.all(allocation[initial == 0] == 0),
        "Scaling created supply in an unsupported zone",
    )

    return allocation


# ============================================================
# DEMAND PRESSURE TRANSFORMATION
# ============================================================

def scale_demand(replay, multiplier):

    require(
        np.isfinite(multiplier) and multiplier > 0,
        "Invalid demand multiplier",
    )

    transformed = replay.copy(deep=True)

    transformed["target_demand"] = np.floor(
        transformed["target_demand"].to_numpy(dtype=float)
        * multiplier + 0.5
    ).astype(np.int64)

    for column in (
        "catboost_forecast",
        "historical_forecast",
    ):
        transformed[column] = (
            transformed[column].astype(float)
            * multiplier
        )

    return transformed


# ============================================================
# FORECAST ROBUSTNESS TRANSFORMATION
# ============================================================

def apply_forecast_noise(replay, noise_level, seed):

    require(
        np.isfinite(noise_level) and noise_level >= 0,
        "Invalid forecast noise",
    )

    transformed = replay.copy(deep=True)

    if noise_level == 0:
        return transformed

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=noise_level,
        size=len(transformed),
    )

    predictions = transformed[
        "catboost_forecast"
    ].to_numpy(dtype=float)

    transformed["catboost_forecast"] = np.maximum(
        predictions * (1.0 + noise),
        0.0,
    )

    return transformed


# ============================================================
# SCENARIO PREPARATION
# ============================================================

def prepare_scenario(replay, initial, scenario):

    scaled_initial = scale_fleet(
        initial,
        scenario.fleet_size,
    )

    transformed = scale_demand(
        replay,
        scenario.demand_multiplier,
    )

    transformed = apply_forecast_noise(
        transformed,
        scenario.forecast_noise,
        scenario.seed,
    )

    require(
        len(transformed) == len(replay),
        "Scenario changed replay row count",
    )

    columns = [
        "target_demand",
        "catboost_forecast",
        "historical_forecast",
    ]

    numeric = transformed[columns].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(numeric).all(),
        "Non-finite scenario values",
    )

    require(
        np.all(numeric >= 0),
        "Negative scenario values",
    )

    require(
        transformed["target_timestamp"].equals(
            replay["target_timestamp"]
        ),
        "Scenario changed timestamps",
    )

    return transformed, scaled_initial


# ============================================================
# SINGLE SCENARIO EXECUTION
# ============================================================

def run_scenario(replay, zones, initial, scenario):

    transformed, scaled_initial = prepare_scenario(
        replay,
        initial,
        scenario,
    )

    hourly, zone_rows = replay_policies(
        replay=transformed,
        zones=zones,
        initial=scaled_initial,
        capacity=scenario.capacity,
        max_moves=scenario.max_moves,
    )

    summary = summarize(hourly)

    require(
        len(summary) == len(STRATEGIES),
        "Incomplete strategy comparison",
    )

    require(
        summary["total_synthetic_demand"].nunique() == 1,
        "Strategies received different demand",
    )

    require(
        summary["total_potential_capacity"].nunique() == 1,
        "Strategies received different capacity",
    )

    require(
        hourly["allocated_vehicles"].eq(
            scenario.fleet_size
        ).all(),
        "Scenario fleet conservation failed",
    )

    require(
        (
            summary["total_potential_covered"]
            + summary["total_uncovered_requests"]
            == summary["total_synthetic_demand"]
        ).all(),
        "Scenario demand conservation failed",
    )

    require(
        summary["potential_coverage_pct"]
        .between(0, 100)
        .all(),
        "Invalid potential coverage",
    )

    constrained = hourly.loc[
        hourly["strategy"].eq("constrained_predictive")
    ]

    require(
        constrained["virtual_reassignments"]
        .le(scenario.max_moves)
        .all(),
        "Scenario move constraint failed",
    )

    for key, value in asdict(scenario).items():
        summary[key] = value

    summary["synthetic_only"] = True

    summary["actual_dispatch_performed"] = False

    summary["operational_forecast_ready"] = False

    summary["hypothetical_fleet_size"] = (
        scenario.fleet_size != int(initial.sum())
    )

    return summary


# ============================================================
# BASELINE SMOKE TEST
# ============================================================

def smoke_test():

    replay, zones, _ = load_frozen_forecasts()

    _, inventory, initial = load_fleet_snapshot(zones)

    require(
        len(zones) == c.EXPECTED_ZONE_COUNT,
        "Unexpected zone count",
    )

    require(
        int(initial.sum()) == c.BASELINE_ELIGIBLE_VEHICLES,
        "Original eligible fleet changed",
    )

    baseline = Scenario(
        scenario_id="baseline",
        experiment="baseline",
    )

    # Only the first 24 consecutive test hours.
    timestamps = sorted(
        replay["target_timestamp"].unique()
    )[:24]

    sample = replay.loc[
        replay["target_timestamp"].isin(timestamps)
    ].copy()

    original_sample = sample.copy(deep=True)

    original_initial = initial.copy()

    print("\n===== FLEET INVENTORY =====\n")

    print(inventory.to_string(index=False))

    print("\n===== BASELINE SMOKE TEST =====\n")

    summary = run_scenario(
        sample,
        zones,
        initial,
        baseline,
    )

    require(
        sample.equals(original_sample),
        "Original replay was modified",
    )

    require(
        np.array_equal(initial, original_initial),
        "Original fleet was modified",
    )

    require(
        summary["hours"].eq(len(timestamps)).all(),
        "Unexpected smoke test hour count",
    )

    print(
        summary[
            [
                "strategy",
                "hours",
                "fleet_size",
                "potential_coverage_pct",
                "total_uncovered_requests",
                "total_virtual_reassignments",
            ]
        ].to_string(index=False)
    )

    print("\n===== FLEET SCALING CHECK =====\n")

    for size in c.FLEET_SIZES:

        scaled = scale_fleet(initial, size)

        print(
            f"Fleet {size:2d}: "
            f"{scaled.tolist()} | "
            f"Total: {scaled.sum()}"
        )

    print("\nSENSITIVITY ENGINE: SMOKE TEST SUCCESS")


# ============================================================
# FULL EXPERIMENT EXECUTION
# ============================================================

def run_all():

    replay, zones, _ = load_frozen_forecasts()

    _, _, initial = load_fleet_snapshot(zones)

    require(
        len(zones) == c.EXPECTED_ZONE_COUNT,
        "Unexpected zone count",
    )

    require(
        int(initial.sum()) == c.BASELINE_ELIGIBLE_VEHICLES,
        "Original eligible fleet changed",
    )

    scenarios = generate_scenarios()

    results = []

    for index, scenario in enumerate(
        scenarios,
        start=1,
    ):

        print(
            f"[{index}/{len(scenarios)}] "
            f"{scenario.scenario_id}",
            flush=True,
        )

        summary = run_scenario(
            replay,
            zones,
            initial,
            scenario,
        )

        results.append(summary)

    results = pd.concat(
        results,
        ignore_index=True,
    )

    require(
        len(results) == len(scenarios) * len(STRATEGIES),
        "Incomplete experiment results",
    )

    require(
        not results.duplicated(
            ["scenario_id", "strategy"]
        ).any(),
        "Duplicate scenario-strategy results",
    )

    c.OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = c.OUT / "sensitivity_results.csv"

    results.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nTotal scenarios:", len(scenarios))

    print("Strategy evaluations:", len(results))

    print("Output:", output)

    print("\nSENSITIVITY ANALYSIS: SUCCESS")


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Execute all sensitivity scenarios",
    )

    args = parser.parse_args()

    if args.full:
        run_all()
    else:
        smoke_test()


if __name__ == "__main__":
    main()