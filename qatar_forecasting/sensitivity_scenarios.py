"""Generate reproducible synthetic sensitivity scenarios."""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace

import numpy as np
import pandas as pd

from . import sensitivity_config as c


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    experiment: str

    fleet_size: int = c.BASELINE_ELIGIBLE_VEHICLES
    capacity: int = c.BASELINE_CAPACITY
    max_moves: int = c.BASELINE_MAX_MOVES
    demand_multiplier: float = c.BASELINE_DEMAND_MULTIPLIER
    forecast_noise: float = c.BASELINE_FORECAST_NOISE

    repetition: int = 0
    seed: int = c.RANDOM_SEED


def generate_scenarios():

    baseline = Scenario(
        scenario_id="baseline",
        experiment="baseline",
    )

    scenarios = [baseline]

    # Experiment 01 - Fleet size
    for size in c.FLEET_SIZES:
        scenarios.append(
            replace(
                baseline,
                scenario_id=f"fleet_{size}",
                experiment="fleet_size",
                fleet_size=size,
            )
        )

    # Experiment 02 - Demand pressure
    for multiplier in c.DEMAND_MULTIPLIERS:
        scenarios.append(
            replace(
                baseline,
                scenario_id=f"demand_{multiplier:.2f}",
                experiment="demand_pressure",
                demand_multiplier=multiplier,
            )
        )

    # Experiment 03 - Vehicle capacity
    for capacity in c.VEHICLE_CAPACITIES:
        scenarios.append(
            replace(
                baseline,
                scenario_id=f"capacity_{capacity}",
                experiment="vehicle_capacity",
                capacity=capacity,
            )
        )

    # Experiment 04 - Move constraints
    for moves in c.MOVE_LIMITS:
        scenarios.append(
            replace(
                baseline,
                scenario_id=f"moves_{moves}",
                experiment="move_constraints",
                max_moves=moves,
            )
        )

    # Experiment 05 - Forecast robustness
    for noise in c.FORECAST_NOISE_LEVELS:

        repetitions = (
            1 if noise == 0
            else c.NOISE_REPETITIONS
        )

        for repetition in range(repetitions):

            scenarios.append(
                replace(
                    baseline,
                    scenario_id=(
                        f"noise_{noise:.2f}_"
                        f"rep_{repetition:02d}"
                    ),
                    experiment="forecast_robustness",
                    forecast_noise=noise,
                    repetition=repetition,
                    seed=c.RANDOM_SEED + repetition,
                )
            )

    # Experiment 06 - Interaction analysis
    for size in c.INTERACTION_FLEET_SIZES:
        for multiplier in c.INTERACTION_DEMAND_MULTIPLIERS:

            scenarios.append(
                replace(
                    baseline,
                    scenario_id=(
                        f"interaction_fleet_{size}_"
                        f"demand_{multiplier:.2f}"
                    ),
                    experiment="interaction",
                    fleet_size=size,
                    demand_multiplier=multiplier,
                )
            )

    validate_scenarios(scenarios)

    return scenarios


def validate_scenarios(scenarios):

    ids = [s.scenario_id for s in scenarios]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scenario IDs")

    for scenario in scenarios:

        if scenario.fleet_size < 1:
            raise ValueError("Invalid fleet size")

        if scenario.capacity < 1:
            raise ValueError("Invalid vehicle capacity")

        if scenario.max_moves < 0:
            raise ValueError("Invalid move limit")

        if (
            not np.isfinite(scenario.demand_multiplier)
            or scenario.demand_multiplier <= 0
        ):
            raise ValueError("Invalid demand multiplier")

        if (
            not np.isfinite(scenario.forecast_noise)
            or scenario.forecast_noise < 0
        ):
            raise ValueError("Invalid forecast noise")


def scenarios_to_dataframe(scenarios):

    return pd.DataFrame(
        [asdict(scenario) for scenario in scenarios]
    )


def main():

    scenarios = generate_scenarios()

    df = scenarios_to_dataframe(scenarios)

    c.OUT.mkdir(parents=True, exist_ok=True)

    output = c.OUT / "scenario_manifest.csv"

    df.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== SENSITIVITY SCENARIOS =====\n")

    print(
        df.groupby("experiment")
        .size()
        .to_string()
    )

    print("\nTotal scenarios:", len(df))
    print("Unique IDs:", df["scenario_id"].nunique())
    print("Output:", output)

    print("\nSCENARIO GENERATION: SUCCESS")


if __name__ == "__main__":
    main()