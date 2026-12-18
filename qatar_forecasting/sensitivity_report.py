"""Generate the final synthetic sensitivity research report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import sensitivity_config as c

from .sensitivity_visualization import (
    load_results,
    OUT as VIS_OUT,
)

from .select_models import (
    require,
    read_json,
    write_json,
    sha256,
    relative,
)


RESULTS = c.OUT / "sensitivity_results.csv"

MANIFEST = c.OUT / "scenario_manifest.csv"

BASELINE_VALIDATION = (
    c.OUT / "baseline_validation_report.json"
)

JSON_REPORT = c.OUT / "sensitivity_report.json"

MD_REPORT = c.OUT / "sensitivity_report.md"


# ============================================================
# BASELINE PERFORMANCE
# ============================================================

def baseline_analysis(df):

    baseline = df.loc[
        df["experiment"].eq("baseline")
    ].set_index("strategy")

    static = baseline.loc["static"]

    historical = baseline.loc["historical"]

    constrained = baseline.loc[
        "constrained_predictive"
    ]

    gain = (
        constrained["potential_coverage_pct"]
        - static["potential_coverage_pct"]
    )

    additional = (
        constrained["total_potential_covered"]
        - static["total_potential_covered"]
    )

    historical_moves = int(
        historical["total_virtual_reassignments"]
    )

    constrained_moves = int(
        constrained["total_virtual_reassignments"]
    )

    move_reduction = (
        100 * (1 - constrained_moves / historical_moves)
        if historical_moves > 0
        else None
    )

    return {
        "hours": int(static["hours"]),

        "eligible_vehicles": int(static["fleet_size"]),

        "coverage_by_strategy": {
            strategy: float(row["potential_coverage_pct"])
            for strategy, row in baseline.iterrows()
        },

        "constrained_gain_vs_static_pp": float(gain),

        "additional_potential_covered": int(additional),

        "historical_virtual_moves": historical_moves,

        "constrained_virtual_moves": constrained_moves,

        "virtual_move_reduction_vs_historical_pct":
            move_reduction,
    }


# ============================================================
# ONE-FACTOR SENSITIVITY
# ============================================================

def factor_analysis(df, experiment, parameter):

    subset = df.loc[
        df["experiment"].eq(experiment)
    ]

    matrix = subset.pivot(
        index=parameter,
        columns="strategy",
        values="potential_coverage_pct",
    ).sort_index()

    matrix["gain_vs_static_pp"] = (
        matrix["constrained_predictive"]
        - matrix["static"]
    )

    records = (
        matrix.reset_index()
        .to_dict(orient="records")
    )

    return records


# ============================================================
# MOVE CONSTRAINT ANALYSIS
# ============================================================

def move_analysis(df):

    subset = df.loc[
        df["experiment"].eq("move_constraints")
        & df["strategy"].eq("constrained_predictive")
    ].sort_values("max_moves")

    maximum_coverage = float(
        subset["potential_coverage_pct"].max()
    )

    matching = subset.loc[
        np.isclose(
            subset["potential_coverage_pct"],
            maximum_coverage,
            rtol=0,
            atol=1e-9,
        )
    ]

    minimum_limit = int(
        matching["max_moves"].min()
    )

    return {
        "maximum_observed_coverage_pct":
            maximum_coverage,

        "minimum_tested_limit_matching_maximum":
            minimum_limit,

        "interpretation": (
            "Descriptive held-out sensitivity finding. "
            "Not an operational parameter recommendation."
        ),

        "results": subset[
            [
                "max_moves",
                "potential_coverage_pct",
                "total_virtual_reassignments",
            ]
        ].to_dict(orient="records"),
    }


# ============================================================
# FORECAST ROBUSTNESS
# ============================================================

def robustness_analysis(df):

    subset = df.loc[
        df["experiment"].eq("forecast_robustness")
    ]

    stats = (
        subset.groupby(
            ["forecast_noise", "strategy"]
        )["potential_coverage_pct"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )

    means = stats.pivot(
        index="forecast_noise",
        columns="strategy",
        values="mean",
    ).sort_index()

    crossover = means.loc[
        (means["historical"] > means["predictive"])
        & (
            means["historical"]
            > means["constrained_predictive"]
        )
    ]

    first_level = (
        float(crossover.index.min())
        if not crossover.empty
        else None
    )

    records = (
        stats.astype(object)
        .where(pd.notna(stats), None)
        .to_dict(orient="records")
    )

    return {
        "noise_type": (
            "Independent Gaussian multiplicative "
            "perturbations applied to CatBoost forecasts"
        ),

        "repetitions_per_positive_noise_level":
            c.NOISE_REPETITIONS,

        "first_tested_noise_level_historical_exceeds_both":
            first_level,

        "interpretation": (
            "Observed crossover under synthetic noise. "
            "Not a validated forecast confidence threshold."
        ),

        "statistics": records,
    }


# ============================================================
# INTERACTION ANALYSIS
# ============================================================

def interaction_analysis(df):

    subset = df.loc[
        df["experiment"].eq("interaction")
    ]

    matrix = subset.pivot(
        index=["fleet_size", "demand_multiplier"],
        columns="strategy",
        values="potential_coverage_pct",
    )

    matrix["gain_vs_static_pp"] = (
        matrix["constrained_predictive"]
        - matrix["static"]
    )

    gains = matrix["gain_vs_static_pp"]

    maximum = gains.idxmax()

    minimum = gains.idxmin()

    return {
        "scenario_count": len(matrix),

        "positive_gain_scenarios":
            int((gains > 1e-9).sum()),

        "negative_gain_scenarios":
            int((gains < -1e-9).sum()),

        "equal_coverage_scenarios":
            int((gains.abs() <= 1e-9).sum()),

        "maximum_gain": {
            "fleet_size": int(maximum[0]),
            "demand_multiplier": float(maximum[1]),
            "gain_pp": float(gains.max()),
        },

        "minimum_gain": {
            "fleet_size": int(minimum[0]),
            "demand_multiplier": float(minimum[1]),
            "gain_pp": float(gains.min()),
        },

        "results": (
            matrix.reset_index()
            .to_dict(orient="records")
        ),
    }


# ============================================================
# ARTIFACT INTEGRITY
# ============================================================

def collect_artifacts():

    html_files = sorted(VIS_OUT.glob("*.html"))

    csv_files = sorted(VIS_OUT.glob("*.csv"))

    require(
        len(html_files) == 10,
        "Expected ten HTML visualizations",
    )

    require(
        len(csv_files) == 6,
        "Expected six visualization tables",
    )

    files = [
        RESULTS,
        MANIFEST,
        BASELINE_VALIDATION,
        c.OUT / "baseline_comparison.csv",
        *html_files,
        *csv_files,
    ]

    artifacts = []

    for path in files:

        require(
            path.is_file(),
            f"Missing artifact: {path}",
        )

        require(
            path.stat().st_size > 0,
            f"Empty artifact: {path}",
        )

        artifacts.append({
            "file": relative(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

    return artifacts


# ============================================================
# MARKDOWN TABLE HELPER
# ============================================================

def markdown_table(records):

    if not records:
        return "No records."

    columns = list(records[0].keys())

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |",
    ]

    for record in records:

        values = []

        for column in columns:

            value = record[column]

            if isinstance(value, float):
                value = f"{value:.4f}"

            elif value is None:
                value = "N/A"

            values.append(str(value))

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


# ============================================================
# MARKDOWN REPORT
# ============================================================

def build_markdown(report):

    baseline = report["baseline"]

    moves = report["move_constraints"]

    robustness = report["forecast_robustness"]

    interaction = report["interaction"]

    coverage = baseline["coverage_by_strategy"]

    lines = [
        "# Robotaxi Fleet Sensitivity Analysis",
        "",
        "## Mowasalat — Research Demonstration",
        "",
        "> Synthetic research simulation only. "
        "Not validated for operational deployment.",
        "",
        "## 1. Executive Summary",
        "",
        f"- Scenarios: {report['scenario_count']}",
        f"- Strategy evaluations: "
        f"{report['strategy_evaluations']}",
        f"- Hours per scenario: {baseline['hours']}",
        f"- Baseline eligible vehicles: "
        f"{baseline['eligible_vehicles']}",
        "",
        "## 2. Experimental Methodology",
        "",
        "Frozen CatBoost and Historical Mean forecasts "
        "were evaluated using four fleet allocation "
        "strategies.",
        "",
        "Fleet size, demand pressure, vehicle capacity, "
        "virtual move constraints and forecast noise "
        "were varied under hypothetical conditions.",
        "",
        "No models were refitted and no policies were "
        "tuned using held-out results.",
        "",
        "## 3. Baseline Performance",
        "",
        markdown_table([
            {
                "strategy": strategy,
                "potential_coverage_pct": value,
            }
            for strategy, value in coverage.items()
        ]),
        "",
        f"- Constrained Predictive gain versus Static: "
        f"{baseline['constrained_gain_vs_static_pp']:.4f} pp",
        "",
        f"- Additional potentially covered requests: "
        f"{baseline['additional_potential_covered']}",
        "",
        f"- Historical virtual moves: "
        f"{baseline['historical_virtual_moves']}",
        "",
        f"- Constrained Predictive virtual moves: "
        f"{baseline['constrained_virtual_moves']}",
        "",
        "## 4. Fleet Size Sensitivity",
        "",
        markdown_table(report["fleet_size"]),
        "",
        "## 5. Demand Pressure Analysis",
        "",
        markdown_table(report["demand_pressure"]),
        "",
        "## 6. Vehicle Capacity Sensitivity",
        "",
        markdown_table(report["vehicle_capacity"]),
        "",
        "## 7. Rebalancing Constraints",
        "",
        markdown_table(moves["results"]),
        "",
        f"Minimum tested move limit matching maximum "
        f"observed coverage: "
        f"{moves['minimum_tested_limit_matching_maximum']}",
        "",
        moves["interpretation"],
        "",
        "## 8. Forecast Robustness",
        "",
        markdown_table(robustness["statistics"]),
        "",
        f"First tested noise level where Historical "
        f"exceeds both predictive strategies: "
        f"{robustness['first_tested_noise_level_historical_exceeds_both']}",
        "",
        robustness["interpretation"],
        "",
        "## 9. Fleet and Demand Interaction",
        "",
        f"- Interaction scenarios: "
        f"{interaction['scenario_count']}",
        "",
        f"- Positive gain scenarios: "
        f"{interaction['positive_gain_scenarios']}",
        "",
        f"- Negative gain scenarios: "
        f"{interaction['negative_gain_scenarios']}",
        "",
        f"- Equal coverage scenarios: "
        f"{interaction['equal_coverage_scenarios']}",
        "",
        markdown_table(interaction["results"]),
        "",
        "## 10. Business Implications",
        "",
        *[
            f"- {item}"
            for item in report["business_implications"]
        ],
        "",
        "## 11. Research Limitations",
        "",
        *[
            f"- {item}"
            for item in report["limitations"]
        ],
        "",
        "## 12. Data Provenance and Artifact Integrity",
        "",
        "All demand and fleet experiments are synthetic.",
        "",
        "Source and output fingerprints are recorded "
        "in sensitivity_report.json.",
        "",
        "### Interactive Visualizations",
        "",
    ]

    for artifact in report["artifacts"]:

        if artifact["file"].endswith(".html"):

            filename = artifact["file"].split("/")[-1]

            lines.append(
                f"- [{filename}](visualizations/{filename})"
            )

    return "\n".join(lines) + "\n"


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_results()

    require(
        not df.isna().any().any(),
        "Missing sensitivity result values",
    )

    validation = read_json(BASELINE_VALIDATION)

    require(
        validation["validation_status"] == "PASS",
        "Baseline validation not passed",
    )

    report = {
        "project": "Mowasalat Robotaxi Research",

        "analysis": "Fleet Sensitivity Analysis",

        "validation_status": "PASS",

        "synthetic_only": True,

        "actual_dispatch_performed": False,

        "operational_forecast_ready": False,

        "route_feasibility_validated": False,

        "test_models_refitted": False,

        "policies_tuned_on_test": False,

        "scenario_count":
            int(df["scenario_id"].nunique()),

        "strategy_evaluations": len(df),

        "baseline": baseline_analysis(df),

        "fleet_size": factor_analysis(
            df, "fleet_size", "fleet_size"
        ),

        "demand_pressure": factor_analysis(
            df, "demand_pressure", "demand_multiplier"
        ),

        "vehicle_capacity": factor_analysis(
            df, "vehicle_capacity", "capacity"
        ),

        "move_constraints": move_analysis(df),

        "forecast_robustness": robustness_analysis(df),

        "interaction": interaction_analysis(df),

        "business_implications": [
            "Fleet capacity planning should be evaluated "
            "alongside allocation intelligence.",

            "Constrained predictive allocation may reduce "
            "virtual reassignment activity under some "
            "synthetic conditions.",

            "Forecast confidence monitoring and fallback "
            "policies warrant further research.",

            "Operational parameter selection requires "
            "independent validation and cost analysis.",
        ],

        "limitations": [
            "Synthetic demand and hypothetical fleet sizes.",

            "Potential coverage is not completed trip count.",

            "Virtual moves do not represent actual "
            "vehicle journeys.",

            "No travel time, traffic or route feasibility "
            "constraints are modeled.",

            "No passenger waiting time or queue dynamics.",

            "No operational cost or profitability model.",

            "Forecast noise is simulated and not "
            "empirically calibrated.",

            "Held-out sensitivity findings are descriptive "
            "and must not be used for test-set policy tuning.",

            "No claims about actual Mowasalat "
            "operational performance.",
        ],

        "artifacts": collect_artifacts(),
    }

    write_json(JSON_REPORT, report)

    MD_REPORT.write_text(
        build_markdown(report),
        encoding="utf-8",
    )

    print("\n===== SENSITIVITY REPORT =====\n")

    print("Scenarios:", report["scenario_count"])

    print(
        "Strategy evaluations:",
        report["strategy_evaluations"],
    )

    print(
        "Baseline gain (pp):",
        round(
            report["baseline"][
                "constrained_gain_vs_static_pp"
            ],
            4,
        ),
    )

    print(
        "Additional potential coverage:",
        report["baseline"][
            "additional_potential_covered"
        ],
    )

    print(
        "Minimum tested move limit:",
        report["move_constraints"][
            "minimum_tested_limit_matching_maximum"
        ],
    )

    print(
        "First observed noise crossover:",
        report["forecast_robustness"][
            "first_tested_noise_level_historical_exceeds_both"
        ],
    )

    print("\n===== INTERACTION FINDINGS =====\n")

    for key in (
        "positive_gain_scenarios",
        "negative_gain_scenarios",
        "equal_coverage_scenarios",
        "maximum_gain",
        "minimum_gain",
    ):

        print(f"{key}: {report['interaction'][key]}")

    print(
        "\nFingerprinted artifacts:",
        len(report["artifacts"]),
    )

    print("JSON:", JSON_REPORT)

    print("Markdown:", MD_REPORT)

    print("\nSENSITIVITY REPORT: SUCCESS")


if __name__ == "__main__":
    main()