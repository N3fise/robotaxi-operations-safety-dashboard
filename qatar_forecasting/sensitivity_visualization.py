"""Interactive visualization of synthetic sensitivity experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import sensitivity_config as c
from .sensitivity_scenarios import generate_scenarios
from .fleet_rebalancing import STRATEGIES
from .select_models import require


INPUT = c.OUT / "sensitivity_results.csv"
OUT = c.OUT / "visualizations"

COLORS = {
    "static": "#94A3B8",
    "historical": "#F59E0B",
    "predictive": "#3B82F6",
    "constrained_predictive": "#10B981",
}

NAMES = {
    "static": "Static",
    "historical": "Historical",
    "predictive": "Predictive",
    "constrained_predictive": "Constrained Predictive",
}

DISCLAIMER = (
    "Synthetic research simulation | "
    "Potential coverage only | "
    "Not validated for operational deployment"
)


# ============================================================
# LOAD AND VALIDATE RESULTS
# ============================================================

def load_results():

    df = pd.read_csv(INPUT)

    scenarios = generate_scenarios()

    require(
        len(df) == len(scenarios) * len(STRATEGIES),
        "Unexpected result count",
    )

    require(
        not df.duplicated(
            ["scenario_id", "strategy"]
        ).any(),
        "Duplicate results",
    )

    expected = {
        (scenario.scenario_id, strategy)
        for scenario in scenarios
        for strategy in STRATEGIES
    }

    actual = set(
        zip(df["scenario_id"], df["strategy"])
    )

    require(
        actual == expected,
        "Incomplete scenario-strategy combinations",
    )

    require(
        df["potential_coverage_pct"]
        .between(0, 100)
        .all(),
        "Invalid coverage values",
    )

    require(
        df["synthetic_only"].eq(True).all(),
        "Unexpected data provenance",
    )

    require(
        df["actual_dispatch_performed"].eq(False).all(),
        "Unexpected dispatch flag",
    )

    require(
        df["operational_forecast_ready"].eq(False).all(),
        "Unexpected operational readiness flag",
    )

    return df


# ============================================================
# SHARED CHART STYLE
# ============================================================

def style_figure(fig, title, x_title, y_title):

    fig.update_layout(
        title={
            "text": title,
            "x": 0.02,
        },
        template="plotly_dark",
        font=dict(
            family="Arial",
            size=13,
        ),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#111827",
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend_title_text="Strategy",
        hovermode="x unified",
        height=550,
        margin=dict(
            l=70,
            r=35,
            t=90,
            b=110,
        ),
    )

    fig.add_annotation(
        text=DISCLAIMER,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.22,
        showarrow=False,
        xanchor="left",
        font=dict(
            size=10,
            color="#94A3B8",
        ),
    )

    return fig


def save_figure(fig, filename):

    path = OUT / filename

    fig.write_html(
        path,
        include_plotlyjs=True,
        full_html=True,
    )

    print(f"CREATED | {filename}")


# ============================================================
# 01 - FLEET SIZE
# ============================================================

def fleet_size_chart(df):

    subset = df.loc[
        df["experiment"].eq("fleet_size")
    ]

    fig = go.Figure()

    for strategy in STRATEGIES:

        data = subset.loc[
            subset["strategy"].eq(strategy)
        ].sort_values("fleet_size")

        fig.add_trace(
            go.Scatter(
                x=data["fleet_size"],
                y=data["potential_coverage_pct"],
                name=NAMES[strategy],
                mode="lines+markers",
                line=dict(
                    color=COLORS[strategy],
                    width=3,
                ),
            )
        )

    style_figure(
        fig,
        "Fleet Size Sensitivity",
        "Hypothetical eligible vehicles",
        "Potential coverage (%)",
    )

    fig.update_yaxes(range=[0, 100])

    fig.add_vline(
        x=c.BASELINE_ELIGIBLE_VEHICLES,
        line_dash="dash",
        annotation_text="Baseline fleet",
    )

    save_figure(
        fig,
        "01_fleet_size_sensitivity.html",
    )


# ============================================================
# 02 - DEMAND PRESSURE
# ============================================================

def demand_pressure_chart(df):

    subset = df.loc[
        df["experiment"].eq("demand_pressure")
    ]

    fig = go.Figure()

    for strategy in STRATEGIES:

        data = subset.loc[
            subset["strategy"].eq(strategy)
        ].sort_values("demand_multiplier")

        fig.add_trace(
            go.Scatter(
                x=data["demand_multiplier"],
                y=data["potential_coverage_pct"],
                name=NAMES[strategy],
                mode="lines+markers",
                line=dict(
                    color=COLORS[strategy],
                    width=3,
                ),
            )
        )

    style_figure(
        fig,
        "Demand Pressure Sensitivity",
        "Synthetic demand multiplier",
        "Potential coverage (%)",
    )

    fig.update_yaxes(range=[0, 100])

    fig.add_vline(
        x=1.0,
        line_dash="dash",
        annotation_text="Baseline demand",
    )

    save_figure(
        fig,
        "02_demand_pressure.html",
    )


# ============================================================
# 03 - VEHICLE CAPACITY
# ============================================================

def vehicle_capacity_chart(df):

    subset = df.loc[
        df["experiment"].eq("vehicle_capacity")
    ]

    fig = go.Figure()

    for strategy in STRATEGIES:

        data = subset.loc[
            subset["strategy"].eq(strategy)
        ].sort_values("capacity")

        fig.add_trace(
            go.Bar(
                x=data["capacity"],
                y=data["potential_coverage_pct"],
                name=NAMES[strategy],
                marker_color=COLORS[strategy],
            )
        )

    style_figure(
        fig,
        "Vehicle Capacity Sensitivity",
        "Potential requests per vehicle-hour",
        "Potential coverage (%)",
    )

    fig.update_layout(barmode="group")

    fig.update_yaxes(range=[0, 100])

    save_figure(
        fig,
        "03_vehicle_capacity.html",
    )


# ============================================================
# 04 - MOVE CONSTRAINTS
# ============================================================

def move_constraints_chart(df):

    subset = df.loc[
        df["experiment"].eq("move_constraints")
    ]

    fig = go.Figure()

    for strategy in STRATEGIES:

        data = subset.loc[
            subset["strategy"].eq(strategy)
        ].sort_values("max_moves")

        fig.add_trace(
            go.Scatter(
                x=data["max_moves"],
                y=data["potential_coverage_pct"],
                name=NAMES[strategy],
                mode="lines+markers",
                line=dict(
                    color=COLORS[strategy],
                    width=3,
                ),
            )
        )

    style_figure(
        fig,
        "Rebalancing Move Constraints",
        "Maximum constrained virtual moves per hour",
        "Potential coverage (%)",
    )

    save_figure(
        fig,
        "04_move_constraints.html",
    )


# ============================================================
# 05 - FORECAST ROBUSTNESS
# ============================================================

def forecast_robustness_chart(df):

    subset = df.loc[
        df["experiment"].eq("forecast_robustness")
    ]

    stats = (
        subset.groupby(
            ["forecast_noise", "strategy"]
        )["potential_coverage_pct"]
        .agg(
            ["count", "mean", "std", "min", "max"]
        )
        .reset_index()
    )

    stats.to_csv(
        OUT / "forecast_robustness_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fig = go.Figure()

    for strategy in STRATEGIES:

        data = stats.loc[
            stats["strategy"].eq(strategy)
        ].sort_values("forecast_noise")

        fig.add_trace(
            go.Scatter(
                x=data["forecast_noise"] * 100,
                y=data["mean"],
                name=NAMES[strategy],
                mode="lines+markers",
                line=dict(
                    color=COLORS[strategy],
                    width=3,
                ),
                error_y=dict(
                    type="data",
                    array=data["std"].fillna(0),
                    visible=True,
                ),
                customdata=data[
                    ["count", "min", "max"]
                ].to_numpy(),
                hovertemplate=(
                    "Noise: %{x:.0f}%"
                    "<br>Mean: %{y:.4f}%"
                    "<br>Repetitions: %{customdata[0]}"
                    "<br>Min: %{customdata[1]:.4f}%"
                    "<br>Max: %{customdata[2]:.4f}%"
                    "<extra></extra>"
                ),
            )
        )

    style_figure(
        fig,
        "Forecast Robustness — Mean ± SD",
        "Multiplicative noise standard deviation (%)",
        "Mean potential coverage (%)",
    )

    fig.add_annotation(
        text=(
            "Zero noise: one run, SD undefined. "
            "Other levels: ten runs."
        ),
        xref="paper",
        yref="paper",
        x=0,
        y=1.06,
        showarrow=False,
        xanchor="left",
        font=dict(size=10),
    )

    save_figure(
        fig,
        "05_forecast_robustness.html",
    )


# ============================================================
# 06 - FLEET × DEMAND INTERACTION
# ============================================================

def interaction_heatmaps(df):

    subset = df.loc[
        df["experiment"].eq("interaction")
    ]

    for strategy in STRATEGIES:

        data = subset.loc[
            subset["strategy"].eq(strategy)
        ]

        matrix = data.pivot(
            index="fleet_size",
            columns="demand_multiplier",
            values="potential_coverage_pct",
        ).sort_index().sort_index(axis=1)

        require(
            matrix.shape == (
                len(c.INTERACTION_FLEET_SIZES),
                len(c.INTERACTION_DEMAND_MULTIPLIERS),
            ),
            "Incomplete interaction matrix",
        )

        require(
            np.isfinite(matrix.to_numpy()).all(),
            "Invalid interaction matrix",
        )

        fig = px.imshow(
            matrix.to_numpy(),
            x=[f"{v:.1f}x" for v in matrix.columns],
            y=[str(v) for v in matrix.index],
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="Viridis",
            zmin=0,
            zmax=100,
            labels=dict(
                x="Demand multiplier",
                y="Eligible fleet size",
                color="Coverage (%)",
            ),
        )

        style_figure(
            fig,
            f"Fleet × Demand — {NAMES[strategy]}",
            "Synthetic demand multiplier",
            "Hypothetical eligible vehicles",
        )

        fig.update_layout(hovermode="closest")

        fig.update_xaxes(type="category")
        fig.update_yaxes(
        type="category",
        autorange="reversed",
        )

        save_figure(
            fig,
            f"06_interaction_{strategy}.html",
        )

        matrix.to_csv(
            OUT / f"interaction_{strategy}.csv",
            encoding="utf-8-sig",
        )


# ============================================================
# 07 - COVERAGE GAIN HEATMAP
# ============================================================

def coverage_gain_heatmap(df):

    subset = df.loc[
        df["experiment"].eq("interaction")
    ]

    comparison = subset.pivot(
        index=["fleet_size", "demand_multiplier"],
        columns="strategy",
        values="potential_coverage_pct",
    )

    comparison["gain_pp"] = (
        comparison["constrained_predictive"]
        - comparison["static"]
    )

    matrix = (
        comparison["gain_pp"]
        .unstack("demand_multiplier")
        .sort_index()
        .sort_index(axis=1)
    )

    require(
        np.isfinite(matrix.to_numpy()).all(),
        "Invalid coverage gain matrix",
    )

    limit = max(
        float(np.abs(matrix.to_numpy()).max()),
        0.01,
    )

    fig = px.imshow(
        matrix.to_numpy(),
        x=[f"{v:.1f}x" for v in matrix.columns],
        y=[str(v) for v in matrix.index],
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-limit,
        zmax=limit,
        color_continuous_midpoint=0,
        labels=dict(
            x="Demand multiplier",
            y="Eligible fleet size",
            color="Gain (pp)",
        ),
    )

    style_figure(
        fig,
        "Constrained Predictive vs Static — Coverage Gain",
        "Synthetic demand multiplier",
        "Hypothetical eligible vehicles",
    )

    fig.update_layout(hovermode="closest")

    fig.update_xaxes(type="category")
    fig.update_yaxes(
    type="category",
    autorange="reversed",
    )

    save_figure(
        fig,
        "07_interaction_coverage_gain.html",
    )

    matrix.to_csv(
        OUT / "interaction_coverage_gain.csv",
        encoding="utf-8-sig",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_results()

    print("\n===== SENSITIVITY VISUALIZATION =====\n")

    print("Validated rows:", len(df))

    fleet_size_chart(df)
    demand_pressure_chart(df)
    vehicle_capacity_chart(df)
    move_constraints_chart(df)
    forecast_robustness_chart(df)
    interaction_heatmaps(df)
    coverage_gain_heatmap(df)

    print("\nOutput:", OUT)

    print("\nSENSITIVITY VISUALIZATION: SUCCESS")


if __name__ == "__main__":
    main()