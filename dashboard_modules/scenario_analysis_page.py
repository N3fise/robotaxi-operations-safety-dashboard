
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from .research_data import (
    require,
    load_sensitivity_report,
    load_sensitivity_results,
)

from .research_theme import (
    STRATEGY_COLORS,
    STRATEGY_ORDER,
    strategy_label,
    page_intro,
    research_notice,
    section_intro,
    metric_row,
    style_research_chart,
    render_chart,
    initialize_chart_theme,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

SECTIONS = [
    "Fleet Size & Demand Analysis",
    "Forecast Robustness",
    "Decision Support",
]

FLEET_SIZES = [6, 9, 12, 15, 18, 24]

DEMAND_MULTIPLIERS = [
    0.8, 1.0, 1.2, 1.5, 2.0
]


# ============================================================
# DATA HELPERS
# ============================================================

def select_scenario(results, fleet_size, demand_multiplier):

    selected = results.loc[
        results["experiment"].eq("interaction")
        & results["fleet_size"].eq(fleet_size)
        & np.isclose(
            results["demand_multiplier"],
            demand_multiplier
        )
    ].copy()

    require(
        len(selected) == 4,
        "Expected four strategy evaluations"
    )

    require(
        selected["scenario_id"].nunique() == 1,
        "Ambiguous scenario selection"
    )

    require(
        set(selected["strategy"]) == set(STRATEGY_ORDER),
        "Incomplete scenario strategies"
    )

    return (
        selected
        .set_index("strategy")
        .loc[STRATEGY_ORDER]
        .reset_index()
    )


def build_robustness_summary(results):

    subset = results.loc[
        results["experiment"].eq(
            "forecast_robustness"
        )
    ]

    summary = (
        subset.groupby(
            ["forecast_noise", "strategy"],
            as_index=False
        )
        .agg(
            mean_coverage=(
                "potential_coverage_pct", "mean"
            ),
            std_coverage=(
                "potential_coverage_pct", "std"
            ),
            repetitions=(
                "scenario_id", "nunique"
            ),
        )
    )

    summary["std_coverage"] = (
        summary["std_coverage"].fillna(0)
    )

    return summary


# ============================================================
# SECTION 1: FLEET SIZE & DEMAND
# ============================================================

def build_fleet_size_chart(results):

    subset = results.loc[
        results["experiment"].eq("fleet_size")
    ]

    fig = go.Figure()

    for strategy in STRATEGY_ORDER:

        rows = subset.loc[
            subset["strategy"].eq(strategy)
        ].sort_values("fleet_size")

        fig.add_trace(
            go.Scatter(
                x=rows["fleet_size"],
                y=rows["potential_coverage_pct"],
                name=strategy_label(strategy),
                mode="lines+markers",
                line=dict(
                    color=STRATEGY_COLORS[strategy],
                    width=3,
                    dash=(
                        "dash"
                        if strategy == "predictive"
                        else "solid"
                    )
                ),
                marker=dict(size=8),
                hovertemplate=(
                    "Eligible vehicles: %{x}<br>"
                    "Potential coverage: %{y:.2f}%"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    fig = style_research_chart(
        fig,
        title="Fleet Size and Potential Demand Coverage",
        x_title="Eligible Vehicles",
        y_title="Potential Coverage (%)",
        height=440,
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=FLEET_SIZES,
        automargin=True,
    )

    fig.update_yaxes(
        range=[0, 100],
        ticksuffix="%",
        automargin=True,
    )

    return fig


def build_interaction_heatmap(results, strategy):

    subset = results.loc[
        results["experiment"].eq("interaction")
        & results["strategy"].eq(strategy)
    ]

    matrix = subset.pivot(
        index="demand_multiplier",
        columns="fleet_size",
        values="potential_coverage_pct",
    ).reindex(
        index=DEMAND_MULTIPLIERS,
        columns=FLEET_SIZES,
    )

    require(
        matrix.shape == (5, 6)
        and not matrix.isna().any().any(),
        "Incomplete interaction heatmap"
    )

    fig = go.Figure(
        go.Heatmap(
            x=[str(v) for v in FLEET_SIZES],
            y=[
                f"{v:.1f}x"
                for v in DEMAND_MULTIPLIERS
            ],
            z=matrix.to_numpy(),
            texttemplate="%{z:.1f}%",
            colorscale=[
                [0.0, "#F1F5F9"],
                [0.5, "#5EEAD4"],
                [1.0, "#0F766E"],
            ],
            zmin=0,
            zmax=100,
            colorbar=dict(
                title="Coverage",
                ticksuffix="%",
            ),
            hovertemplate=(
                "Eligible vehicles: %{x}<br>"
                "Demand multiplier: %{y}<br>"
                "Potential coverage: %{z:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig = style_research_chart(
        fig,
        title=(
            "Fleet-Demand Interaction | "
            + strategy_label(strategy)
        ),
        x_title="Eligible Vehicles",
        y_title="Demand Multiplier",
        height=450,
        show_legend=False,
    )

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=[
            str(v) for v in FLEET_SIZES
        ],
        automargin=True,
    )

    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=[
            f"{v:.1f}x"
            for v in DEMAND_MULTIPLIERS
        ],
        automargin=True,
    )

    return fig


def render_fleet_demand(results):

    section_intro(
        "Fleet Size & Demand Analysis",
        "Explore the relationship between eligible "
        "fleet size and synthetic demand pressure."
    )

    fleet = results.loc[
        results["experiment"].eq("fleet_size")
        & results["strategy"].eq(
            "constrained_predictive"
        )
    ].set_index("fleet_size")

    metric_row([
        {
            "label": "12 Eligible Vehicles",
            "value": (
                f"{fleet.loc[12, 'potential_coverage_pct']:.2f}%"
            ),
        },
        {
            "label": "18 Eligible Vehicles",
            "value": (
                f"{fleet.loc[18, 'potential_coverage_pct']:.2f}%"
            ),
        },
        {
            "label": "24 Eligible Vehicles",
            "value": (
                f"{fleet.loc[24, 'potential_coverage_pct']:.2f}%"
            ),
        },
    ])

    render_chart(
        build_fleet_size_chart(results),
        key="scenario_fleet_size_chart",
        caption=(
            "Baseline demand multiplier: 1.0x. "
            "Capacity: 2 requests per vehicle-hour. "
            "Constrained movement limit: 2 per hour. "
            "Overlapping strategy lines may be visible."
        ),
    )

    st.divider()

    strategy = st.selectbox(
        "Heatmap Strategy",
        options=STRATEGY_ORDER,
        index=3,
        format_func=strategy_label,
        key="scenario_heatmap_strategy",
    )

    render_chart(
        build_interaction_heatmap(
            results, strategy
        ),
        key="scenario_interaction_heatmap",
        caption=(
            "30 precomputed fleet-demand combinations. "
            "Capacity and movement assumptions are fixed. "
            "No forecast noise is added."
        ),
    )

    st.info(
        "Larger hypothetical eligible fleets improve "
        "potential coverage under the tested baseline "
        "demand conditions. These results do not establish "
        "an operationally optimal fleet size."
    )


# ============================================================
# SECTION 2: FORECAST ROBUSTNESS
# ============================================================

def build_robustness_chart(results):

    summary = build_robustness_summary(results)

    fig = go.Figure()

    for strategy in STRATEGY_ORDER:

        rows = summary.loc[
            summary["strategy"].eq(strategy)
        ].sort_values("forecast_noise")

        fig.add_trace(
            go.Scatter(
                x=rows["forecast_noise"] * 100,
                y=rows["mean_coverage"],
                name=strategy_label(strategy),
                mode="lines+markers",
                line=dict(
                    color=STRATEGY_COLORS[strategy],
                    width=3,
                ),
                marker=dict(size=8),
                customdata=rows[
                    ["repetitions", "std_coverage"]
                ].to_numpy(),
                hovertemplate=(
                    "Noise level: %{x:.0f}%<br>"
                    "Mean coverage: %{y:.4f}%<br>"
                    "Repetitions: %{customdata[0]:.0f}<br>"
                    "Std. deviation: %{customdata[1]:.4f} pp"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    fig = style_research_chart(
        fig,
        title="Coverage Under Simulated Forecast Noise",
        x_title="Simulated Forecast Noise Level (%)",
        y_title="Mean Potential Coverage (%)",
        height=460,
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=[0, 5, 10, 20, 30],
        ticksuffix="%",
        automargin=True,
    )

    fig.update_yaxes(
        ticksuffix="%",
        automargin=True,
    )

    return fig


def render_forecast_robustness(results):

    section_intro(
        "Forecast Robustness",
        "Evaluate how simulated forecast uncertainty "
        "affects allocation performance."
    )

    summary = build_robustness_summary(results)

    constrained = summary.loc[
        summary["strategy"].eq(
            "constrained_predictive"
        )
    ].set_index("forecast_noise")

    baseline = constrained.loc[
        0.0, "mean_coverage"
    ]

    noisy = constrained.loc[
        0.30, "mean_coverage"
    ]

    metric_row([
        {
            "label": "No Added Noise",
            "value": f"{baseline:.2f}%",
        },
        {
            "label": "30% Noise Level",
            "value": f"{noisy:.2f}%",
        },
        {
            "label": "Coverage Change",
            "value": f"{noisy - baseline:+.2f} pp",
        },
    ])

    render_chart(
        build_robustness_chart(results),
        key="scenario_robustness_chart",
        caption=(
            "Positive noise levels are averaged across "
            "10 repetitions. Zero noise uses one run. "
            "The vertical axis is zoomed to show small "
            "coverage differences."
        ),
    )

    comparison = summary.pivot(
        index="forecast_noise",
        columns="strategy",
        values="mean_coverage",
    )

    comparison = comparison[STRATEGY_ORDER]

    comparison.columns = [
        strategy_label(s)
        for s in comparison.columns
    ]

    comparison.index = [
        f"{v * 100:.0f}%"
        for v in comparison.index
    ]

    comparison.index.name = "Forecast Noise"

    st.dataframe(
        comparison.style.format("{:.4f}%"),
        width="stretch",
    )

    st.info(
        "At the tested 10% noise level, Historical "
        "outperforms both forecast-based strategies "
        "on mean potential coverage. This is an observed "
        "research result, not a validated operational "
        "forecast-error threshold."
    )

    st.caption(
        "Noise levels describe injected multiplicative "
        "forecast perturbations, not measured MAE, "
        "MAPE or real-world forecast error rates."
    )


# ============================================================
# SECTION 3: DECISION SUPPORT
# ============================================================

def build_decision_chart(selected):

    fig = go.Figure()

    for _, row in selected.iterrows():

        strategy = row["strategy"]
        coverage = row["potential_coverage_pct"]

        fig.add_trace(
            go.Bar(
                x=[strategy_label(strategy)],
                y=[coverage],
                name=strategy_label(strategy),
                marker_color=STRATEGY_COLORS[strategy],
                text=[f"{coverage:.2f}%"],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "%{x}<br>"
                    "Potential coverage: %{y:.2f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig = style_research_chart(
        fig,
        title="Selected Scenario: Strategy Comparison",
        x_title="Allocation Strategy",
        y_title="Potential Coverage (%)",
        height=420,
        show_legend=False,
    )

    fig.update_yaxes(
        range=[0, 110],
        tickvals=[0, 20, 40, 60, 80, 100],
        ticksuffix="%",
        automargin=True,
    )

    fig.update_xaxes(automargin=True)

    return fig


def render_decision_support(results):

    section_intro(
        "Decision Support",
        "Compare precomputed scenarios without "
        "running a new simulation."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        fleet_size = st.selectbox(
            "Eligible Fleet Size",
            options=FLEET_SIZES,
            index=2,
            key="decision_fleet_size",
        )

    with col2:
        demand_multiplier = st.selectbox(
            "Demand Multiplier",
            options=DEMAND_MULTIPLIERS,
            index=1,
            format_func=lambda v: f"{v:.1f}x",
            key="decision_demand_multiplier",
        )

    with col3:
        strategy = st.selectbox(
            "Allocation Strategy",
            options=STRATEGY_ORDER,
            index=3,
            format_func=strategy_label,
            key="decision_strategy",
        )

    selected = select_scenario(
        results,
        fleet_size,
        demand_multiplier,
    )

    indexed = selected.set_index("strategy")

    row = indexed.loc[strategy]

    static = indexed.loc["static"]

    gain = (
        row["potential_coverage_pct"]
        - static["potential_coverage_pct"]
    )

    metric_row([
        {
            "label": "Potential Coverage",
            "value": (
                f"{row['potential_coverage_pct']:.2f}%"
            ),
        },
        {
            "label": "Uncovered Requests",
            "value": (
                f"{row['total_uncovered_requests']:,.0f}"
            ),
        },
        {
            "label": "Virtual Reassignments",
            "value": (
                f"{row['total_virtual_reassignments']:,.0f}"
            ),
        },
        {
            "label": "Coverage Gain vs Static",
            "value": f"{gain:+.2f} pp",
        },
    ])

    st.caption(
        f"Scenario: {row['scenario_id']} | "
        f"Replay: {row['hours']:,} hours | "
        f"Synthetic demand: "
        f"{row['total_synthetic_demand']:,} requests"
    )

    render_chart(
        build_decision_chart(selected),
        key="scenario_decision_chart",
    )

    table = selected[[
        "strategy",
        "potential_coverage_pct",
        "total_uncovered_requests",
        "capacity_utilization_proxy_pct",
        "total_virtual_reassignments",
    ]].copy()

    table["strategy"] = (
        table["strategy"].map(strategy_label)
    )

    table = table.rename(columns={
        "strategy": "Strategy",
        "potential_coverage_pct": "Coverage (%)",
        "total_uncovered_requests": "Uncovered",
        "capacity_utilization_proxy_pct":
            "Capacity Utilization Proxy (%)",
        "total_virtual_reassignments": "Virtual Moves",
    })

    st.dataframe(
        table.style.format({
            "Coverage (%)": "{:.2f}%",
            "Uncovered": "{:,.0f}",
            "Capacity Utilization Proxy (%)": "{:.2f}%",
            "Virtual Moves": "{:,.0f}",
        }),
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download Scenario Comparison (CSV)",
        data=selected.to_csv(index=False),
        file_name=(
            f"scenario_fleet_{fleet_size}"
            f"_demand_{demand_multiplier:.1f}.csv"
        ),
        mime="text/csv",
        key="scenario_download",
    )

    st.caption(
        "The comparison includes all four strategies "
        "under identical scenario assumptions. "
        "The selected strategy controls the KPI cards."
    )


# ============================================================
# RESEARCH METHODOLOGY
# ============================================================

def render_methodology(report):

    with st.expander(
        "Research Methodology & Limitations"
    ):

        st.write({
            "Validation Status":
                report["validation_status"],
            "Source Audit Status":
                report.get("source_audit_status", "PENDING"),
            "Verified Artifacts":
                report["verified_artifact_count"],
            "Research Scenarios":
                report["scenario_count"],
            "Strategy Evaluations":
                report["strategy_evaluations"],
            "Synthetic Only": True,
            "Actual Dispatch Performed": False,
            "Operational Forecast Ready": False,
        })

        st.markdown("""
- All results are precomputed synthetic research outputs.
- Fleet sizes represent eligible planning vehicles,
  not total operational fleet size.
- Interaction scenarios use fixed capacity of two
  requests per vehicle-hour.
- The constrained strategy permits at most two
  virtual reassignments per hour.
- Forecast robustness uses simulated multiplicative
  noise, not observed operational forecast errors.
- Potential coverage is not completed passenger service.
- Transfers are virtual and instantaneous.
- Route feasibility, operating costs and real-world
  service quality are not validated.
- No models are retrained and no new simulation
  is executed on this page.
        """)


# ============================================================
# MAIN PAGE
# ============================================================

def render_scenario_analysis_page():

    page_intro(
        "Scenario Analysis & Decision Support",
        "Explore fleet sizing, demand pressure and "
        "forecast uncertainty using validated "
        "research scenarios."
    )

    try:

        report = load_sensitivity_report()
        results = load_sensitivity_results()

    except Exception as exc:

        st.error(
            "Scenario research data could not be loaded."
        )

        st.caption(str(exc))

        return

    research_notice(
        section="sensitivity",
        source_audit_status=report.get(
            "source_audit_status", "PENDING"
        ),
    )

    metric_row([
        {
            "label": "Research Scenarios",
            "value": str(report["scenario_count"]),
        },
        {
            "label": "Strategy Evaluations",
            "value": str(report["strategy_evaluations"]),
        },
        {
            "label": "Verified Artifacts",
            "value": (
                f"{report['verified_artifact_count']}/20"
            ),
        },
    ])

    st.divider()

    section = st.radio(
        "Scenario Analysis Section",
        options=SECTIONS,
        horizontal=True,
        label_visibility="collapsed",
        key="scenario_analysis_section",
    )

    if section == SECTIONS[0]:

        render_fleet_demand(results)

    elif section == SECTIONS[1]:

        render_forecast_robustness(results)

    elif section == SECTIONS[2]:

        render_decision_support(results)

    st.divider()

    render_methodology(report)


# ============================================================
# SMOKE TEST
# ============================================================

def smoke_test():

    initialize_chart_theme()

    report = load_sensitivity_report()
    results = load_sensitivity_results()

    tested = 0

    for fleet in FLEET_SIZES:

        for demand in DEMAND_MULTIPLIERS:

            selected = select_scenario(
                results,
                fleet,
                demand,
            )

            require(
                len(selected) == 4,
                "Invalid scenario selection"
            )

            tested += 1

    baseline = select_scenario(
        results, 12, 1.0
    ).set_index("strategy")

    require(
        np.isclose(
            baseline.loc[
                "constrained_predictive",
                "potential_coverage_pct"
            ],
            53.460171,
            rtol=0,
            atol=1e-6,
        ),
        "Baseline coverage mismatch"
    )

    require(
        baseline.loc[
            "constrained_predictive",
            "total_virtual_reassignments"
        ] == 14,
        "Baseline virtual move mismatch"
    )

    robustness = build_robustness_summary(results)

    require(
        len(robustness) == 20,
        "Invalid robustness summary"
    )

    require(
        robustness.loc[
            robustness["forecast_noise"].gt(0),
            "repetitions"
        ].eq(10).all(),
        "Invalid robustness repetitions"
    )

    require(
        robustness.loc[
            robustness["forecast_noise"].eq(0),
            "repetitions"
        ].eq(1).all(),
        "Invalid zero-noise repetition count"
    )

    charts = [
        build_fleet_size_chart(results),
        build_robustness_chart(results),
        build_decision_chart(
            select_scenario(results, 12, 1.0)
        ),
    ]

    for strategy in STRATEGY_ORDER:

        charts.append(
            build_interaction_heatmap(
                results, strategy
            )
        )

    for fig in charts:

        require(
            bool(fig.to_json()),
            "Chart serialization failed"
        )

    print("\nSCENARIO ANALYSIS PAGE")
    print("=" * 60)

    print(
        "Verified artifacts:",
        report["verified_artifact_count"]
    )

    print("Research scenarios:", report["scenario_count"])
    print("Strategy evaluations:", len(results))
    print("Interaction configurations:", tested)
    print("Robustness groups:", len(robustness))
    print("Chart configurations:", len(charts))
    print("Baseline consistency: PASS")
    print("Chart serialization: PASS")

    print("\nSCENARIO ANALYSIS PAGE: SUCCESS")


if __name__ == "__main__":
    smoke_test()
