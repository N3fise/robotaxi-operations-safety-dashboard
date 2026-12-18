import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from .research_data import (
    require,
    load_rebalancing_report,
    load_rebalancing_summary,
    load_rebalancing_hourly,
    load_rebalancing_zone_hour,
    load_rebalancing_zone_summary,
    load_fleet_zone_inventory,
    load_eligible_fleet_snapshot,
)

from .research_theme import (
    STRATEGY_COLORS,
    STRATEGY_ORDER,
    ZONE_COLORS,
    ZONE_ORDER,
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

STRATEGY_LABEL_ORDER = [
    strategy_label(s)
    for s in STRATEGY_ORDER
]

STRATEGY_LABEL_COLORS = {
    strategy_label(s): color
    for s, color in STRATEGY_COLORS.items()
}

COVERAGE_COLORS = {
    "Potentially Covered": "#0D9488",
    "Uncovered": "#CBD5E1",
}

PERFORMANCE_METRICS = {
    "potential_coverage_pct":
        "Potential Coverage (%)",

    "capacity_utilization_proxy_pct":
        "Capacity Utilization Proxy (%)",

    "total_potential_covered":
        "Potentially Covered Requests",

    "total_uncovered_requests":
        "Uncovered Requests",

    "total_unused_capacity":
        "Unused Potential Capacity",

    "total_virtual_reassignments":
        "Virtual Reassignments",
}

SECTIONS = [
    "Strategy Performance",
    "Fleet Allocation",
    "Demand Coverage",
    "Temporal Analysis",
    "Rebalancing Efficiency",
    "Methodology",
]


# ============================================================
# DATA HELPERS
# ============================================================

def format_number(value, decimals=0):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def safe_percentage(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator * 100


def add_strategy_labels(df):

    result = df.copy()

    result["Strategy"] = result[
        "strategy"
    ].map(strategy_label)

    return result


def strategy_record(summary, strategy):

    selected = summary.loc[
        summary["strategy"].eq(strategy)
    ]

    require(
        len(selected) == 1,
        f"Expected one record for {strategy}"
    )

    return selected.iloc[0]


def calculate_kpis(summary):

    static = strategy_record(
        summary,
        "static"
    )

    historical = strategy_record(
        summary,
        "historical"
    )

    constrained = strategy_record(
        summary,
        "constrained_predictive"
    )

    coverage_gain = (
        constrained["potential_coverage_pct"]
        - static["potential_coverage_pct"]
    )

    additional_coverage = (
        constrained["total_potential_covered"]
        - static["total_potential_covered"]
    )

    move_reduction = safe_percentage(
        historical["total_virtual_reassignments"]
        - constrained["total_virtual_reassignments"],
        historical["total_virtual_reassignments"]
    )

    return {
        "coverage":
            constrained["potential_coverage_pct"],

        "coverage_gain":
            coverage_gain,

        "additional_coverage":
            additional_coverage,

        "capacity_utilization":
            constrained["capacity_utilization_proxy_pct"],

        "virtual_moves":
            constrained["total_virtual_reassignments"],

        "move_reduction":
            move_reduction,
    }


def filter_period(df, start_date, end_date):

    start = pd.Timestamp(start_date)

    end = (
        pd.Timestamp(end_date)
        + pd.Timedelta(days=1)
    )

    return df.loc[
        df["target_timestamp"].ge(start)
        & df["target_timestamp"].lt(end)
    ].copy()


def prepare_temporal_series(
    zone_hour,
    strategy,
    zone,
    start_date,
    end_date,
):

    df = zone_hour.loc[
        zone_hour["strategy"].eq(strategy)
    ].copy()

    if zone != "All Zones":

        df = df.loc[
            df["zone_name"].eq(zone)
        ]

    df = filter_period(
        df,
        start_date,
        end_date
    )

    require(
        not df.empty,
        "No records in selected replay period"
    )

    result = (
        df.groupby(
            "target_timestamp",
            as_index=False
        )
        .agg(
            synthetic_demand=(
                "synthetic_demand", "sum"
            ),
            potential_capacity=(
                "potential_capacity", "sum"
            ),
            potential_covered=(
                "potential_covered", "sum"
            ),
            uncovered_requests=(
                "uncovered_requests", "sum"
            ),
            unused_capacity=(
                "unused_capacity", "sum"
            ),
            allocated_vehicles=(
                "allocated_vehicles", "sum"
            ),
            virtual_in=(
                "virtual_in", "sum"
            ),
            virtual_out=(
                "virtual_out", "sum"
            ),
        )
        .sort_values("target_timestamp")
        .reset_index(drop=True)
    )

    result["potential_coverage_pct"] = (
        result["potential_covered"]
        .div(
            result["synthetic_demand"]
            .replace(0, np.nan)
        )
        * 100
    )

    return result


def download_dataframe(df, filename, key):

    st.download_button(
        label="Download Data (CSV)",
        data=df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


# ============================================================
# CHART HELPERS
# ============================================================

def finish_chart(
    fig,
    key,
    title=None,
    x_title=None,
    y_title=None,
    height=440,
    show_legend=True,
    caption=None,
):

    fig = style_research_chart(
        fig,
        title=title,
        x_title=x_title,
        y_title=y_title,
        height=height,
        show_legend=show_legend,
    )

    fig.update_xaxes(
        automargin=True
    )

    fig.update_yaxes(
        automargin=True
    )

    fig.update_layout(
        margin=dict(
            l=60,
            r=30,
            t=90,
            b=85,
        )
    )

    render_chart(
        fig,
        key=key,
        caption=caption
    )


# ============================================================
# MAIN KPI CARDS
# ============================================================

def render_kpis(summary):

    kpis = calculate_kpis(summary)

    metric_row([
        {
            "label": "Potential Coverage",
            "value": (
                f"{kpis['coverage']:.2f}%"
            ),
            "delta": (
                f"{kpis['coverage_gain']:+.2f} pp"
            ),
            "caption": "Compared with Static",
        },
        {
            "label": "Additional Coverage",
            "value": format_number(
                kpis["additional_coverage"]
            ),
            "caption": (
                "Potential requests vs Static"
            ),
        },
        {
            "label": "Capacity Utilization",
            "value": (
                f"{kpis['capacity_utilization']:.2f}%"
            ),
            "caption": (
                "Capacity utilization proxy"
            ),
        },
        {
            "label": "Virtual Reassignments",
            "value": format_number(
                kpis["virtual_moves"]
            ),
            "caption": (
                f"{kpis['move_reduction']:.2f}% "
                "fewer vs Historical"
            ),
        },
    ])

    st.caption(
        "Headline KPIs describe the Constrained "
        "Predictive strategy over the complete "
        "held-out replay period."
    )


# ============================================================
# SECTION 1 — STRATEGY PERFORMANCE
# ============================================================

def render_strategy_performance(summary):

    section_intro(
        "Strategy Performance",
        "Compare the four allocation policies "
        "under identical synthetic demand and "
        "fleet capacity conditions."
    )

    metric = st.selectbox(
        "Performance Metric",
        options=list(
            PERFORMANCE_METRICS.keys()
        ),
        format_func=lambda x:
            PERFORMANCE_METRICS[x],
        key="fr_performance_metric",
    )

    df = add_strategy_labels(summary)

    is_percentage = metric.endswith("_pct")

    df["Display Value"] = df[metric].map(
        lambda x: (
            f"{x:.2f}%"
            if is_percentage
            else f"{x:,.0f}"
        )
    )

    fig = px.bar(
        df,
        x="Strategy",
        y=metric,
        color="Strategy",
        text="Display Value",
        color_discrete_map=(
            STRATEGY_LABEL_COLORS
        ),
        category_orders={
            "Strategy": STRATEGY_LABEL_ORDER
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    maximum = float(df[metric].max())

    fig.update_yaxes(
        range=[
            0,
            100 if is_percentage
            else max(maximum * 1.18, 1)
        ]
    )

    finish_chart(
        fig,
        key="fr_strategy_performance_chart",
        title=PERFORMANCE_METRICS[metric],
        x_title="Allocation Strategy",
        y_title=PERFORMANCE_METRICS[metric],
        show_legend=False,
    )

    section_intro(
        "Strategy Definitions"
    )

    definitions = pd.DataFrame([
        {
            "Strategy": "Static",
            "Allocation Basis":
                "Initial eligible fleet distribution",
            "Hourly Move Limit": "No moves",
        },
        {
            "Strategy": "Historical",
            "Allocation Basis":
                "Historical mean demand forecast",
            "Hourly Move Limit": "Not imposed",
        },
        {
            "Strategy": "Predictive",
            "Allocation Basis":
                "Frozen CatBoost demand forecast",
            "Hourly Move Limit": "Not imposed",
        },
        {
            "Strategy": "Constrained Predictive",
            "Allocation Basis":
                "Frozen CatBoost demand forecast",
            "Hourly Move Limit": "2 virtual transfers",
        },
    ])

    st.dataframe(
        definitions,
        hide_index=True,
        width="stretch"
    )

    predictive = strategy_record(
        summary,
        "predictive"
    )

    constrained = strategy_record(
        summary,
        "constrained_predictive"
    )

    if (
        np.isclose(
            predictive["potential_coverage_pct"],
            constrained["potential_coverage_pct"]
        )
        and predictive["total_virtual_reassignments"]
        == constrained["total_virtual_reassignments"]
    ):

        st.info(
            "Predictive and Constrained Predictive "
            "achieve the same aggregate coverage "
            "and virtual reassignment count in "
            "this baseline experiment. This does "
            "not establish general equivalence "
            "under other operating conditions."
        )

    section_intro(
        "Detailed Performance Results"
    )

    table = df[
        [
            "Strategy",
            "potential_coverage_pct",
            "total_potential_covered",
            "total_uncovered_requests",
            "capacity_utilization_proxy_pct",
            "total_virtual_reassignments",
            "additional_potential_covered_vs_static",
        ]
    ].rename(columns={
        "potential_coverage_pct":
            "Coverage (%)",

        "total_potential_covered":
            "Potentially Covered",

        "total_uncovered_requests":
            "Uncovered",

        "capacity_utilization_proxy_pct":
            "Capacity Utilization (%)",

        "total_virtual_reassignments":
            "Virtual Moves",

        "additional_potential_covered_vs_static":
            "Additional Coverage vs Static",
    })

    st.dataframe(
        table.round(3),
        hide_index=True,
        width="stretch"
    )

    download_dataframe(
        summary,
        "rebalancing_strategy_summary.csv",
        "fr_download_summary"
    )


# ============================================================
# SECTION 2 — FLEET ALLOCATION
# ============================================================

def render_fleet_allocation(
    inventory,
    zone_summary,
    zone_hour,
):

    section_intro(
        "Fleet Allocation",
        "Examine the initial eligible fleet "
        "and its virtual distribution across "
        "the five operating zones."
    )

    total = inventory[
        "total_vehicles"
    ].sum()

    available = inventory[
        "available_vehicles"
    ].sum()

    eligible = inventory[
        "eligible_vehicles"
    ].sum()

    metric_row([
        {
            "label": "Total Synthetic Fleet",
            "value": format_number(total),
        },
        {
            "label": "Available Vehicles",
            "value": format_number(available),
        },
        {
            "label": "Eligible for Planning",
            "value": format_number(eligible),
        },
        {
            "label": "Excluded Vehicles",
            "value": format_number(
                total - eligible
            ),
        },
    ])

    inventory_long = inventory.melt(
        id_vars="zone_name",
        value_vars=[
            "total_vehicles",
            "available_vehicles",
            "eligible_vehicles",
        ],
        var_name="Inventory Type",
        value_name="Vehicles"
    )

    inventory_long["Inventory Type"] = (
        inventory_long["Inventory Type"]
        .map({
            "total_vehicles": "Total Fleet",
            "available_vehicles": "Available",
            "eligible_vehicles": "Eligible",
        })
    )

    fig = px.bar(
        inventory_long,
        x="zone_name",
        y="Vehicles",
        color="Inventory Type",
        barmode="group",
        color_discrete_map={
            "Total Fleet": "#94A3B8",
            "Available": "#60A5FA",
            "Eligible": "#0D9488",
        },
        category_orders={
            "zone_name": ZONE_ORDER
        },
    )

    finish_chart(
        fig,
        key="fr_initial_inventory_chart",
        title="Initial Fleet Inventory by Zone",
        x_title="Operating Zone",
        y_title="Vehicles",
        caption=(
            "Inventory categories overlap and "
            "must not be added together."
        ),
    )

    st.caption(
        "Planning eligibility requires Available "
        "status, Low risk and Compliant ODD status."
    )

    df = add_strategy_labels(zone_summary)

    fig = px.bar(
        df,
        x="zone_name",
        y="mean_allocated_vehicles",
        color="Strategy",
        barmode="group",
        color_discrete_map=(
            STRATEGY_LABEL_COLORS
        ),
        category_orders={
            "zone_name": ZONE_ORDER,
            "Strategy": STRATEGY_LABEL_ORDER,
        },
    )

    finish_chart(
        fig,
        key="fr_mean_allocation_chart",
        title="Mean Allocated Vehicles by Zone",
        x_title="Operating Zone",
        y_title="Mean Vehicles",
        caption=(
            "Fractional values are time averages, "
            "not fractional vehicle assignments."
        ),
    )

    section_intro(
        "Hourly Allocation Profile"
    )

    strategy = st.selectbox(
        "Allocation Strategy",
        options=STRATEGY_ORDER,
        index=3,
        format_func=strategy_label,
        key="fr_allocation_strategy",
    )

    minimum = zone_hour[
        "target_timestamp"
    ].min().date()

    maximum = zone_hour[
        "target_timestamp"
    ].max().date()

    selected_date = st.date_input(
        "Replay Date",
        value=minimum,
        min_value=minimum,
        max_value=maximum,
        key="fr_allocation_date",
    )

    selected = zone_hour.loc[
        zone_hour["strategy"].eq(strategy)
    ]

    selected = filter_period(
        selected,
        selected_date,
        selected_date
    )

    fig = px.area(
        selected,
        x="target_timestamp",
        y="allocated_vehicles",
        color="zone_name",
        color_discrete_map=ZONE_COLORS,
        category_orders={
            "zone_name": ZONE_ORDER
        },
    )

    fig.update_traces(
        line=dict(
            shape="hv",
            width=1
        )
    )

    fig.update_yaxes(
        range=[0, eligible * 1.15]
    )

    finish_chart(
        fig,
        key="fr_hourly_allocation_chart",
        title=(
            f"{strategy_label(strategy)} "
            "— Virtual Fleet Allocation"
        ),
        x_title="Replay Hour",
        y_title="Allocated Vehicles",
        caption=(
            "The same eligible fleet pool is "
            "preserved throughout the replay."
        ),
    )

    download_dataframe(
        selected,
        "filtered_fleet_allocation.csv",
        "fr_download_allocation"
    )


# ============================================================
# SECTION 3 — DEMAND COVERAGE
# ============================================================

def render_demand_coverage(
    summary,
    zone_summary,
):

    section_intro(
        "Demand Coverage",
        "Evaluate potentially covered and "
        "uncovered synthetic requests."
    )

    strategy = st.selectbox(
        "Coverage Strategy",
        options=STRATEGY_ORDER,
        index=3,
        format_func=strategy_label,
        key="fr_coverage_strategy",
    )

    record = strategy_record(
        summary,
        strategy
    )

    metric_row([
        {
            "label": "Synthetic Demand",
            "value": format_number(
                record["total_synthetic_demand"]
            ),
        },
        {
            "label": "Potentially Covered",
            "value": format_number(
                record["total_potential_covered"]
            ),
        },
        {
            "label": "Uncovered Requests",
            "value": format_number(
                record["total_uncovered_requests"]
            ),
        },
        {
            "label": "Potential Coverage",
            "value": (
                f"{record['potential_coverage_pct']:.2f}%"
            ),
        },
    ])

    col1, col2 = st.columns([1, 1.5])

    with col1:

        fig = go.Figure(
            go.Pie(
                labels=[
                    "Potentially Covered",
                    "Uncovered",
                ],
                values=[
                    record["total_potential_covered"],
                    record["total_uncovered_requests"],
                ],
                hole=0.68,
                sort=False,
                marker=dict(
                    colors=[
                        COVERAGE_COLORS[
                            "Potentially Covered"
                        ],
                        COVERAGE_COLORS[
                            "Uncovered"
                        ],
                    ]
                ),
                textinfo="percent",
            )
        )

        fig.add_annotation(
            text=(
                f"{record['potential_coverage_pct']:.2f}%"
            ),
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(
                size=24,
                color="#1E3A5F"
            )
        )

        finish_chart(
            fig,
            key="fr_coverage_donut",
            title="Network Demand Coverage",
            height=420,
        )

    selected = zone_summary.loc[
        zone_summary["strategy"].eq(strategy)
    ].copy()

    with col2:

        long = selected.melt(
            id_vars="zone_name",
            value_vars=[
                "total_potential_covered",
                "total_uncovered_requests",
            ],
            var_name="Coverage Type",
            value_name="Requests"
        )

        long["Coverage Type"] = (
            long["Coverage Type"].map({
                "total_potential_covered":
                    "Potentially Covered",

                "total_uncovered_requests":
                    "Uncovered",
            })
        )

        fig = px.bar(
            long,
            x="zone_name",
            y="Requests",
            color="Coverage Type",
            barmode="stack",
            color_discrete_map=COVERAGE_COLORS,
            category_orders={
                "zone_name": ZONE_ORDER
            },
        )

        finish_chart(
            fig,
            key="fr_zone_demand_coverage",
            title="Demand Coverage by Zone",
            x_title="Operating Zone",
            y_title="Synthetic Requests",
            height=420,
        )

    section_intro(
        "Spatial Coverage Comparison"
    )

    df = add_strategy_labels(zone_summary)

    matrix = (
        df.pivot(
            index="Strategy",
            columns="zone_name",
            values="potential_coverage_pct"
        )
        .reindex(
            index=STRATEGY_LABEL_ORDER,
            columns=ZONE_ORDER
        )
    )

    fig = go.Figure(
        go.Heatmap(
            z=matrix.to_numpy(),
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            colorscale=[
                [0, "#F1F5F9"],
                [1, "#0D9488"],
            ],
            zmin=0,
            zmax=100,
            texttemplate="%{z:.2f}%",
            colorbar=dict(
                title="Coverage %"
            ),
            hovertemplate=(
                "%{y}<br>"
                "%{x}<br>"
                "Coverage: %{z:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    finish_chart(
        fig,
        key="fr_spatial_coverage_heatmap",
        title="Potential Coverage by Strategy and Zone",
        height=430,
        show_legend=False,
    )

    st.dataframe(
        selected.round(3),
        hide_index=True,
        width="stretch"
    )

    download_dataframe(
        selected,
        "filtered_zone_coverage.csv",
        "fr_download_coverage"
    )


# ============================================================
# SECTION 4 — TEMPORAL ANALYSIS
# ============================================================

def render_temporal_analysis(zone_hour):

    section_intro(
        "Temporal Analysis",
        "Explore the held-out replay using "
        "strategy, operating zone and date filters."
    )

    minimum = zone_hour[
        "target_timestamp"
    ].min().date()

    maximum = zone_hour[
        "target_timestamp"
    ].max().date()

    default_end = min(
        minimum + pd.Timedelta(days=6),
        maximum
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        strategy = st.selectbox(
            "Strategy",
            options=STRATEGY_ORDER,
            index=3,
            format_func=strategy_label,
            key="fr_temporal_strategy",
        )

    with col2:

        zone = st.selectbox(
            "Operating Zone",
            options=[
                "All Zones",
                *ZONE_ORDER
            ],
            key="fr_temporal_zone",
        )

    with col3:

        dates = st.date_input(
            "Replay Period",
            value=(
                minimum,
                default_end
            ),
            min_value=minimum,
            max_value=maximum,
            key="fr_temporal_dates",
        )

    if (
        not isinstance(dates, (tuple, list))
        or len(dates) != 2
    ):

        st.info(
            "Select a start and end date."
        )

        return

    start_date, end_date = dates

    series = prepare_temporal_series(
        zone_hour,
        strategy,
        zone,
        start_date,
        end_date,
    )

    demand = series[
        "synthetic_demand"
    ].sum()

    covered = series[
        "potential_covered"
    ].sum()

    coverage = safe_percentage(
        covered,
        demand
    )

    metric_row([
        {
            "label": "Replay Hours",
            "value": format_number(
                len(series)
            ),
        },
        {
            "label": "Synthetic Demand",
            "value": format_number(demand),
        },
        {
            "label": "Potentially Covered",
            "value": format_number(covered),
        },
        {
            "label": "Potential Coverage",
            "value": (
                "N/A"
                if pd.isna(coverage)
                else f"{coverage:.2f}%"
            ),
        },
    ])

    fig = go.Figure()

    for column, name, color in [
        (
            "synthetic_demand",
            "Synthetic Demand",
            "#1E3A5F",
        ),
        (
            "potential_capacity",
            "Potential Capacity",
            "#60A5FA",
        ),
        (
            "potential_covered",
            "Potentially Covered",
            "#0D9488",
        ),
    ]:

        fig.add_trace(
            go.Scatter(
                x=series["target_timestamp"],
                y=series[column],
                name=name,
                mode="lines",
                line=dict(
                    color=color,
                    width=2
                )
            )
        )

    finish_chart(
        fig,
        key="fr_temporal_demand_chart",
        title="Hourly Demand and Potential Capacity",
        x_title="Replay Time",
        y_title="Requests",
    )

    fig = go.Figure(
        go.Scatter(
            x=series["target_timestamp"],
            y=series["allocated_vehicles"],
            mode="lines",
            line=dict(
                color=STRATEGY_COLORS[strategy],
                shape="hv",
                width=2
            ),
            name="Allocated Vehicles",
        )
    )

    finish_chart(
        fig,
        key="fr_temporal_vehicle_chart",
        title="Hourly Allocated Vehicles",
        x_title="Replay Time",
        y_title="Vehicles",
        show_legend=False,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=series["target_timestamp"],
            y=series["uncovered_requests"],
            name="Uncovered Requests",
            marker_color="#F59E0B",
        )
    )

    finish_chart(
        fig,
        key="fr_temporal_uncovered_chart",
        title="Hourly Uncovered Requests",
        x_title="Replay Time",
        y_title="Synthetic Requests",
        show_legend=False,
    )

    if zone == "All Zones":

        fig = go.Figure(
            go.Bar(
                x=series["target_timestamp"],
                y=series["virtual_in"],
                marker_color="#0D9488",
                name="Virtual Reassignments",
            )
        )

        transfer_title = (
            "Network Virtual Reassignments"
        )

    else:

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=series["target_timestamp"],
                y=series["virtual_in"],
                name="Virtual In",
                marker_color="#0D9488",
            )
        )

        fig.add_trace(
            go.Bar(
                x=series["target_timestamp"],
                y=series["virtual_out"],
                name="Virtual Out",
                marker_color="#F59E0B",
            )
        )

        fig.update_layout(
            barmode="group"
        )

        transfer_title = (
            f"{zone} — Virtual Transfers"
        )

    finish_chart(
        fig,
        key="fr_temporal_transfer_chart",
        title=transfer_title,
        x_title="Replay Time",
        y_title="Virtual Transfers",
        caption=(
            "Network transfers are counted once "
            "using incoming transfers. Incoming "
            "and outgoing transfers are not added."
        ),
    )

    download_dataframe(
        series,
        "filtered_rebalancing_timeseries.csv",
        "fr_download_temporal"
    )


# ============================================================
# SECTION 5 — REBALANCING EFFICIENCY
# ============================================================

def render_rebalancing_efficiency(
    summary,
    hourly,
    zone_summary,
):

    section_intro(
        "Rebalancing Efficiency",
        "Compare potential demand coverage "
        "against virtual fleet movement."
    )

    kpis = calculate_kpis(summary)

    metric_row([
        {
            "label": "Additional Coverage",
            "value": format_number(
                kpis["additional_coverage"]
            ),
            "caption": "Compared with Static",
        },
        {
            "label": "Virtual Moves",
            "value": format_number(
                kpis["virtual_moves"]
            ),
            "caption": "Constrained Predictive",
        },
        {
            "label": "Move Reduction",
            "value": (
                f"{kpis['move_reduction']:.2f}%"
            ),
            "caption": "Compared with Historical",
        },
    ])

    df = add_strategy_labels(summary)

    fig = px.bar(
        df,
        x="Strategy",
        y="total_virtual_reassignments",
        color="Strategy",
        text="total_virtual_reassignments",
        color_discrete_map=(
            STRATEGY_LABEL_COLORS
        ),
        category_orders={
            "Strategy": STRATEGY_LABEL_ORDER
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_yaxes(
        range=[
            0,
            max(
                df["total_virtual_reassignments"]
                .max() * 1.2,
                1
            )
        ]
    )

    finish_chart(
        fig,
        key="fr_efficiency_moves_chart",
        title="Total Virtual Reassignments",
        x_title="Allocation Strategy",
        y_title="Virtual Transfers",
        show_legend=False,
    )

    fig = go.Figure()

    grouped = df.groupby(
        [
            "total_virtual_reassignments",
            "potential_coverage_pct",
        ],
        sort=False
    )

    for (moves, coverage), group in grouped:

        names = " / ".join(
            group["Strategy"].tolist()
        )

        color = (
            "#0D9488"
            if len(group) > 1
            else STRATEGY_COLORS[
                group.iloc[0]["strategy"]
            ]
        )

        fig.add_trace(
            go.Scatter(
                x=[moves],
                y=[coverage],
                mode="markers+text",
                text=[names],
                textposition="top center",
                name=names,
                marker=dict(
                    size=15,
                    color=color,
                    line=dict(
                        width=1,
                        color="#FFFFFF"
                    )
                ),
                hovertemplate=(
                    "%{text}<br>"
                    "Virtual Moves: %{x}<br>"
                    "Coverage: %{y:.4f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(
        range=[
            -12,
            df["total_virtual_reassignments"]
            .max() + 18
        ]
    )

    fig.update_yaxes(
        range=[
            max(
                0,
                df["potential_coverage_pct"]
                .min() - 0.5
            ),
            min(
                100,
                df["potential_coverage_pct"]
                .max() + 0.7
            ),
        ]
    )

    finish_chart(
        fig,
        key="fr_efficiency_tradeoff_chart",
        title="Coverage–Reassignment Trade-off",
        x_title="Total Virtual Reassignments",
        y_title="Potential Coverage (%)",
        show_legend=False,
        caption=(
            "Identical aggregate outcomes share "
            "one marker. The vertical axis is "
            "zoomed to reveal small differences."
        ),
    )

    section_intro(
        "Movement Frequency"
    )

    movement = (
        hourly.assign(
            active_move_hour=(
                hourly["virtual_reassignments"] > 0
            )
        )
        .groupby(
            "strategy",
            as_index=False
        )
        .agg(
            replay_hours=(
                "target_timestamp", "size"
            ),
            hours_with_moves=(
                "active_move_hour", "sum"
            ),
            total_virtual_moves=(
                "virtual_reassignments", "sum"
            ),
            maximum_hourly_moves=(
                "virtual_reassignments", "max"
            ),
        )
    )

    movement["active_move_hours_pct"] = (
        movement["hours_with_moves"]
        / movement["replay_hours"]
        * 100
    )

    movement = (
        movement.set_index("strategy")
        .loc[STRATEGY_ORDER]
        .reset_index()
    )

    movement = add_strategy_labels(movement)

    st.dataframe(
        movement[
            [
                "Strategy",
                "replay_hours",
                "hours_with_moves",
                "total_virtual_moves",
                "maximum_hourly_moves",
                "active_move_hours_pct",
            ]
        ].round(3),
        hide_index=True,
        width="stretch"
    )

    section_intro(
        "Zone Transfer Profile"
    )

    strategy = st.selectbox(
        "Transfer Strategy",
        options=STRATEGY_ORDER,
        index=3,
        format_func=strategy_label,
        key="fr_efficiency_strategy",
    )

    selected = zone_summary.loc[
        zone_summary["strategy"].eq(strategy)
    ].copy()

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=selected["zone_name"],
            y=selected["total_virtual_in"],
            name="Virtual In",
            marker_color="#0D9488",
        )
    )

    fig.add_trace(
        go.Bar(
            x=selected["zone_name"],
            y=-selected["total_virtual_out"],
            name="Virtual Out",
            marker_color="#F59E0B",
            customdata=selected[
                "total_virtual_out"
            ],
            hovertemplate=(
                "%{x}<br>"
                "Virtual Out: %{customdata}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        barmode="relative"
    )

    fig.update_xaxes(
        categoryorder="array",
        categoryarray=ZONE_ORDER
    )

    finish_chart(
        fig,
        key="fr_zone_transfer_chart",
        title="Virtual Transfers by Zone",
        x_title="Operating Zone",
        y_title="Incoming (+) / Outgoing (-)",
        caption=(
            "Outgoing transfers are displayed "
            "as negative values for direction "
            "only. No physical route is implied."
        ),
    )

    st.info(
        "Virtual movement is a planning proxy, "
        "not a measure of travel distance, "
        "repositioning cost or empty kilometers."
    )


# ============================================================
# SECTION 6 — METHODOLOGY
# ============================================================

def render_methodology(report):

    section_intro(
        "Research Methodology",
        "Experiment configuration, validation "
        "status and interpretation boundaries."
    )

    metric_row([
        {
            "label": "Validation Status",
            "value": report[
                "validation_status"
            ],
        },
        {
            "label": "Source Audit",
            "value": report[
                "source_audit_status"
            ],
        },
        {
            "label": "Verified Artifacts",
            "value": (
                f"{report['verified_artifact_count']}"
                f"/{len(report['artifacts'])}"
            ),
        },
    ])

    section_intro(
        "Experiment Configuration"
    )

    assumptions = report["assumptions"]

    configuration = pd.DataFrame([
        {
            "Parameter": "Forecast Mode",
            "Value": "Calendar Static",
        },
        {
            "Parameter": "Forecast Horizon",
            "Value": f"{report['horizon']} hour",
        },
        {
            "Parameter": "Replay Start",
            "Value": report["start_target_hour"],
        },
        {
            "Parameter": "Replay End",
            "Value": report["end_target_hour"],
        },
        {
            "Parameter": "Replay Hours",
            "Value": str(report["test_hours"]),
        },
        {
            "Parameter": "Total Synthetic Fleet",
            "Value": str(report["fleet_total"]),
        },
        {
            "Parameter": "Eligible Vehicles",
            "Value": str(report["eligible_vehicles"]),
        },
        {
            "Parameter": "Excluded Vehicles",
            "Value": str(report["excluded_vehicles"]),
        },
        {
            "Parameter": "Hourly Capacity per Vehicle",
            "Value": str(
                assumptions[
                    "request_capacity_per_vehicle_hour"
                ]
            ),
        },
        {
            "Parameter": "Constrained Hourly Move Limit",
            "Value": str(
                assumptions[
                    "constrained_max_virtual_reassignments_per_hour"
                ]
            ),
        },
        {
            "Parameter": "Zone Floor",
            "Value": assumptions[
                "zone_floor_policy"
            ],
        },
    ])

    st.dataframe(
        configuration,
        hide_index=True,
        width="stretch"
    )

    section_intro(
        "Research Integrity"
    )

    flags = [
        "synthetic_only",
        "actual_dispatch_performed",
        "operational_forecast_ready",
        "route_feasibility_validated",
        "test_models_refitted",
        "policies_tuned_on_test",
    ]

    flag_table = pd.DataFrame([
        {
            "Research Property":
                flag.replace("_", " ").title(),

            "Value":
                str(report[flag]),
        }
        for flag in flags
    ])

    st.dataframe(
        flag_table,
        hide_index=True,
        width="stretch"
    )

    section_intro(
        "Coverage Calculation"
    )

    st.latex(
        r"C_{z,t}=\min(D_{z,t},V_{z,t}\times q)"
    )

    st.markdown(
        """
        Where:

        - **D:** Realized synthetic demand
        - **V:** Allocated eligible vehicles
        - **q:** Assumed hourly capacity per vehicle
        - **C:** Potentially covered requests
        """
    )

    st.latex(
        r"\mathrm{Coverage}\ (\%)="
        r"100\times"
        r"\frac{\sum_{z,t}C_{z,t}}"
        r"{\sum_{z,t}D_{z,t}}"
    )

    st.caption(
        "Coverage is calculated from total "
        "potentially covered requests divided "
        "by total synthetic demand, not the "
        "unweighted average of hourly percentages."
    )

    section_intro(
        "Research Limitations"
    )

    for limitation in report["limitations"]:

        st.markdown(
            f"- {limitation}"
        )

    with st.expander(
        "Verified Research Artifacts"
    ):

        st.dataframe(
            pd.DataFrame(
                report["artifacts"]
            ),
            hide_index=True,
            width="stretch"
        )

    with st.expander(
        "Source Fingerprints"
    ):

        fields = [
            "selection_manifest_sha256",
            "final_test_report_sha256",
            "forecast_sha256",
            "fleet_source_sha256",
        ]

        st.json({
            field: report[field]
            for field in fields
        })


# ============================================================
# MAIN PAGE
# ============================================================

def render_fleet_rebalancing_page():

    page_intro(
        "Fleet Rebalancing",
        "Forecast-driven fleet allocation "
        "and strategic performance analysis."
    )

    try:

        report = load_rebalancing_report()

        summary = load_rebalancing_summary()

    except Exception as exc:

        st.error(
            "Fleet Rebalancing research data "
            f"could not be validated: {exc}"
        )

        return

    research_notice(
        section="rebalancing",
        source_audit_status=report[
            "source_audit_status"
        ],
    )

    st.caption(
        "Calendar Static | 1-hour forecast | "
        f"{report['eligible_vehicles']} eligible vehicles | "
        f"{report['test_hours']:,} replay hours"
    )

    render_kpis(summary)

    st.divider()

    section = st.radio(
        "Analysis Section",
        options=SECTIONS,
        horizontal=True,
        key="fr_analysis_section",
        label_visibility="collapsed",
    )

    st.divider()

    try:

        if section == "Strategy Performance":

            render_strategy_performance(
                summary
            )

        elif section == "Fleet Allocation":

            render_fleet_allocation(
                load_fleet_zone_inventory(),
                load_rebalancing_zone_summary(),
                load_rebalancing_zone_hour(),
            )

        elif section == "Demand Coverage":

            render_demand_coverage(
                summary,
                load_rebalancing_zone_summary(),
            )

        elif section == "Temporal Analysis":

            render_temporal_analysis(
                load_rebalancing_zone_hour()
            )

        elif section == "Rebalancing Efficiency":

            render_rebalancing_efficiency(
                summary,
                load_rebalancing_hourly(),
                load_rebalancing_zone_summary(),
            )

        elif section == "Methodology":

            render_methodology(report)

    except Exception as exc:

        st.error(
            f"Unable to render {section}: {exc}"
        )


# ============================================================
# PAGE SMOKE TEST
# ============================================================

def smoke_test():

    initialize_chart_theme()

    report = load_rebalancing_report()

    summary = load_rebalancing_summary()

    hourly = load_rebalancing_hourly()

    zone_hour = load_rebalancing_zone_hour()

    zone_summary = load_rebalancing_zone_summary()

    inventory = load_fleet_zone_inventory()

    snapshot = load_eligible_fleet_snapshot()

    kpis = calculate_kpis(summary)

    require(
        np.isclose(
            kpis["coverage"],
            53.4601707369
        ),
        "Unexpected headline coverage"
    )

    require(
        kpis["additional_coverage"] == 1204,
        "Unexpected additional coverage"
    )

    require(
        np.isclose(
            kpis["move_reduction"],
            77.4193548387
        ),
        "Unexpected move reduction"
    )

    minimum = zone_hour[
        "target_timestamp"
    ].min().date()

    maximum = zone_hour[
        "target_timestamp"
    ].max().date()

    configurations = 0

    for strategy in STRATEGY_ORDER:

        for zone in [
            "All Zones",
            *ZONE_ORDER
        ]:

            series = prepare_temporal_series(
                zone_hour,
                strategy,
                zone,
                minimum,
                maximum,
            )

            require(
                len(series)
                == report["test_hours"],
                "Temporal series length mismatch"
            )

            require(
                (
                    series["potential_covered"]
                    + series["uncovered_requests"]
                    == series["synthetic_demand"]
                ).all(),
                "Temporal demand balance failure"
            )

            if zone == "All Zones":

                record = strategy_record(
                    summary,
                    strategy
                )

                require(
                    series["synthetic_demand"].sum()
                    == record["total_synthetic_demand"],
                    "Network demand aggregation mismatch"
                )

                require(
                    series["potential_covered"].sum()
                    == record["total_potential_covered"],
                    "Network coverage aggregation mismatch"
                )

                require(
                    series["virtual_in"].sum()
                    == record["total_virtual_reassignments"],
                    "Network move aggregation mismatch"
                )

                require(
                    series["allocated_vehicles"]
                    .eq(report["eligible_vehicles"])
                    .all(),
                    "Network fleet conservation failure"
                )

            else:

                record = zone_summary.loc[
                    zone_summary["strategy"].eq(strategy)
                    & zone_summary["zone_name"].eq(zone)
                ].iloc[0]

                require(
                    series["synthetic_demand"].sum()
                    == record["total_synthetic_demand"],
                    "Zone demand aggregation mismatch"
                )

                require(
                    series["potential_covered"].sum()
                    == record["total_potential_covered"],
                    "Zone coverage aggregation mismatch"
                )

            configurations += 1

            print(
                f"{strategy_label(strategy)} | "
                f"{zone} | PASS"
            )

    print("\nFLEET REBALANCING PAGE")
    print("=" * 60)

    print("Verified artifacts:",
          report["verified_artifact_count"])

    print("Snapshot:", snapshot.shape)
    print("Inventory:", inventory.shape)
    print("Hourly:", hourly.shape)
    print("Zone-hour:", zone_hour.shape)
    print("Zone summary:", zone_summary.shape)

    print(
        "Temporal configurations:",
        configurations
    )

    print(
        "Headline coverage:",
        f"{kpis['coverage']:.2f}%"
    )

    print(
        "Coverage gain:",
        f"{kpis['coverage_gain']:.2f} pp"
    )

    print(
        "Additional potential coverage:",
        kpis["additional_coverage"]
    )

    print(
        "Virtual move reduction:",
        f"{kpis['move_reduction']:.2f}%"
    )

    print("\nFLEET REBALANCING PAGE: SUCCESS")


if __name__ == "__main__":

    smoke_test()