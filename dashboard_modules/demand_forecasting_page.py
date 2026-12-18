import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from .research_data import (
    require,
    load_model_selection,
    load_final_test_report,
    load_final_test_metrics,
    load_final_test_predictions,
    load_shap_data,
)

from .research_theme import (
    FORECAST_COLORS,
    ZONE_ORDER,
    MODE_LABELS,
    WEATHER_NOTICE,
    mode_label,
    horizon_label,
    page_intro,
    research_notice,
    section_intro,
    metric_row,
    style_research_chart,
    render_chart,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

MODEL_NAMES = {
    "catboost": "CatBoost",
    "naive": "Persistence (Naive)",
    "daily_naive": "Daily Naive",
    "weekly_naive": "Weekly Naive",
    "historical_mean": "Historical Mean",
}

MODEL_ORDER = [
    "catboost",
    "naive",
    "daily_naive",
    "weekly_naive",
    "historical_mean",
]

MODEL_COLORS = {
    "catboost": "#0D9488",
    "naive": "#A78BFA",
    "daily_naive": "#60A5FA",
    "weekly_naive": "#94A3B8",
    "historical_mean": "#F59E0B",
}

METRIC_LABELS = {
    "mae": "MAE",
    "rmse": "RMSE",
    "wape_pct": "WAPE (%)",
    "r2": "R²",
    "mean_bias": "Mean Bias",
    "peak_mae": "Peak MAE",
}


# ============================================================
# DATA HELPERS
# ============================================================

def filter_task(df, mode, horizon):

    return df.loc[
        (df["mode"] == mode)
        & (df["horizon"] == horizon)
    ].copy()


def selected_only(df):

    return df.loc[
        df["role"] == "selected"
    ].copy()


def selected_record(df):

    selected = selected_only(df)

    require(
        len(selected) == 1,
        "Expected one selected model record"
    )

    return selected.iloc[0]


def model_name(value):

    return MODEL_NAMES.get(value, value)


def format_metric(value, decimals=3):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def prepare_demand_series(
    predictions,
    zone,
    start_date,
    end_date,
    reference_models,
):

    df = predictions.copy()

    start = pd.Timestamp(start_date)

    end = (
        pd.Timestamp(end_date)
        + pd.Timedelta(days=1)
    )

    df = df.loc[
        (df["target_timestamp"] >= start)
        & (df["target_timestamp"] < end)
    ]

    if zone != "All Zones":

        df = df.loc[
            df["zone_name"] == zone
        ]

    require(
        not df.empty,
        "No predictions in selected period"
    )

    selected = selected_only(df)

    require(
        not selected.empty,
        "Selected predictions are missing"
    )

    # Actual demand is counted once per zone-hour.
    actual = (
        selected
        .groupby("target_timestamp")["target_demand"]
        .sum()
        .rename("Actual (Synthetic)")
    )

    models = [
        "catboost",
        *reference_models
    ]

    forecast = (
        df.loc[df["model"].isin(models)]
        .groupby(
            ["target_timestamp", "model"]
        )["prediction"]
        .sum()
        .unstack("model")
    )

    forecast = forecast.rename(
        columns=MODEL_NAMES
    )

    result = (
        pd.concat(
            [actual, forecast],
            axis=1
        )
        .sort_index()
        .reset_index()
    )

    require(
        not result.isna().any().any(),
        "Incomplete demand series"
    )

    return result


# ============================================================
# KPI SECTION
# ============================================================

def render_kpis(record, evaluation_level):

    unit = (
        "Requests per network-hour"
        if evaluation_level == "Network"
        else "Requests per zone-hour"
    )

    metric_row([
        {
            "label": "Selected Model",
            "value": model_name(record["model"]),
            "caption": (
                f'{record["version"].title()} checkpoint'
            ),
        },
        {
            "label": "MAE",
            "value": format_metric(record["mae"]),
            "caption": unit,
        },
        {
            "label": "RMSE",
            "value": format_metric(record["rmse"]),
            "caption": unit,
        },
    ])

    metric_row([
        {
            "label": "WAPE",
            "value": (
                f'{record["wape_pct"]:.2f}%'
            ),
            "caption": "Weighted absolute percentage error",
        },
        {
            "label": "R²",
            "value": format_metric(
                record["r2"], 4
            ),
            "caption": "Coefficient of determination",
        },
        {
            "label": "Test Observations",
            "value": f'{int(record["rows"]):,}',
            "caption": "Held-out synthetic test",
        },
    ])


# ============================================================
# TAB 1 — MODEL PERFORMANCE
# ============================================================

def render_performance(
    metrics,
    network_metrics,
    evaluation_level,
):

    section_intro(
        "Model Performance",
        "Frozen held-out test results. "
        "Model selection was completed before test evaluation."
    )

    data = (
        network_metrics.copy()
        if evaluation_level == "Network"
        else metrics.copy()
    )

    record = selected_record(data)

    if evaluation_level == "Network":

        weekly = data.loc[
            data["model"] == "weekly_naive",
            "mae"
        ]

        require(
            len(weekly) == 1,
            "Weekly network baseline missing"
        )

        weekly_mae = float(weekly.iloc[0])

        improvement = (
            100 * (weekly_mae - record["mae"])
            / weekly_mae
            if weekly_mae > 0
            else np.nan
        )

    else:

        weekly_mae = record["weekly_reference_mae"]

        improvement = record[
            "improvement_vs_weekly_pct"
        ]

    metric_row([
        {
            "label": "Weekly Baseline MAE",
            "value": format_metric(weekly_mae),
        },
        {
            "label": "MAE Improvement vs Weekly",
            "value": (
                f"{improvement:.2f}%"
                if np.isfinite(improvement)
                else "N/A"
            ),
        },
        {
            "label": "Peak Demand MAE",
            "value": format_metric(
                record["peak_mae"]
            ),
            "caption": (
                f'Threshold: {record["peak_threshold"]:.0f}'
            ),
        },
    ])

    metric = st.selectbox(
        "Performance Metric",
        options=list(METRIC_LABELS),
        format_func=lambda x: METRIC_LABELS[x],
        key="df_performance_metric",
    )

    data["model_label"] = (
        data["model"].map(model_name)
    )

    data["order"] = data["model"].map(
        {m: i for i, m in enumerate(MODEL_ORDER)}
    )

    data = data.sort_values("order")

    fig = go.Figure(
        go.Bar(
            x=data["model_label"],
            y=data[metric],
            marker_color=[
                MODEL_COLORS.get(m, "#94A3B8")
                for m in data["model"]
            ],
            text=data[metric].map(
                lambda x: format_metric(x)
            ),
            textposition="outside",
        )
    )

    fig = style_research_chart(
        fig,
        title=f"{evaluation_level} Model Comparison",
        y_title=METRIC_LABELS[metric],
        height=440,
        show_legend=False,
        zero_line=True,
    )

    render_chart(
        fig,
        key="df_model_comparison"
    )

    st.caption(
        "Lower MAE, RMSE, WAPE and Peak MAE are better. "
        "Higher R² is better. Mean bias should be "
        "interpreted relative to zero."
    )

    columns = [
        "model_label",
        "role",
        "version",
        "rows",
        "mae",
        "rmse",
        "wape_pct",
        "r2",
        "mean_bias",
        "peak_mae",
    ]

    st.dataframe(
        data[columns].round(4),
        hide_index=True,
        width="stretch",
    )


# ============================================================
# TAB 2 — DEMAND ANALYSIS
# ============================================================

def render_demand(predictions):

    section_intro(
        "Actual vs Predicted Demand",
        "Explore the historical synthetic test period."
    )

    minimum = (
        predictions["target_timestamp"]
        .min()
        .date()
    )

    maximum = (
        predictions["target_timestamp"]
        .max()
        .date()
    )

    default_end = min(
        minimum + pd.Timedelta(days=6),
        maximum
    )

    col1, col2 = st.columns(2)

    with col1:

        zone = st.selectbox(
            "Operating Zone",
            ["All Zones", *ZONE_ORDER],
            key="df_demand_zone",
        )

    with col2:

        dates = st.date_input(
            "Test Period",
            value=(minimum, default_end),
            min_value=minimum,
            max_value=maximum,
            key="df_demand_dates",
        )

    references = st.multiselect(
        "Reference Forecasts",
        options=MODEL_ORDER[1:],
        default=["weekly_naive"],
        format_func=model_name,
        key="df_demand_references",
    )

    if (
        not isinstance(dates, (tuple, list))
        or len(dates) != 2
    ):

        st.info(
            "Select a start and end date."
        )

        return

    series = prepare_demand_series(
        predictions,
        zone,
        dates[0],
        dates[1],
        references,
    )

    fig = go.Figure()

    for column in series.columns:

        if column == "target_timestamp":
            continue

        actual = (
            column == "Actual (Synthetic)"
        )

        model_id = next(
            (
                k for k, v in MODEL_NAMES.items()
                if v == column
            ),
            None
        )

        color = (
            FORECAST_COLORS["actual"]
            if actual
            else MODEL_COLORS.get(
                model_id, "#94A3B8"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=series["target_timestamp"],
                y=series[column],
                name=column,
                mode="lines",
                line=dict(
                    color=color,
                    width=2,
                    dash=(
                        "solid"
                        if actual or model_id == "catboost"
                        else "dot"
                    ),
                ),
            )
        )

    fig = style_research_chart(
        fig,
        title=f"Hourly Demand — {zone}",
        x_title="Target Time",
        y_title="Synthetic Requests",
        height=460,
    )

    fig.update_layout(
        hovermode="x unified"
    )

    render_chart(
        fig,
        key="df_demand_timeseries"
    )

    actual_total = series[
        "Actual (Synthetic)"
    ].sum()

    predicted_total = series[
        "CatBoost"
    ].sum()

    metric_row([
        {
            "label": "Synthetic Demand",
            "value": f"{actual_total:,.0f}",
        },
        {
            "label": "Predicted Demand",
            "value": f"{predicted_total:,.1f}",
        },
        {
            "label": "Displayed Hours",
            "value": f"{len(series):,}",
        },
    ])

    st.download_button(
        "Download Filtered Demand Data",
        data=series.to_csv(index=False),
        file_name="synthetic_demand_comparison.csv",
        mime="text/csv",
        key="df_demand_download",
    )


# ============================================================
# TAB 3 — SPATIAL ANALYSIS
# ============================================================

def render_spatial(
    predictions,
    zone_metrics,
):

    section_intro(
        "Spatial Demand Analysis",
        "Compare the five modeled Doha operating zones."
    )

    selected = selected_only(predictions)

    totals = (
        selected
        .groupby("zone_name", as_index=False)
        .agg(
            synthetic_demand=(
                "target_demand", "sum"
            ),
            predicted_demand=(
                "prediction", "sum"
            ),
        )
    )

    fig = go.Figure()

    fig.add_bar(
        x=totals["zone_name"],
        y=totals["synthetic_demand"],
        name="Actual (Synthetic)",
        marker_color=FORECAST_COLORS["actual"],
    )

    fig.add_bar(
        x=totals["zone_name"],
        y=totals["predicted_demand"],
        name="CatBoost",
        marker_color=FORECAST_COLORS["catboost"],
    )

    fig.update_layout(
        barmode="group"
    )

    fig = style_research_chart(
        fig,
        title="Total Test Demand by Zone",
        y_title="Synthetic Requests",
        height=440,
    )

    fig.update_xaxes(
        categoryorder="array",
        categoryarray=ZONE_ORDER,
    )

    render_chart(
        fig,
        key="df_zone_demand"
    )

    metric = st.selectbox(
        "Zone Performance Metric",
        options=[
            "mae",
            "rmse",
            "wape_pct",
            "r2",
            "peak_mae",
        ],
        format_func=lambda x: METRIC_LABELS[x],
        key="df_zone_metric",
    )

    data = selected_only(zone_metrics)

    fig = px.bar(
        data,
        x="zone_name",
        y=metric,
        text_auto=".3f",
        color_discrete_sequence=["#0D9488"],
    )

    fig = style_research_chart(
        fig,
        title="Selected Model — Zone Performance",
        y_title=METRIC_LABELS[metric],
        height=400,
        show_legend=False,
    )

    fig.update_xaxes(
        categoryorder="array",
        categoryarray=ZONE_ORDER,
    )

    render_chart(
        fig,
        key="df_zone_performance"
    )

    st.dataframe(
        data[
            [
                "zone_name",
                "rows",
                "mae",
                "rmse",
                "wape_pct",
                "r2",
                "peak_mae",
            ]
        ].round(4),
        hide_index=True,
        width="stretch",
    )


# ============================================================
# TAB 4 — ERROR ANALYSIS
# ============================================================

def render_errors(predictions):

    section_intro(
        "Forecast Error Analysis",
        "Residual = prediction minus synthetic demand."
    )

    zone = st.selectbox(
        "Residual Analysis Zone",
        ["All Zones", *ZONE_ORDER],
        key="df_error_zone",
    )

    df = selected_only(predictions)

    if zone != "All Zones":

        df = df.loc[
            df["zone_name"] == zone
        ].copy()

    df["residual"] = (
        df["prediction"]
        - df["target_demand"]
    )

    df["absolute_error"] = (
        df["residual"].abs()
    )

    df["hour"] = (
        df["target_timestamp"].dt.hour
    )

    metric_row([
        {
            "label": "Mean Residual",
            "value": format_metric(
                df["residual"].mean()
            ),
        },
        {
            "label": "MAE",
            "value": format_metric(
                df["absolute_error"].mean()
            ),
        },
        {
            "label": "Residual Std. Dev.",
            "value": format_metric(
                df["residual"].std()
            ),
        },
    ])

    fig = px.histogram(
        df,
        x="residual",
        nbins=60,
        color_discrete_sequence=["#0D9488"],
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#64748B",
    )

    fig = style_research_chart(
        fig,
        title="Residual Distribution",
        x_title="Prediction − Synthetic Demand",
        y_title="Frequency",
        show_legend=False,
    )

    render_chart(
        fig,
        key="df_residual_distribution"
    )

    hourly = (
        df.groupby("hour", as_index=False)
        .agg(
            mae=("absolute_error", "mean"),
            mean_residual=("residual", "mean"),
        )
    )

    fig = px.bar(
        hourly,
        x="hour",
        y="mae",
        color_discrete_sequence=["#60A5FA"],
    )

    fig = style_research_chart(
        fig,
        title="Mean Absolute Error by Target Hour",
        x_title="Hour of Day",
        y_title="MAE",
        show_legend=False,
    )

    fig.update_xaxes(
        dtick=1
    )

    render_chart(
        fig,
        key="df_hourly_error"
    )

    st.caption(
        "Negative residuals indicate underprediction. "
        "Positive residuals indicate overprediction. "
        "All Zones pools zone-hour observations; "
        "it is not a network-aggregated residual."
    )


# ============================================================
# TAB 5 — MODEL EXPLAINABILITY
# ============================================================

def render_explainability(mode, horizon):

    section_intro(
        "Model Explainability",
        "Precomputed SHAP explanations from validation data."
    )

    try:

        shap = load_shap_data()

    except Exception as exc:

        st.error(
            f"SHAP artifacts could not be loaded: {exc}"
        )

        return

    summary = filter_task(
        shap["models"],
        mode,
        horizon
    )

    require(
        len(summary) == 1,
        "Missing SHAP model summary"
    )

    record = summary.iloc[0]

    metric_row([
        {
            "label": "Explained Samples",
            "value": f'{int(record["sample_rows"]):,}',
        },
        {
            "label": "Model Features",
            "value": str(
                int(record["feature_count"])
            ),
        },
        {
            "label": "Top Feature",
            "value": record["top_feature"],
        },
    ])

    st.info(
        "SHAP values explain log expected demand, "
        "not direct changes in passenger counts. "
        "Feature importance is not causal evidence."
    )

    zone = st.selectbox(
        "Explanation Scope",
        ["Global", *ZONE_ORDER],
        key="df_shap_zone",
    )

    top_n = st.slider(
        "Number of Features",
        min_value=5,
        max_value=30,
        value=15,
        key="df_shap_top_n",
    )

    if zone == "Global":

        data = filter_task(
            shap["features"],
            mode,
            horizon
        )

    else:

        data = filter_task(
            shap["zones"],
            mode,
            horizon
        )

        data = data.loc[
            data["zone_name"] == zone
        ]

    top = (
        data.nlargest(
            top_n, "mean_abs_shap"
        )
        .sort_values("mean_abs_shap")
    )

    fig = px.bar(
        top,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        color="group",
    )

    fig = style_research_chart(
        fig,
        title=f"Feature Importance — {zone}",
        x_title="Mean Absolute SHAP (Log Demand)",
        height=max(440, top_n * 25 + 120),
    )

    fig.update_yaxes(
        automargin=True
    )

    render_chart(
        fig,
        key="df_shap_features"
    )

    groups = filter_task(
        shap["groups"],
        mode,
        horizon
    )

    fig = px.bar(
        groups.sort_values(
            "importance_share_pct"
        ),
        x="importance_share_pct",
        y="group",
        orientation="h",
        text_auto=".2f",
        color_discrete_sequence=["#0D9488"],
    )

    fig = style_research_chart(
        fig,
        title="Global Feature Group Importance",
        x_title="Absolute Attribution Share (%)",
        height=350,
        show_legend=False,
    )

    fig.update_yaxes(
        automargin=True
    )

    render_chart(
        fig,
        key="df_shap_groups",
        caption=(
            "Global validation sample only. "
            "Grouped shares sum absolute feature "
            "attributions; they are not independent "
            "group SHAP values."
        ),
    )

    st.caption(
        f'SHAP artifacts verified: '
        f'{shap["verified_artifacts"]}'
    )

    with st.expander(
        "Explainability Limitations"
    ):

        for limitation in shap["report"][
            "limitations"
        ]:

            st.markdown(
                f"- {limitation}"
            )


# ============================================================
# TAB 6 — METHODOLOGY
# ============================================================

def render_methodology(
    report,
    selection,
    verified_count,
):

    section_intro(
        "Research Methodology",
        "Data provenance, validation and research limitations."
    )

    status = pd.DataFrame([
        {
            "Control": "Final test validation",
            "Status": report["validation_status"],
        },
        {
            "Control": "Source audit",
            "Status": report["source_audit_status"],
        },
        {
            "Control": "Synthetic only",
            "Status": str(report["synthetic_only"]),
        },
        {
            "Control": "Operational forecast ready",
            "Status": str(
                report["operational_forecast_ready"]
            ),
        },
        {
            "Control": "Model refit",
            "Status": str(report["refit"]),
        },
        {
            "Control": "Selection changed on test",
            "Status": str(
                report["model_selection_changed"]
            ),
        },
        {
            "Control": "Verified final test artifacts",
            "Status": str(verified_count),
        },
    ])

    st.dataframe(
        status,
        hide_index=True,
        width="stretch",
    )

    st.subheader(
        "Frozen Model Selection"
    )

    columns = [
        "mode",
        "horizon",
        "model",
        "version",
        "validation_mae",
        "validation_rmse",
        "improvement_vs_weekly_pct",
    ]

    st.dataframe(
        selection[columns].round(4),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "The table above contains validation metrics "
        "used during model selection, not final test scores."
    )

    st.subheader(
        "Research Limitations"
    )

    for limitation in report["limitations"]:

        st.markdown(
            f"- {limitation}"
        )

    st.warning(
        "This dashboard is a research demonstration. "
        "Real-world demand forecasting performance "
        "and operational readiness are unverified."
    )


# ============================================================
# MAIN PAGE
# ============================================================

def render_demand_forecasting_page():

    page_intro(
        "Demand Forecasting",
        "Qatar Robotaxi Predictive Intelligence"
    )

    try:

        report, verified_count = (
            load_final_test_report()
        )

        _, selection = load_model_selection()

        metrics = load_final_test_metrics()

        predictions = (
            load_final_test_predictions()
        )

    except Exception as exc:

        st.error(
            f"Forecasting data validation failed: {exc}"
        )

        return

    research_notice(
        section="forecasting",
        source_audit_status=report.get(
            "source_audit_status"
        ),
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        mode = st.selectbox(
            "Forecast Mode",
            options=list(MODE_LABELS),
            format_func=mode_label,
            key="df_mode",
        )

    with col2:

        horizon = st.selectbox(
            "Forecast Horizon",
            options=[1, 6, 24],
            format_func=horizon_label,
            key="df_horizon",
        )

    with col3:

        evaluation_level = st.selectbox(
            "Evaluation Level",
            options=["Zone-hour", "Network"],
            key="df_evaluation_level",
        )

    if mode == "weather_scenario":

        st.warning(WEATHER_NOTICE)

    task_metrics = filter_task(
        metrics["all_metrics"],
        mode,
        horizon
    )

    task_network = filter_task(
        metrics["network_metrics"],
        mode,
        horizon
    )

    task_zones = filter_task(
        metrics["zone_metrics"],
        mode,
        horizon
    )

    task_predictions = filter_task(
        predictions,
        mode,
        horizon
    )

    active_metrics = (
        task_network
        if evaluation_level == "Network"
        else task_metrics
    )

    record = selected_record(
        active_metrics
    )

    render_kpis(
        record,
        evaluation_level
    )

    st.divider()

    st.caption(
        "Evaluation Level controls the KPI and "
        "Performance sections. Other sections "
        "use their own explicitly labeled scopes."
    )

    section = st.radio(
        "Analysis Section",
        options=[
            "Performance",
            "Demand Analysis",
            "Spatial Analysis",
            "Error Analysis",
            "Explainability",
            "Methodology",
        ],
        horizontal=True,
        key="df_section",
        label_visibility="collapsed",
    )

    try:

        if section == "Performance":

            render_performance(
                task_metrics,
                task_network,
                evaluation_level
            )

        elif section == "Demand Analysis":

            render_demand(
                task_predictions
            )

        elif section == "Spatial Analysis":

            render_spatial(
                task_predictions,
                task_zones
            )

        elif section == "Error Analysis":

            render_errors(
                task_predictions
            )

        elif section == "Explainability":

            render_explainability(
                mode,
                horizon
            )

        elif section == "Methodology":

            render_methodology(
                report,
                selection,
                verified_count
            )

    except Exception as exc:

        st.error(
            f"Analysis section could not be rendered: {exc}"
        )


# ============================================================
# SMOKE TEST
# ============================================================

def smoke_test():

    print(
        "\n===== DEMAND FORECASTING PAGE =====\n"
    )

    metrics = load_final_test_metrics()

    predictions = load_final_test_predictions()

    shap = load_shap_data()

    configurations = 0

    for mode in MODE_LABELS:

        for horizon in [1, 6, 24]:

            task = filter_task(
                predictions,
                mode,
                horizon
            )

            performance = filter_task(
                metrics["all_metrics"],
                mode,
                horizon
            )

            network = filter_task(
                metrics["network_metrics"],
                mode,
                horizon
            )

            zones = filter_task(
                metrics["zone_metrics"],
                mode,
                horizon
            )

            require(
                len(performance) == 5,
                "Expected five model evaluations"
            )

            require(
                len(network) == 5,
                "Expected five network evaluations"
            )

            require(
                len(zones) == 25,
                "Expected 25 zone evaluations"
            )

            selected = selected_only(task)

            record = selected_record(
                performance
            )

            require(
                len(selected) == int(record["rows"]),
                "Selected prediction count mismatch"
            )

            require(
                not selected.duplicated(
                    ["target_timestamp", "zone_id"]
                ).any(),
                "Duplicate selected zone-hour records"
            )

            require(
                (
                    selected.groupby(
                        "target_timestamp"
                    )["zone_id"].nunique() == 5
                ).all(),
                "Incomplete selected zone panels"
            )

            start = (
                task["target_timestamp"]
                .min()
                .date()
            )

            end = (
                task["target_timestamp"]
                .max()
                .date()
            )

            series = prepare_demand_series(
                task,
                "All Zones",
                start,
                end,
                ["weekly_naive"],
            )

            require(
                np.isclose(
                    series["Actual (Synthetic)"].sum(),
                    selected["target_demand"].sum(),
                ),
                "Actual demand aggregation mismatch"
            )

            require(
                np.isclose(
                    series["CatBoost"].sum(),
                    selected["prediction"].sum(),
                ),
                "Prediction aggregation mismatch"
            )

            require(
                len(
                    filter_task(
                        shap["models"],
                        mode,
                        horizon
                    )
                ) == 1,
                "Missing SHAP configuration"
            )

            configurations += 1

            print(
                f"{mode} | {horizon}h | "
                f"{len(selected):,} selected rows | "
                "PASS"
            )

    print(
        "\nConfigurations validated:",
        configurations
    )

    print(
        "SHAP artifacts:",
        shap["verified_artifacts"]
    )

    print(
        "Demand aggregation: PASS"
    )

    print(
        "DEMAND FORECASTING PAGE: SUCCESS"
    )


if __name__ == "__main__":
    smoke_test()