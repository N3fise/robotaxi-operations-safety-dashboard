import html

import streamlit as st
import plotly.graph_objects as go

from chart_theme import (
    initialize_chart_theme,
    style_chart,
    ZONE_COLORS,
    PRIMARY,
    HEADING,
    TEXT,
    GRID,
    WHITE,
)


# ============================================================
# RESEARCH COLOR SYSTEM
# ============================================================

FORECAST_COLORS = {
    "actual": "#1E3A5F",
    "catboost": "#0D9488",
    "weekly_naive": "#94A3B8",
    "historical_mean": "#F59E0B",
    "persistence": "#A78BFA",
    "weather_scenario": "#60A5FA",
    "calendar_static": "#0D9488",
}

STRATEGY_COLORS = {
    "static": "#94A3B8",
    "historical": "#F59E0B",
    "predictive": "#3B82F6",
    "constrained_predictive": "#0D9488",
}

ERROR_COLORS = {
    "underprediction": "#60A5FA",
    "overprediction": "#F59E0B",
    "zero": "#94A3B8",
}

MODE_LABELS = {
    "calendar_static": "Calendar Static",
    "weather_scenario": "Weather Scenario",
}

STRATEGY_LABELS = {
    "static": "Static",
    "historical": "Historical",
    "predictive": "Predictive",
    "constrained_predictive": "Constrained Predictive",
}

MODEL_LABELS = {
    "catboost": "CatBoost",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "weekly_naive": "Weekly Naive",
    "historical_mean": "Historical Mean",
    "persistence": "Persistence",
}

HORIZON_LABELS = {
    1: "1 Hour",
    6: "6 Hours",
    24: "24 Hours",
}

STRATEGY_ORDER = [
    "static",
    "historical",
    "predictive",
    "constrained_predictive",
]

ZONE_ORDER = [
    "Education City",
    "Lusail",
    "Msheireb",
    "The Pearl",
    "West Bay",
]


# ============================================================
# RESEARCH DISCLAIMERS
# ============================================================

SYNTHETIC_NOTICE = (
    "SYNTHETIC RESEARCH DATA | "
    "Results are based on generated Doha demand "
    "and hypothetical fleet conditions. "
    "They do not represent actual Mowasalat "
    "operational performance."
)

FORECAST_NOTICE = (
    "Retrospective held-out test evaluation. "
    "No live demand forecast is produced. "
    "Accuracy on real Qatar demand is unverified."
)

WEATHER_NOTICE = (
    "Weather Scenario uses realized target-time "
    "weather conditions rather than weather "
    "forecasts available at the prediction origin. "
    "It is a retrospective research scenario."
)

REBALANCING_NOTICE = (
    "Potential demand coverage only. "
    "Vehicle reassignments are virtual. "
    "No actual dispatch, passenger service, "
    "or route feasibility is validated."
)

SENSITIVITY_NOTICE = (
    "Precomputed synthetic research scenarios. "
    "Results are descriptive and must not be "
    "interpreted as operational recommendations."
)


# ============================================================
# LABEL HELPERS
# ============================================================

def mode_label(value):
    return MODE_LABELS.get(
        value,
        str(value).replace("_", " ").title()
    )


def model_label(value):
    return MODEL_LABELS.get(
        value,
        str(value).replace("_", " ").title()
    )


def strategy_label(value):
    return STRATEGY_LABELS.get(
        value,
        str(value).replace("_", " ").title()
    )


def horizon_label(value):
    return HORIZON_LABELS.get(
        value,
        f"{value} Hours"
    )


# ============================================================
# PAGE COMPONENTS
# ============================================================

def page_intro(title, description):

    safe_title = html.escape(str(title))
    safe_description = html.escape(
        str(description)
    )

    st.markdown(
        f"""
        <div class="page-intro">
            <h2>{safe_title}</h2>
            <p>{safe_description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def research_notice(
    section=None,
    source_audit_status=None
):

    st.info(SYNTHETIC_NOTICE)

    notices = {
        "forecasting": FORECAST_NOTICE,
        "weather": WEATHER_NOTICE,
        "rebalancing": REBALANCING_NOTICE,
        "sensitivity": SENSITIVITY_NOTICE,
    }

    if section in notices:
        st.caption(notices[section])

    if source_audit_status is not None:

        if source_audit_status == "PASS":

            st.caption(
                "Source audit status: PASS"
            )

        else:

            st.warning(
                "Source audit status: "
                f"{source_audit_status}. "
                "Source verification is not complete."
            )


def section_intro(title, description=None):

    st.subheader(title)

    if description:
        st.caption(description)


def metric_row(metrics):

    if not metrics:
        return

    columns = st.columns(len(metrics))

    for col, metric in zip(columns, metrics):

        with col:

            st.metric(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta"),
                delta_color=metric.get(
                    "delta_color",
                    "normal"
                )
            )

            if metric.get("caption"):
                st.caption(metric["caption"])


# ============================================================
# CHART FORMATTING
# ============================================================

def style_research_chart(
    fig,
    title=None,
    x_title=None,
    y_title=None,
    height=440,
    show_legend=True,
    zero_line=False,
):

    fig = style_chart(
        fig,
        height=height
    )

    fig.update_layout(
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        showlegend=show_legend,
        hovermode="closest",

        margin=dict(
            l=65,
            r=30,
            t=100 if show_legend else 75,
            b=85,
            autoexpand=True
        ),

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11)
        ),
    )

    fig.update_xaxes(
        automargin=True,
        title_standoff=15
    )

    fig.update_yaxes(
        automargin=True,
        title_standoff=15
    )

    if title is not None:

        fig.update_layout(
            title=dict(
                text=title,
                x=0.03,
                xanchor="left",
                y=0.98,
                yanchor="top",
                font=dict(
                    size=18,
                    color=HEADING
                )
            )
        )

    if x_title is not None:
        fig.update_xaxes(
            title_text=x_title
        )

    if y_title is not None:
        fig.update_yaxes(
            title_text=y_title
        )

    if zero_line:

        fig.update_yaxes(
            zeroline=True,
            zerolinecolor="#94A3B8",
            zerolinewidth=1
        )

    return fig


def render_chart(
    fig,
    key,
    caption=None
):

    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={
            "displaylogo": False,
            "responsive": True,
        }
    )

    if caption:
        st.caption(caption)


def add_reference_line(
    fig,
    value,
    label,
    color="#94A3B8"
):

    fig.add_hline(
        y=value,
        line_dash="dash",
        line_color=color,
        annotation_text=label,
        annotation_position="top right"
    )

    return fig


# ============================================================
# SMOKE TEST
# ============================================================

def smoke_test():

    print("\n===== RESEARCH THEME =====\n")

    initialize_chart_theme()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[1, 2, 3, 4],
            y=[3, 5, 4, 7],
            name="Actual",
            line=dict(
                color=FORECAST_COLORS["actual"]
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[1, 2, 3, 4],
            y=[3.2, 4.8, 4.5, 6.7],
            name="CatBoost",
            line=dict(
                color=FORECAST_COLORS["catboost"]
            )
        )
    )

    fig = style_research_chart(
        fig,
        title="Theme Smoke Test",
        x_title="Hour",
        y_title="Synthetic Requests",
        height=440
    )

    fig = add_reference_line(
        fig,
        value=5,
        label="Reference"
    )

    # Validate chart serialization.
    serialized = fig.to_json()

    if not serialized:
        raise RuntimeError(
            "Chart serialization failed"
        )

    if fig.layout.height != 440:
        raise RuntimeError(
            "Unexpected chart height"
        )

    if len(fig.data) != 2:
        raise RuntimeError(
            "Unexpected chart trace count"
        )

    if fig.layout.paper_bgcolor != WHITE:
        raise RuntimeError(
            "Unexpected chart background"
        )

    if set(STRATEGY_COLORS) != set(STRATEGY_ORDER):
        raise RuntimeError(
            "Strategy color configuration mismatch"
        )

    if set(ZONE_ORDER) != set(ZONE_COLORS):
        raise RuntimeError(
            "Zone configuration mismatch"
        )

    if model_label("catboost") != "CatBoost":
        raise RuntimeError(
            "Model label mismatch"
        )

    if horizon_label(24) != "24 Hours":
        raise RuntimeError(
            "Horizon label mismatch"
        )

    print("Chart theme: robotaxi_light")
    print("Forecast colors:", len(FORECAST_COLORS))
    print("Strategy colors:", len(STRATEGY_COLORS))
    print("Zone colors:", len(ZONE_COLORS))
    print("Chart traces:", len(fig.data))
    print("Chart height:", fig.layout.height)
    print("Chart serialization: PASS")
    print("Label helpers: PASS")
    print("Research disclaimers: AVAILABLE")

    print("\nRESEARCH THEME: SUCCESS")


if __name__ == "__main__":
    smoke_test()