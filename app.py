import json
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from geographic_metrics import (
    calculate_geographic_metrics,
    calculate_zone_metrics
)
from chart_theme import (
    initialize_chart_theme,
    style_chart,
    STATUS_COLORS,
    RISK_COLORS,
    ZONE_COLORS,
    COMPLIANCE_COLORS,
    SEVERITY_COLORS,
    BENCHMARK_COLORS
)
from dashboard_modules.demand_forecasting_page import (
    render_demand_forecasting_page,
)

from dashboard_modules.fleet_rebalancing_page import (
    render_fleet_rebalancing_page,
)
from dashboard_modules.scenario_analysis_page import (
    render_scenario_analysis_page,
)
from dashboard_modules.research_methodology import (
    render_data_provenance,
    render_research_validation,
    render_research_transparency,
    render_research_kpis,
)

st.set_page_config(
    page_title="Robotaxi Operations & Safety",
    page_icon="🚕",
    layout="wide"
)
# ==========================================
# GLOBAL UI STYLING
# ==========================================

def load_custom_css():

    css_path = (
        Path(__file__).parent
        / "assets"
        / "style.css"
    )

    if css_path.exists():

        css = css_path.read_text(
            encoding="utf-8"
        )

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )


load_custom_css()
initialize_chart_theme()

# Load real Waymo safety data
DATA_DIR = Path(__file__).parent / "data"

@st.cache_data
def load_data():
    overall = pd.read_csv(DATA_DIR / "waymo_safety_overall.csv")
    groups = pd.read_csv(DATA_DIR / "waymo_safety_all_groups.csv")
    return overall, groups

overall, groups = load_data()

# Local public pilot data, kept separate from synthetic fleet telemetry.
@st.cache_data
def load_mowasalat():
    root = DATA_DIR / "mowasalat"
    return (
        pd.read_csv(root / "pilot_metrics.csv"),
        pd.read_csv(root / "deployment_timeline.csv", dtype={"event_date": str}),
        pd.read_csv(root / "operating_conditions.csv", dtype={"value": str}),
        json.loads((root / "test_routes.json").read_text(encoding="utf-8")),
        json.loads((root / "sources.json").read_text(encoding="utf-8")),
    )

try:
    pilot, timeline, conditions, routes_doc, sources_doc = load_mowasalat()
    pilot = pilot.set_index("metric_id", verify_integrity=True)
    source_lookup = {r["source_id"]: r for r in sources_doc["sources"]}
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Mowasalat data could not be loaded: {exc}")
    st.stop()


def pilot_panel(key):
    st.subheader("Mowasalat Robotaxi Pilot")
    st.caption("REAL LOCAL PUBLIC DATA | Qatar Ministry of Transport | Historical pilot announcements")
    specs = [("M001", "Pilot Trips", "{:,.0f}"),
             ("M002", "Intervention-Free Success", "{:.0f}%"),
             ("M003", "Autonomous Distance", "≈{:,.0f} km"),
             ("M005", "Phase II Test Vehicles", "{:.0f}")]
    for col, (mid, label, fmt) in zip(st.columns(4), specs):
        row = pilot.loc[mid]
        col.metric(label, fmt.format(float(row["value"])))
        col.caption(f'{row["phase"]} | {row["publication_date"]}')
    st.caption("Reported historical aggregates, not live fleet KPIs. The remaining 6% is not a measured remote assistance rate.")
    for sid in ("MOT_001", "MOT_002"):
        src = source_lookup[sid]
        st.markdown(f'[{sid} — {src["title"]}]({src["url"]}) · Access date: {src["access_date"]}')


def routes_panel():
    st.subheader("Published Doha Test Routes")
    st.caption("REAL LOCAL PUBLIC DATA | July 2026 announcement; current route status not verified")
    st.dataframe(pd.DataFrame(routes_doc["routes"])[["route_id", "origin", "destination", "approval_status", "deployment_status", "source_id"]], hide_index=True, use_container_width=True)
    st.caption("Exact approved geometry and distances are unavailable. Existing simulated vehicle positions are not evidence of route compliance.")
    st.markdown(f'[MOT route announcement]({source_lookup["MOT_001"]["url"]})')




# Load synthetic robotaxi fleet
@st.cache_data
def load_fleet():
    return pd.read_csv(
        DATA_DIR / "synthetic" / "robotaxi_fleet.csv",
        keep_default_na=False
    )

fleet = load_fleet()

# Risk assessment is loaded from the generated snapshot.
risk_path = DATA_DIR / "synthetic" / "robotaxi_fleet_risk.csv"
if not risk_path.exists():
    st.error("Risk snapshot missing. Run python risk_engine.py first.")
    st.stop()
risk_data = pd.read_csv(risk_path, keep_default_na=False)
risk_columns = ["vehicle_id", "risk_level", "risk_reasons", "odd_assessment"]
if not set(risk_columns).issubset(risk_data.columns):
    st.error("Risk snapshot is missing required columns.")
    st.stop()
from risk_engine import evaluate_fleet

expected_risk = evaluate_fleet(
    pd.read_csv(
        DATA_DIR / "synthetic" / "robotaxi_fleet.csv"
    )
)

expected_snapshot = (
    expected_risk[risk_columns]
    .fillna("")
    .astype(str)
    .sort_values("vehicle_id")
    .reset_index(drop=True)
)

actual_snapshot = (
    risk_data[risk_columns]
    .fillna("")
    .astype(str)
    .sort_values("vehicle_id")
    .reset_index(drop=True)
)

if not expected_snapshot.equals(actual_snapshot):
    st.error(
        "Risk snapshot does not match current fleet "
        "assessment. Run python risk_engine.py again."
    )
    st.stop()
if risk_path.stat().st_mtime < (DATA_DIR / "synthetic" / "robotaxi_fleet.csv").stat().st_mtime:
    st.error("Risk snapshot is outdated. Run python risk_engine.py again.")
    st.stop()
fleet = fleet.merge(risk_data[risk_columns], on="vehicle_id", validate="one_to_one")
fleet["odd_compliance"] = fleet["odd_assessment"].astype(str).str.strip().str.lower().map({"compliant": "Compliant", "violation": "Violation", "non-compliant": "Violation", "non compliant": "Violation", "noncompliant": "Violation"}).fillna("Unknown")
RISK_LEVELS = ["Low", "Medium", "High", "Critical", "Unknown"]
fleet["risk_level"] = fleet["risk_level"].where(fleet["risk_level"].isin(RISK_LEVELS), "Unknown")

def risk_panel(data, key):
    st.subheader("Fleet Risk Monitoring")
    st.caption("SYNTHETIC DATA | Rule-based assessment of generated snapshot")
    counts = data["risk_level"].value_counts().reindex(RISK_LEVELS, fill_value=0)
    for col, level in zip(st.columns(len(RISK_LEVELS)), RISK_LEVELS):
        col.metric(f"{level} Risk", int(counts[level]))
    summary = counts.rename_axis("Risk Level").reset_index(name="Vehicles")
    st.plotly_chart(style_chart(px.bar(summary, x="Risk Level", y="Vehicles", color="Risk Level", color_discrete_map=RISK_COLORS, title="Risk Distribution")), width="stretch", theme=None, key=key)
    flagged = data[data["risk_level"].isin(["Medium", "High", "Critical", "Unknown"]) | (data["odd_assessment"] != "Compliant")]
    if not flagged.empty:
        st.warning(f"{len(flagged)} vehicles require risk or ODD review.")
        st.dataframe(flagged[["vehicle_id", "zone", "risk_level", "risk_reasons", "odd_assessment"]], hide_index=True, use_container_width=True)
    else:
        st.info("No risk or ODD review flags in the selected snapshot.")
    st.caption("Low risk does not establish vehicle safety or regulatory compliance.")



def event_map_panel(history, zones, key):
    st.subheader("Recorded Scenario Events")
    st.caption("SYNTHETIC | Manual scenario injections since reset, not actual crashes or a complete incident log.")
    if history.empty:
        st.info("No recorded scenario events. Apply a scenario in Live Simulation.")
        return
    required = {"zone", "scenario", "risk_level", "latitude", "longitude"}
    if not required.issubset(history.columns):
        st.warning("Event history lacks required location or classification fields.")
        return
    events = history.loc[history["zone"].isin(zones)].copy()
    types = sorted(events["scenario"].dropna().unique())
    risks = sorted(events["risk_level"].dropna().unique())
    chosen_types = st.multiselect("Event type", types, default=types, key=key+"_types")
    chosen_risks = st.multiselect("Event risk", risks, default=risks, key=key+"_risks")
    events = events.loc[events["scenario"].isin(chosen_types) & events["risk_level"].isin(chosen_risks)]
    from live_map import prepare_events
    mapped = prepare_events(events)
    st.caption(f"{len(mapped)} mapped / {len(events)} matching events. Missing or invalid coordinates are not mapped.")
    if mapped:
        from live_map import render_live_map
        render_live_map(None, zone="All zones", running=False, tick=0,
                        interval=5, routes={}, events=events, key=key+"_map", event_only=True)
    else:
        st.info("No matching events with valid coordinates.")
    st.dataframe(events, hide_index=True, width="stretch")


st.markdown("""
<div class="dashboard-header">
    <div class="header-eyebrow">
        INTELLIGENT MOBILITY · DOHA, QATAR
    </div>
    <div class="header-title">
        Robotaxi Operations & Safety
    </div>
    <div class="header-subtitle">
        Fleet Intelligence, Autonomous Mobility & Regulatory Oversight
    </div>
    <div class="header-tag">
        MOWASALAT / KARWA — DEMONSTRATION PROJECT
    </div>
</div>
""", unsafe_allow_html=True)

st.info(
    "REAL LOCAL: Mowasalat / Qatar MOT public pilot announcements. "
    "REAL EXTERNAL: NHTSA ADS reports and Waymo safety benchmarks. "
    "SYNTHETIC: hypothetical Doha fleet, not actual Mowasalat telemetry or performance."
)

# ==========================================
# SIDEBAR & NAVIGATION
# ==========================================

st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="brand-icon">K</div>
    <div class="brand-name">KARWA</div>
    <div class="brand-subtitle">Robotaxi Intelligence</div>
</div>

<div class="sidebar-section">WORKSPACE</div>
""", unsafe_allow_html=True)


NAVIGATION_PAGES = [
    "Overview",
    "Safety & Incidents",
    "Fleet Operations",
    "Operational Performance",
    "Regulator / MOT",
    "Live Simulation",
    "Demand Forecasting",
    "Fleet Rebalancing",
    "Scenario Analysis",
    "Data Sources & Methodology",
]


page = st.sidebar.radio(
    "Navigation",
    NAVIGATION_PAGES,
    label_visibility="collapsed",
    key="main_navigation"
)


st.sidebar.divider()


st.sidebar.markdown("""
<div class="sidebar-section">DATA ENVIRONMENT</div>

<div class="source-item">
    <span class="source-dot local"></span>
    Public Local Evidence
</div>

<div class="source-item">
    <span class="source-dot external"></span>
    External Reference Data
</div>

<div class="source-item">
    <span class="source-dot contextual"></span>
    Qatar Contextual Data
</div>

<div class="source-item">
    <span class="source-dot synthetic"></span>
    Synthetic Research Data
</div>

<div class="sidebar-footer">
    Research &amp; Demonstration Platform<br>
    Robotaxi Dashboard &middot; v1.0<br><br>
    Not a live operational system
</div>
""", unsafe_allow_html=True)

if page == "Overview":
    st.markdown('<div class="page-intro"><h2>Overview</h2><p>Executive overview of local pilot evidence, simulated fleet readiness and external safety benchmarks.</p></div>', unsafe_allow_html=True)
    pilot_panel("overview")
    st.subheader("Simulated Fleet Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Fleet",len(fleet))
    active_count = fleet["status"].isin(
    ["In Service", "Available"]).sum()
    c2.metric("Active Vehicles", int(active_count))
    c3.metric("Safety Source", "Waymo")
    c4.metric("Deployment", "Doha")

    st.caption(
        "Fleet counts are illustrative synthetic values."
    )

    risk_panel(fleet, "overview_risk")

    st.subheader("International Safety Reference")
    st.caption("REAL EXTERNAL DATA | Waymo | Not Mowasalat safety performance")

    injury = overall[
        (overall["Outcome"] == "Any Injury")
        & (
            overall["Benchmark Comparison"]
            == "Any-injury-reported"
        )
    ]

    if not injury.empty:
        row = injury.iloc[0]
        a, b, c = st.columns(3)

        a.metric(
            "Waymo Injury Rate",
            f'{row["Waymo IPMM"]:.3f}'
        )
        b.metric(
            "Benchmark Injury Rate",
            f'{row["Benchmark IPMM"]:.3f}'
        )
        c.metric(
            "Waymo Rate Ratio",
            f'{row["Waymo Rate Ratio"]:.3f}'
        )

    st.caption(
        "Crash rates per million miles. "
        "Published Waymo benchmark methodology."
    )

    st.subheader("Deployment Timeline")
    for _, event in timeline.sort_values("event_date").iterrows():
        st.markdown(f'**{event["event_date"]} — {event["event_title"]}**')
        st.caption(f'{event["description"]} | {event["source_id"]}')
    st.divider()

elif page == "Safety & Incidents":
    st.markdown('<div class="page-intro"><h2>Safety &amp; Incidents</h2><p>Explore reported ADS incidents and exposure-adjusted external safety benchmarks.</p></div>', unsafe_allow_html=True)
    st.subheader("NHTSA ADS Crash Report Analytics")
    st.caption("REAL EXTERNAL DATA | US ADS reports, not Mowasalat incidents")
    try:
        with (DATA_DIR / "nhtsa" / "sgo_summary.json").open(encoding="utf-8-sig") as f:
            sgo = json.load(f)
        reports = pd.DataFrame(sgo["incidents"])
        assert reports["id"].is_unique and len(reports) == sgo["meta"]["reports_after_dedup"]
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        st.error(f"NHTSA dataset unavailable or invalid: {exc}")
        st.stop()
    severity_labels = {"Yaralanma yok": "No injury reported", "Hafif yaralanma": "Minor injury", "Orta yaralanma": "Moderate injury", "Ciddi yaralanma": "Serious injury", "Ölümlü Kaza": "Fatal injury", "Bilinmiyor": "Unknown"}
    reports["severity"] = reports["severity"].map(severity_labels).fillna("Unknown")
    reports["odd"] = reports["odd"].replace({"No, see Narrative": "No"}).map(lambda v: "Redacted" if str(v).startswith("[REDACTED") else v)
    st.markdown("[NHTSA Standing General Order crash reporting](https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting)")
    st.caption(f'Processed: {sgo["meta"]["processed_on"]} | Full dataset: {len(reports):,} reports. Source metadata lists {sgo["meta"]["unique_incidents"]:,} unique incident IDs; reports are not necessarily distinct crashes.')
    st.warning("Reporting rules changed in June 2025. Recent months may be incomplete. Report counts are not exposure-adjusted safety rates or fault determinations.")
    months = sorted(reports["month"].unique())
    a,b = st.columns(2)
    start = a.selectbox("From month", months, key="sgo_start")
    end = b.selectbox("To month", months, index=len(months)-1, key="sgo_end")
    entities = sorted(reports["entity"].unique())
    selected = st.multiselect("Reporting entities", entities, default=entities, key="sgo_entities")
    filter_left, filter_right = st.columns(2)
    severities = list(severity_labels.values())
    chosen = filter_left.multiselect("Injury severity", severities, default=severities, key="sgo_severity")
    odd_options = sorted(reports["odd"].unique())
    odds = filter_right.multiselect("Reported ODD status", odd_options, default=odd_options, key="sgo_odd")
    subset = reports[reports["month"].between(start,end) & reports["entity"].isin(selected) & reports["severity"].isin(chosen) & reports["odd"].isin(odds)].copy()
    st.caption("KPIs and charts reflect the selected report filters.")
    cols = st.columns(4)
    for col,label,value in zip(cols,["Crash reports","No injury reported","Serious injury reports","Fatal injury reports"],[len(subset),subset["severity"].eq("No injury reported").sum(),subset["severity"].eq("Serious injury").sum(),subset["severity"].eq("Fatal injury").sum()]):
        col.metric(label, f"{value:,}")
    if subset.empty:
        st.info("No reports match the filters.")
    else:
        monthly = subset.groupby("month").size().reset_index(name="Reports")
        st.plotly_chart(style_chart(px.bar(monthly,x="month",y="Reports",title="Monthly Report Counts",labels={"month":"Incident month"},color_discrete_sequence=["#14B8A6"]).update_yaxes(rangemode="tozero")),width="stretch", theme=None)
        st.caption("Only months with matching reports are displayed; missing months are not assumed to be zero.")

        def report_chart(field, title, key):

            counts = (
                subset[field]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Reports")
                .sort_values("Reports")
            )

            if field == "severity":

                fig = px.bar(
                    counts,
                    x="Reports",
                    y="Category",
                    orientation="h",
                    color="Category",
                    color_discrete_map=SEVERITY_COLORS,
                    title=title
                )

                fig.update_layout(showlegend=False)

            else:

                fig = px.bar(
                    counts,
                    x="Reports",
                    y="Category",
                    orientation="h",
                    color_discrete_sequence=["#14B8A6"],
                    title=title
                )

            fig.update_traces(
                hovertemplate=(
                    "%{y}<br>"
                    "Reports: %{x:,}"
                    "<extra></extra>"
                )
            )

            fig.update_xaxes(
                rangemode="tozero",
                showgrid=True
            )

            fig.update_yaxes(showgrid=False)

            st.plotly_chart(
                style_chart(fig),
                width="stretch",
                theme=None,
                key=key
            )

        left,right = st.columns(2)
        with left:
            report_chart("entity","Reports by Reporting Entity","sgo_entity_chart")
            report_chart("with","Collision Counterpart / Object","sgo_collision_chart")
        with right:
            report_chart("severity","Reported Injury Severity","sgo_severity_chart")
            report_chart("odd","Reported ODD Status","sgo_odd_chart")
        st.caption("ODD status is reported context, not an independent compliance determination. Redacted is not a violation.")
        st.subheader("Crash Report Register")
        st.dataframe(subset,hide_index=True,use_container_width=True)
        report_id = st.selectbox("Inspect report ID",subset["id"].tolist(),key="sgo_report_id")
        st.json(subset.loc[subset["id"].eq(report_id)].iloc[0].to_dict())
        st.download_button("Download filtered crash reports",subset.to_csv(index=False),"nhtsa_filtered_reports.csv","text/csv")
    with st.expander("Roadway distribution — full dataset only"):
        road = pd.DataFrame(sgo["by_roadway"])
        st.plotly_chart(style_chart(px.bar(road,x="name",y="count",labels={"name":"Roadway","count":"Reports"},color_discrete_sequence=["#60A5FA"]).update_yaxes(rangemode="tozero")),width="stretch", theme=None)
        st.caption("Roadway is not present in individual report records; this chart is not affected by filters.")
    st.divider()
    st.subheader("Safety Comparison")
    st.caption("REAL EXTERNAL DATA | Waymo and its published human benchmark; no local crash rate is available in the current dataset.")

    outcome = st.selectbox(
        "Select Outcome",
        sorted(overall["Outcome"].dropna().unique())
    )

    filtered = overall[
        overall["Outcome"] == outcome
    ].copy()

    st.dataframe(
        filtered,
        use_container_width=True
    )

    chart = px.bar(
        filtered,
        x="Benchmark Comparison",
        y=["Waymo IPMM", "Benchmark IPMM"],
        barmode="group",
        color_discrete_map=BENCHMARK_COLORS,
        title="Waymo vs Human Benchmark"
    )

    st.plotly_chart(style_chart(chart), width="stretch", theme=None)


elif page == "Fleet Operations":
    st.markdown('<div class="page-intro"><h2>Fleet Operations</h2><p>Monitor the static fleet snapshot, vehicle health and operating restrictions.</p></div>', unsafe_allow_html=True)

    st.subheader("Fleet Operations & Monitoring")

    st.caption(
        "SYNTHETIC DATA | Hypothetical Doha Robotaxi Deployment"
    )

    # --------------------------------------------------
    # FLEET KPIs
    # --------------------------------------------------

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Fleet",
        len(fleet)
    )

    c2.metric(
        "In Service",
        int((fleet["status"] == "In Service").sum())
    )

    c3.metric(
        "Available",
        int((fleet["status"] == "Available").sum())
    )

    c4.metric(
        "Charging",
        int((fleet["status"] == "Charging").sum())
    )

    c5.metric(
        "Average Battery",
        f'{fleet["battery_level"].mean():.1f}%'
    )

    st.caption("Fleet KPIs above cover the entire static snapshot; filters below apply to the map and details.")

    # --------------------------------------------------
    # FILTERS
    # --------------------------------------------------

    st.subheader("Fleet Filters")

    f1, f2, f3, f4 = st.columns(4)

    with f1:
        selected_zones = st.multiselect(
            "Operating Zone",
            options=sorted(fleet["zone"].unique()),
            default=sorted(fleet["zone"].unique())
        )

    with f2:
        selected_status = st.multiselect(
            "Vehicle Status",
            options=sorted(fleet["status"].unique()),
            default=sorted(fleet["status"].unique())
        )

    with f3:
        battery_range = st.slider(
            "Battery Level (%)",
            min_value=0,
            max_value=100,
            value=(0, 100)
        )

    selected_risks = f4.multiselect("Risk Level", RISK_LEVELS, default=RISK_LEVELS)

    filtered_fleet = fleet[
        fleet["zone"].isin(selected_zones)
        & fleet["status"].isin(selected_status)
        & fleet["risk_level"].isin(selected_risks)
        & fleet["battery_level"].between(
            battery_range[0],
            battery_range[1]
        )
    ].copy()

    st.caption(
        f"Displaying {len(filtered_fleet)} of "
        f"{len(fleet)} vehicles"
    )

    # --------------------------------------------------
    # INTERACTIVE FLEET MAP
    # --------------------------------------------------

    st.subheader("Doha Fleet Map")

    status_colors = STATUS_COLORS

    map_mode = st.radio("Map color", ["Vehicle Status", "Risk Level"], horizontal=True)
    fig = px.scatter_map(
        filtered_fleet,
        lat="latitude",
        lon="longitude",
        color="risk_level" if map_mode == "Risk Level" else "status",
        color_discrete_map=RISK_COLORS if map_mode == "Risk Level" else status_colors,
        hover_name="vehicle_id",
        hover_data={
            "zone": True,
            "battery_level": True,
            "speed_kmh": True,
            "odd_compliance": True,
            "risk_level": True,
            "risk_reasons": True,
            "incident_status": True,
            "latitude": False,
            "longitude": False
        },
        zoom=10,
        center={"lat": 25.34, "lon": 51.51},
        height=550,
        map_style="carto-positron"
    )

    fig.update_traces(marker={"size": 14})

    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        legend_title=map_mode
    )

    st.plotly_chart(
        style_chart(fig),
        width="stretch",
        theme=None
    )

    # --------------------------------------------------
    # VEHICLE DETAILS
    # --------------------------------------------------

    st.divider()
    st.subheader("Vehicle Details")

    if not filtered_fleet.empty:

        selected_vehicle = st.selectbox(
            "Select Vehicle",
            filtered_fleet["vehicle_id"].tolist()
        )

        vehicle = filtered_fleet[
            filtered_fleet["vehicle_id"] == selected_vehicle
        ].iloc[0]

        d1, d2, d3, d4 = st.columns(4)

        d1.metric("Vehicle ID", vehicle["vehicle_id"])
        d2.metric("Status", vehicle["status"])
        d3.metric(
            "Battery",
            f'{vehicle["battery_level"]}%'
        )
        d4.metric(
            "Speed",
            f'{vehicle["speed_kmh"]} km/h'
        )

        st.write("Risk Level:", vehicle["risk_level"])
        st.write("Risk Reasons:", vehicle["risk_reasons"])
        st.write("ODD Assessment:", vehicle["odd_assessment"])

        st.progress(
            int(vehicle["battery_level"])
        )

        left, right = st.columns(2)

        with left:
            st.markdown("#### Operational Information")

            st.write("Zone:", vehicle["zone"])
            st.write("Model:", vehicle["vehicle_model"])
            st.write("Passengers:", vehicle["passenger_count"])
            st.write("Completed Trips:", vehicle["completed_trips"])
            st.write("Distance:", vehicle["distance_km"], "km")
            st.write("Revenue:", vehicle["revenue_qar"], "QAR")

        with right:
            st.markdown("#### Operational Design Domain")

            st.write(
                "Maximum Speed:",
                vehicle["max_speed_kmh"],
                "km/h"
            )
            st.write(
                "Allowed Weather:",
                vehicle["allowed_weather"]
            )
            st.write(
                "Current Weather:",
                vehicle["weather_condition"]
            )
            st.write(
                "Allowed Road Type:",
                vehicle["allowed_road_type"]
            )
            st.write(
                "Operating Hours:",
                vehicle["operating_hours"]
            )
            st.write(
                "Partial ODD Check:",
                vehicle["odd_compliance"]
            )
            st.write(
                "Incident Status:",
                vehicle["incident_status"]
            )

    else:
        st.warning("No vehicles match the selected filters.")

    # --------------------------------------------------
    # FLEET TABLE
    # --------------------------------------------------

    st.divider()
    st.subheader("Fleet Monitoring Table")

    st.dataframe(
        filtered_fleet[
            [
                "vehicle_id",
                "zone",
                "status",
                "battery_level",
                "speed_kmh",
                "completed_trips",
                "risk_level",
                "risk_reasons",
                "odd_compliance",
                "incident_status"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Simulated vehicle positions are not road-snapped. "
        "ODD checks currently cover speed, weather and road "
        "type only. This is not a live operational system."
    )

    with st.expander("Published local test routes — historical context"):
        routes_panel()

elif page == "Operational Performance":
    st.markdown('<div class="page-intro"><h2>Operational Performance</h2><p>Assess service availability, trip activity and illustrative financial performance.</p></div>', unsafe_allow_html=True)

    st.subheader("Operational Performance & Service Analytics")

    st.caption(
        "SYNTHETIC DATA | Hypothetical Doha Deployment"
    )

    # --------------------------------------------------
    # FILTERS
    # --------------------------------------------------

    selected_zones = st.multiselect(
        "Select Operating Zones",
        options=sorted(fleet["zone"].unique()),
        default=sorted(fleet["zone"].unique()),
        key="operations_zones"
    )

    ops = fleet[
        fleet["zone"].isin(selected_zones)
    ].copy()

    if ops.empty:
        st.warning("Please select at least one operating zone.")
        st.stop()

    # --------------------------------------------------
    # KPI CALCULATIONS
    # --------------------------------------------------

    total_vehicles = len(ops)

    in_service = (
        ops["status"] == "In Service"
    ).sum()

    available = (
        ops["status"] == "Available"
    ).sum()

    charging = (
        ops["status"] == "Charging"
    ).sum()

    maintenance = (
        ops["status"] == "Maintenance"
    ).sum()

    total_trips = ops["completed_trips"].sum()
    total_distance = ops["distance_km"].sum()
    total_revenue = ops["revenue_qar"].sum()

    availability_rate = (
        (in_service + available) / total_vehicles * 100
    )

    service_rate = (
        in_service / total_vehicles * 100
    )

    charging_rate = (
        charging / total_vehicles * 100
    )

    maintenance_rate = (
        maintenance / total_vehicles * 100
    )

    revenue_per_trip = (
        total_revenue / total_trips
        if total_trips > 0 else 0
    )

    trips_per_vehicle = total_trips / total_vehicles

    # --------------------------------------------------
    # MAIN KPI CARDS
    # --------------------------------------------------

    st.markdown("### Service Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Fleet Availability",
        f"{availability_rate:.1f}%"
    )

    c2.metric(
        "Active Service Rate",
        f"{service_rate:.1f}%"
    )

    c3.metric(
        "Completed Trips",
        f"{total_trips:,}"
    )

    c4.metric(
        "Total Distance",
        f"{total_distance:,.1f} km"
    )

    st.divider()

    st.markdown("### Financial Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Revenue",
        f"{total_revenue:,.2f} QAR"
    )

    c2.metric(
        "Revenue per Trip",
        f"{revenue_per_trip:.2f} QAR"
    )

    c3.metric(
        "Trips per Vehicle",
        f"{trips_per_vehicle:.1f}"
    )

    st.divider()

    st.markdown("### Fleet Health")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Battery",
        f'{ops["battery_level"].mean():.1f}%'
    )

    c2.metric(
        "Charging Rate",
        f"{charging_rate:.1f}%"
    )

    c3.metric(
        "Maintenance Rate",
        f"{maintenance_rate:.1f}%"
    )

    # --------------------------------------------------
    # FLEET STATUS DISTRIBUTION
    # --------------------------------------------------

    st.divider()

    left, right = st.columns(2)

    status_colors = STATUS_COLORS

    status_summary = (
        ops["status"]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Vehicles")
    )

    with left:

        fig_status = px.pie(
            status_summary,
            names="Status",
            values="Vehicles",
            hole=0.6,
            color="Status",
            color_discrete_map=status_colors,
            title="Fleet Status Distribution"
        )

        fig_status.update_traces(
            textinfo="percent+label"
        )

        st.plotly_chart(
            style_chart(fig_status),
            width="stretch", theme=None
        )

    # --------------------------------------------------
    # ZONE PERFORMANCE
    # --------------------------------------------------

    zone_summary = (
        ops.groupby("zone")
        .agg(
            vehicles=("vehicle_id", "count"),
            completed_trips=("completed_trips", "sum"),
            distance_km=("distance_km", "sum"),
            revenue_qar=("revenue_qar", "sum"),
            average_battery=("battery_level", "mean")
        )
        .reset_index()
    )

    zone_summary["trips_per_vehicle"] = (
        zone_summary["completed_trips"]
        / zone_summary["vehicles"]
    )

    zone_summary["revenue_per_trip"] = (
        zone_summary["revenue_qar"]
        / zone_summary["completed_trips"].replace(0, float("nan"))
    )

    with right:

        fig_trips = px.bar(
            zone_summary.sort_values(
                "completed_trips",
                ascending=True
            ),
            x="completed_trips",
            y="zone",
            orientation="h",
            color="zone",
            color_discrete_map=ZONE_COLORS,
            title="Completed Trips by Zone",
            labels={
                "completed_trips": "Completed Trips",
                "zone": "Operating Zone"
            }
        )

        fig_trips.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig_trips),
            width="stretch", theme=None
        )

    # --------------------------------------------------
    # REVENUE AND ENERGY ANALYTICS
    # --------------------------------------------------

    left, right = st.columns(2)

    with left:

        fig_revenue = px.bar(
            zone_summary,
            x="zone",
            y="revenue_qar",
            color="zone",
            color_discrete_map=ZONE_COLORS,
            title="Revenue by Operating Zone",
            labels={
                "zone": "Operating Zone",
                "revenue_qar": "Revenue (QAR)"
            }
        )

        fig_revenue.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig_revenue),
            width="stretch", theme=None
        )

    with right:

        fig_battery = px.histogram(
            ops,
            x="battery_level",
            color="status",
            color_discrete_map=status_colors,
            nbins=10,
            title="Battery Level Distribution",
            labels={
                "battery_level": "Battery Level (%)",
                "status": "Vehicle Status"
            }
        )

        st.plotly_chart(
            style_chart(fig_battery),
            width="stretch", theme=None
        )

    # --------------------------------------------------
    # ZONE PERFORMANCE TABLE
    # --------------------------------------------------

    st.divider()
    risk_panel(ops, "operations_risk")
    st.divider()
    st.subheader("Zone Performance Summary")

    st.dataframe(
        zone_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Operational Report",
        data=zone_summary.to_csv(index=False),
        file_name="operational_performance.csv",
        mime="text/csv"
    )

    st.caption(
        "All operational and financial values are synthetic. "
        "Availability and service rates represent a simulated "
        "snapshot, not time-based utilization."
    )

    with st.expander("Local pilot metrics — historical context"):
        pilot_panel("operations")

elif page == "Regulator / MOT":
    st.markdown('<div class="page-intro"><h2>Regulator / MOT</h2><p>Prioritize geographic exceptions, safety alerts and regulatory review.</p></div>', unsafe_allow_html=True)

    st.subheader("Regulatory Oversight & Safety Compliance")

    st.caption(
        "MOT | Ministry of Transport | Demonstration"
    )

    st.info(
        "Doha fleet compliance data is synthetic. "
        "Waymo safety benchmarks are real published data "
        "and are presented separately."
    )

    # ==============================================
    # REGULATORY FILTERS
    # ==============================================

    from simulation_engine import SimulationEngine
    import time
    if "live_engine" not in st.session_state:
        st.session_state.live_engine = SimulationEngine()
        st.session_state.live_last_step = time.monotonic()
    engine = st.session_state.live_engine
    fleet = engine.get_snapshot()
    st.caption(f"Shared simulation snapshot | Tick {engine.tick} | {engine.elapsed_seconds} simulated seconds. Movement updates only on Live Simulation; this view does not advance time.")

    selected_zones = st.multiselect(
        "Operating Zones",
        options=sorted(fleet["zone"].unique()),
        default=sorted(fleet["zone"].unique()),
        key="regulator_zones"
    )

    reg = fleet[
        fleet["zone"].isin(selected_zones)
    ].copy()

    if reg.empty:
        st.warning("Please select at least one operating zone.")
        st.stop()

    geo = calculate_geographic_metrics(reg)
    reg = geo["fleet"].copy()
    st.subheader("Geographic ODD Compliance")
    st.caption("SYNTHETIC | Selected operating zones; not official MOT authorizations.")
    for col, label, value in zip(st.columns(4),
        ["Geographic Compliance", "Inside ODD", "Outside ODD", "Assessment Coverage"],
        [f'{geo["compliance_rate"]:.1f}%' if geo["compliance_rate"] is not None else "N/A",
         geo["inside"], geo["outside"],
         f'{geo["coverage_rate"]:.1f}%' if geo["coverage_rate"] is not None else "N/A"]):
        col.metric(label, value)
    st.caption(f'Unknown geographic assessments: {geo["unknown"]}. Compliance denominator: all selected vehicles.')
    if geo["outside"]:
        st.error(f'{geo["outside"]} vehicle(s) outside assigned boundaries. Review before return to service.')
    if geo["unknown"]:
        st.warning("Verify missing geographic assessments before making compliance decisions.")
    st.dataframe(calculate_zone_metrics(reg), hide_index=True, width="stretch")
    exceptions = reg.loc[reg["geographic_odd"].ne("Inside")]
    with st.expander("Geographic Exceptions", expanded=not exceptions.empty):
        if exceptions.empty:
            st.info("No geographic exceptions in selected zones.")
        else:
            st.dataframe(exceptions[["vehicle_id", "zone", "status", "latitude", "longitude", "geographic_odd", "risk_level"]], hide_index=True, width="stretch")
    history = engine.get_event_history()
    with st.expander("Geographic Violation History"):
        if {"scenario", "zone"}.issubset(history.columns):
            events = history.loc[history["scenario"].eq("Geographic ODD Violation") & history["zone"].isin(selected_zones)]
        else:
            events = pd.DataFrame()
        st.metric("Injected Geographic Violation Events", len(events))
        if not events.empty:
            st.dataframe(events, hide_index=True, width="stretch")
        st.caption("Manual scenario injections since reset; not a complete log of automatically detected breaches.")
    st.divider()

    # ==============================================
    # COMPLIANCE CALCULATIONS
    # ==============================================

    total = len(reg)

    compliant = (
        reg["odd_compliance"] == "Compliant"
    ).sum()

    violations = (
        reg["odd_compliance"] == "Violation"
    ).sum()

    unknown_odd = total - compliant - violations
    compliance_rate = compliant / total * 100

    incident_mask = (
        ~reg["incident_status"]
        .fillna("None")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["none", "", "nan"])
    )

    incident_vehicles = reg[incident_mask].copy()

    out_of_service = (
        reg["status"] == "Out of Service"
    ).sum()

    # ==============================================
    # RISK ENGINE CALCULATIONS
    # ==============================================

    risk_levels = [
        "Low", "Medium", "High", "Critical", "Unknown"
    ]

    risk_counts = (
        reg["risk_level"]
        .fillna("Unknown")
        .value_counts()
        .reindex(risk_levels, fill_value=0)
    )

    low_risk = int(risk_counts["Low"])
    medium_risk = int(risk_counts["Medium"])
    high_risk = int(risk_counts["High"])
    critical_risk = int(risk_counts["Critical"])
    unknown_risk = int(risk_counts["Unknown"])

    priority_vehicles = reg[
        reg["risk_level"].isin(["High", "Critical"])
    ].copy()

    priority_risk_rate = (
        len(priority_vehicles) / total * 100
    )

    # ==============================================
    # REGULATORY KPIs
    # ==============================================

    st.markdown("### Fleet Compliance Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Monitored Vehicles", total)

    c2.metric(
        "Partial ODD Compliance",
        f"{compliance_rate:.1f}%"
    )

    c3.metric(
        "ODD Exceptions",
        int(violations)
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Vehicles with Incidents",
        len(incident_vehicles)
    )

    c2.metric(
        "Out of Service",
        int(out_of_service)
    )

    c3.metric(
        "Operating Zones",
        reg["zone"].nunique()
    )

    st.caption(f"Unknown ODD assessments: {unknown_odd}. Compliance percentage uses all monitored vehicles.")
    st.caption(
        "ODD compliance currently covers speed, "
        "weather, road type and geographic boundary checks. Operating hours are not evaluated."
    )

    # ==============================================
    # REGULATORY RISK OVERVIEW
    # ==============================================

    st.divider()

    st.markdown("### Fleet Risk Overview")

    st.caption(
        "Rule-based risk assessment | Synthetic fleet data"
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Low Risk", low_risk)
    c2.metric("Medium Risk", medium_risk)
    c3.metric("High Risk", high_risk)
    c4.metric("Critical Risk", critical_risk)
    c5.metric("Unknown Risk", unknown_risk)

    c1, c2 = st.columns(2)

    c1.metric(
        "Priority Risk Vehicles",
        len(priority_vehicles)
    )

    c2.metric(
        "Priority Risk Rate",
        f"{priority_risk_rate:.1f}%"
    )

    if critical_risk > 0:
        st.error(
            f"{critical_risk} critical-risk vehicles "
            "require immediate review."
        )

    if high_risk > 0:
        st.warning(
            f"{high_risk} high-risk vehicles "
            "require priority review."
        )

    if unknown_risk > 0:
        st.warning(
            f"{unknown_risk} vehicles have unknown "
            "risk assessments."
        )

    if high_risk == 0 and critical_risk == 0 and unknown_risk == 0:
        st.success(
            "No high or critical risks detected "
            "by the current rules."
        )

    st.caption(
        "Risk levels are generated by a rule-based "
        "decision support engine. They do not represent "
        "validated accident probabilities or official "
        "regulatory decisions."
    )

    # ==============================================
    # AUTOMATED ALERTS
    # ==============================================

    st.divider()
    st.subheader("Safety & Compliance Alerts")
    if unknown_odd:
        st.warning(f"{unknown_odd} vehicles have unknown or unclassified ODD assessment.")

    if violations > 0:
        st.error(
            f"{violations} vehicles require ODD review."
        )
    elif not unknown_odd:
        st.success(
            "No ODD exceptions detected by the current checks."
        )

    if len(incident_vehicles) > 0:
        st.warning(
            f"{len(incident_vehicles)} vehicles have "
            "reported simulated incidents."
        )
    else:
        st.success("No simulated incidents reported.")

    low_battery = reg[
        (reg["battery_level"] < 20)
        & (reg["status"].isin(["In Service", "Available", "Heading to Pickup"]))
    ]

    if not low_battery.empty:
        st.warning(
            f"{len(low_battery)} operational vehicles "
            "have battery levels below 20%."
        )

    risk_summary = risk_counts.rename_axis("Risk Level").reset_index(name="Vehicles")
    zone_risk = (
        reg.groupby(["zone", "risk_level"]).size()
        .unstack(fill_value=0).reindex(columns=RISK_LEVELS, fill_value=0)
    )
    zone_pct = zone_risk.div(zone_risk.sum(axis=1), axis=0).mul(100)
    zone_plot = zone_pct.rename_axis("Operating Zone").reset_index().melt(
        id_vars="Operating Zone", var_name="Risk Level", value_name="Share (%)"
    )
    zone_plot["Vehicles"] = zone_risk.to_numpy().T.flatten()
    left, right = st.columns(2)
    with left:
        st.plotly_chart(style_chart(px.bar(
            risk_summary, x="Risk Level", y="Vehicles", color="Risk Level",
            color_discrete_map=RISK_COLORS, category_orders={"Risk Level": RISK_LEVELS},
            title="Risk Distribution"
        )), width="stretch", theme=None, key="mot_risk_distribution")
    with right:
        st.plotly_chart(style_chart(px.bar(
            zone_plot, x="Operating Zone", y="Share (%)", color="Risk Level",
            color_discrete_map=RISK_COLORS, category_orders={"Risk Level": RISK_LEVELS},
            hover_data=["Vehicles"], barmode="stack", title="Risk by Operating Zone"
        )), width="stretch", theme=None, key="mot_zone_risk")
    st.caption("Zone percentages use the number of monitored vehicles in each selected zone.")

    # ==============================================
    # COMPLIANCE VISUALIZATIONS
    # ==============================================

    st.divider()

    left, right = st.columns(2)

    compliance_summary = (
        reg["odd_compliance"]
        .value_counts()
        .rename_axis("Compliance")
        .reset_index(name="Vehicles")
    )

    with left:

        fig_compliance = px.pie(
            compliance_summary,
            names="Compliance",
            values="Vehicles",
            hole=0.65,
            color="Compliance",
            color_discrete_map=COMPLIANCE_COLORS,
            title="Partial ODD Compliance Distribution"
        )

        st.plotly_chart(
            style_chart(fig_compliance),
            width="stretch", theme=None
        )

    zone_compliance = (
        reg.assign(
            is_compliant=(
                reg["odd_compliance"] == "Compliant"
            ).astype(int)
        )
        .groupby("zone")
        .agg(
            vehicles=("vehicle_id", "count"),
            compliant=("is_compliant", "sum")
        )
        .reset_index()
    )

    zone_compliance["compliance_rate"] = (
        zone_compliance["compliant"]
        / zone_compliance["vehicles"]
        * 100
    )

    with right:

        fig_zone = px.bar(
            zone_compliance,
            x="zone",
            y="compliance_rate",
            color_discrete_sequence=["#22c55e"],
            title="ODD Compliance by Operating Zone",
            labels={
                "zone": "Operating Zone",
                "compliance_rate": "Compliance (%)"
            }
        )

        fig_zone.update_yaxes(range=[0, 105])

        st.plotly_chart(
            style_chart(fig_zone),
            width="stretch", theme=None
        )

    # ==============================================
    # INCIDENT REGISTER
    # ==============================================

    st.divider()
    st.subheader("Incident Register")

    if not incident_vehicles.empty:

        st.dataframe(
            incident_vehicles[
                [
                    "vehicle_id",
                    "zone",
                    "status",
                    "incident_status",
                    "odd_compliance",
                    "battery_level",
                    "speed_kmh"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

        fig_incidents = px.scatter_map(
            incident_vehicles,
            lat="latitude",
            lon="longitude",
            color="incident_status",
            hover_name="vehicle_id",
            hover_data=["zone", "status"],
            zoom=10,
            center={"lat": 25.34, "lon": 51.51},
            height=450,
            map_style="carto-positron",
            title="Current Positions of Vehicles with Incidents"
        )

        fig_incidents.update_traces(
            marker={"size": 16}
        )

        st.plotly_chart(
            style_chart(fig_incidents),
            width="stretch", theme=None
        )

        st.caption(
            "Markers show simulated vehicle positions, "
            "not verified incident locations."
        )

    else:
        st.info("No simulated incidents to display.")

    # ==============================================
    # VEHICLES REQUIRING REVIEW
    # ==============================================

    st.divider()
    st.subheader("Regulatory Review Queue")

    review = reg[
        (reg["odd_compliance"] != "Compliant")
        | incident_mask
        | reg["geographic_odd"].ne("Inside")
        | reg["risk_level"].isin(["Medium", "High", "Critical", "Unknown"])
        | reg["vehicle_id"].isin(low_battery["vehicle_id"])
    ].copy()

    if not review.empty:
        action_rules = {
            "Technical Fault": "Request technical inspection",
            "Sensor Failure": "Request immediate technical review",
            "Speed Violation": "Review speed restriction breach",
            "Weather Violation": "Review weather restrictions before service",
            "Road Type Violation": "Review permitted road types",
            "Critical Battery": "Request urgent charging and service review",
            "Low Battery": "Schedule charging",
        }

        def recommended_actions(row):
            reasons = str(row["risk_reasons"]).split(";")
            actions = [action_rules[r.strip()] for r in reasons if r.strip() in action_rules]
            if row["geographic_odd"] == "Outside":
                actions.append("Review geographic boundary breach before return to service")
            elif row["geographic_odd"] != "Inside":
                actions.append("Verify vehicle location and assigned boundary")
            if row["odd_compliance"] != "Compliant":
                actions.append("Request ODD review")
            if row["risk_level"] == "Unknown":
                actions.append("Verify missing or unclassified risk data")
            if row["vehicle_id"] in low_battery_ids:
                actions.append("Review charging needs")
            if row["vehicle_id"] in incident_ids:
                actions.append("Review reported incident")
            return "; ".join(dict.fromkeys(actions)) or "Request manual review"

        low_battery_ids = set(low_battery["vehicle_id"])
        incident_ids = set(incident_vehicles["vehicle_id"])
        review["recommended_action"] = review.apply(recommended_actions, axis=1)
        review["priority_order"] = review["risk_level"].map(
            {"Critical": 0, "High": 1, "Unknown": 2, "Medium": 3, "Low": 4}
        )
        review = review.sort_values(["priority_order", "vehicle_id"])
        st.caption("Illustrative review suggestions, not automated vehicle commands or official MOT decisions.")

        st.dataframe(
            review[
                [
                    "vehicle_id",
                    "zone",
                    "status",
                    "speed_kmh",
                    "max_speed_kmh",
                    "weather_condition",
                    "allowed_weather",
                    "risk_level",
                    "risk_reasons",
                    "odd_compliance",
                    "incident_status",
                    "geographic_odd",
                    "recommended_action"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

    else:
        st.success(
            "No vehicles flagged for regulatory review."
        )

    event_map_panel(history, selected_zones, "mot_events")

    # ==============================================
    # EXTERNAL SAFETY BENCHMARK
    # ==============================================

    st.divider()
    st.subheader("External Safety Reference")

    st.caption(
        "REAL DATA | Waymo Safety Impact Data Hub | "
        "September 2020 - June 2026"
    )

    benchmark_types = [
        "Any-injury-reported",
        "Police-reported",
        "Any Airbag Deployment",
        "Suspected Serious Injury+",
        "Any Fatal (Dynamic)"
    ]

    safety_reference = overall[
        overall["Benchmark Comparison"].isin(
            benchmark_types
        )
    ].copy()

    safety_reference["Reduction (%)"] = (
        1 - safety_reference["Waymo Rate Ratio"]
    ) * 100

    st.dataframe(
        safety_reference[
            [
                "Outcome",
                "Waymo IPMM",
                "Benchmark IPMM",
                "Reduction (%)"
            ]
        ].round(3),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "IPMM: Incidents per million miles. "
        "These published US safety benchmarks are not "
        "Doha safety rates or Qatar regulatory thresholds."
    )

    # ==============================================
    # EXPORT
    # ==============================================

    st.divider()

    st.download_button(
        label="Download Regulatory Monitoring Report",
        data=reg.to_csv(index=False),
        file_name="mot_monitoring_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Demonstration only. This dashboard does not "
        "certify regulatory compliance or vehicle safety."
    )

    with st.expander("Published local test conditions and routes"):
        st.subheader("Published Local Test Conditions")
        st.caption("REAL LOCAL PUBLIC DATA | Reported conditions, not a complete regulatory ODD specification")
        st.dataframe(conditions.loc[conditions["data_type"].eq("Real Public"), ["category", "parameter", "value", "unit", "phase", "source_id"]], hide_index=True, use_container_width=True)
        routes_panel()
# ============================================================
# DEMAND FORECASTING
# ============================================================

elif page == "Demand Forecasting":

    render_demand_forecasting_page()

elif page == "Fleet Rebalancing":

    render_fleet_rebalancing_page()
    
elif page == "Scenario Analysis":
    render_scenario_analysis_page()

elif page == "Data Sources & Methodology":

    st.markdown(
        '<div class="page-intro">'
        '<h2>Data Sources &amp; Methodology</h2>'
        '<p>Explore evidence provenance, analytical methods, '
        'research validation, KPI definitions and limitations.</p>'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Public local pilot announcements, external safety evidence, "
        "Qatar contextual data and synthetic research datasets "
        "are kept separate. This platform is a research prototype, "
        "not a safety certification or live vehicle control system."
    )

    sources_tab, sim_tab, kpi_tab, limits_tab = st.tabs([
        "Data Sources",
        "Simulation & ODD",
        "KPI Dictionary",
        "Validation & Limitations"
    ])

    # ==========================================================
    # TAB 1 — DATA SOURCES
    # ==========================================================

    with sources_tab:

        render_data_provenance()

        st.divider()

        st.subheader("Evidence and provenance")

        st.caption(
            "Additional source-specific context and documented "
            "publication and access dates."
        )

        for src in sources_doc["sources"]:

            with st.expander(
                f'{src["source_id"]} | {src["title"]}'
            ):

                st.write(
                    src["organization"],
                    "|",
                    src["data_type"]
                )

                if src.get("publication_date"):
                    st.caption(
                        f'Published: {src["publication_date"]}'
                    )

                if src.get("access_date"):
                    st.caption(
                        f'Accessed: {src["access_date"]}'
                    )

                if src.get("used_for"):

                    st.markdown("**Used for**")

                    for item in src["used_for"]:
                        st.markdown(f"- {item}")

                st.caption(
                    "Source references, licensing and limitations "
                    "are available in the Source Registry above."
                )

        st.markdown("""
### External safety evidence

- **NHTSA Standing General Order:** ADS reports are filtered and
  deduplicated by report ID, retaining the latest version.
  Processed and accessed on 2026-12-03.
  Report counts are not exposure-adjusted rates.
  Reporting requirements changed in June 2025.

- **Waymo Safety Impact Data Hub:** Published crash rates and
  human benchmarks covering September 2020–June 2026.
  Accessed on 2026-12-03.
  Overall exposure is taken from the published aggregate rather
  than summing overlapping groups.
  These results are not a Qatar safety benchmark.

### External geographic evidence

- **OpenStreetMap and OSRM:** Road geometry is used for hypothetical
  service and pickup routes. Routes were retrieved on 2026-12-03.
  Routing does not establish autonomous driving authorization.

- **Qatar contextual geography:** OpenStreetMap objects provide
  spatial context within five synthetic operating zones.
  Object counts do not represent observed taxi demand.

### External demand reference

- **NYC Taxi Trip Records:** The 2025 raw dataset contains
  12 monthly files that passed technical validation.
  These records represent an external mobility dataset,
  not observed Qatar taxi demand.

### Why Doha?

Public pilot announcements provide local deployment context.
International datasets provide external safety and mobility evidence
where local vehicle-level records are unavailable.

Qatar contextual datasets describe geographic, environmental
and calendar-related conditions.

The synthetic fleet and demand scenarios are illustrative
research inputs, not actual Mowasalat operational records
or validated estimates of local market demand.
""")

        st.divider()

        st.subheader("Pilot metrics — source register")

        st.caption(
            "Pilot indicators and their recorded provenance. "
            "Public evidence must be distinguished from "
            "synthetic operational assumptions."
        )

        st.dataframe(
            pilot.reset_index(),
            hide_index=True,
            width="stretch"
        )

    # ==========================================================
    # TAB 2 — SIMULATION, ODD & ANALYTICAL METHODS
    # ==========================================================

    with sim_tab:

        st.markdown("""
### Reproducible fleet generation

`generate_fleet.py` uses NumPy seed 42 to generate 50 vehicles
across five synthetic operating zones:

- West Bay: 12 vehicles
- The Pearl: 10 vehicles
- Lusail: 10 vehicles
- Msheireb: 10 vehicles
- Education City: 8 vehicles

Initial status counts are 26 in service, 12 available,
6 charging, 4 maintenance and 2 out of service.

Battery, speed and passenger ranges depend on vehicle status.

Illustrative daily trips, distance and revenue are generated
separately from live dispatch totals.

Static coordinates use random offsets of ±0.003 degrees
around zone centers.

### Road-based simulation and dispatch

The live engine initializes positions on cached OSRM routes:
20 service routes and 20 pickup connections.

Movement follows cumulative route distances in five-second
simulation ticks.

Playback changes simulated time per refresh, not speed limits.

Battery consumption is modeled at 0.30 percentage points/km
and charging at 0.02 percentage points/second.

These are illustrative assumptions, not calibrated vehicle
specifications.

Eligible vehicles that finish a service route may receive
another assignment after a 15-second wait, subject to:

- Battery level of at least 25%
- Risk assessment
- Partial ODD assessment
- Route continuity checks

Pickup and passenger service are separate phases.

Nominal pickup and service speeds are 25 and 35 km/h,
respectively.

The simulated fare is QAR 10 plus QAR 2 per service km.

The live simulation uses predefined connections rather than
real customer demand or globally optimized fleet assignment.

### Geographic ODD and risk assessment

Five synthetic rectangular boundaries are derived from
route extents with a buffer.

Geographic assessment is classified as Inside, Outside
or Unknown.

These are not official approved operating boundaries.

Partial ODD checks include geography, speed, weather
and road type.

Operating hours are displayed but not enforced.

The configuration table documents assumptions rather than
controlling the engine directly.

The rule-based risk engine flags speed, weather, road and
geographic violations, technical faults and battery or
sensor issues.

Moving vehicles below 20% battery receive a low-battery flag;
below 10% is critical.

Risk categories support review prioritization, not calibrated
crash probability.

A manually injected geographic violation relocates the vehicle
outside its boundary and stops it in the simulation.

### Event provenance and session state

Manual scenario events retain their recorded coordinates
independently of later vehicle movement.

The event map is not a complete automatic incident log.

Live Simulation and Regulator / MOT share a session snapshot;
other fleet pages use the static generated snapshot.

Time advances only on the live page while running.

Reset clears simulated history.
""")

        st.subheader(
            "Simulation configuration — documented assumptions"
        )

        st.dataframe(
            conditions.loc[
                conditions["data_type"].eq("Synthetic")
            ],
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Operating hours are descriptive only. "
            "The configuration CSV is documentation, "
            "not a runtime rules file."
        )

        st.divider()

        # ------------------------------------------------------
        # ALGORITHMIC ARCHITECTURE
        # ------------------------------------------------------

        st.subheader(
            "Algorithmic Architecture & Analytical Methods"
        )

        st.write(
            "The platform combines deterministic safety rules, "
            "geospatial analysis, operational simulation, "
            "statistical benchmarking, machine learning, "
            "capacity allocation and sensitivity analysis."
        )

        architecture_rows = [

            # Safety and regulation

            (
                "Safety & Regulation",
                "Rule-Based Classification",
                "Vehicle risk and partial ODD assessment"
            ),
            (
                "Safety & Regulation",
                "Maximum-Severity Aggregation",
                "Highest detected risk classification"
            ),
            (
                "Safety & Regulation",
                "Priority-Based Sorting",
                "Regulatory exception prioritization"
            ),

            # Geographic methods

            (
                "Geospatial Analysis",
                "Buffered Bounding Rectangle",
                "Synthetic operating geofence generation"
            ),
            (
                "Geospatial Analysis",
                "Rectangular Geofencing",
                "Geographic compliance assessment"
            ),
            (
                "Geospatial Analysis",
                "Haversine Formula",
                "Geographic distance and route connection checks"
            ),
            (
                "Geospatial Analysis",
                "OSRM Road Routing",
                "Road-based service and pickup routes"
            ),

            # Operational simulation

            (
                "Operational Simulation",
                "Cumulative-Distance Positioning",
                "Vehicle movement along cached routes"
            ),
            (
                "Operational Simulation",
                "Discrete-Time Simulation",
                "Five-second operational updates"
            ),
            (
                "Operational Simulation",
                "Rule-Based Dispatch",
                "Vehicle eligibility and trip assignment"
            ),
            (
                "Operational Simulation",
                "Seeded Random Generation",
                "Reproducible synthetic fleet generation"
            ),

            # Safety benchmarking

            (
                "Safety Benchmarking",
                "Latest-Version Deduplication",
                "NHTSA ADS report preprocessing"
            ),
            (
                "Safety Benchmarking",
                "Exposure-Normalized Benchmarking",
                "Mileage-based external safety rate comparison"
            ),

            # Demand forecasting

            (
                "Demand Forecasting",
                "Chronological Data Splitting",
                "Time-ordered training, validation and test sets"
            ),
            (
                "Demand Forecasting",
                "CatBoost Gradient Boosting",
                "Selected synthetic zone-level demand models"
            ),
            (
                "Demand Forecasting",
                "Multi-Horizon Forecasting",
                "Separate 1, 6 and 24-hour prediction horizons"
            ),
            (
                "Demand Forecasting",
                "Historical and Seasonal Baselines",
                "Reference performance for model evaluation"
            ),
            (
                "Demand Forecasting",
                "Validation-Based Model Selection",
                "Candidate selection without test-set tuning"
            ),
            (
                "Demand Forecasting",
                "SHAP Explainability",
                "Model feature contribution analysis"
            ),

            # Fleet rebalancing

            (
                "Fleet Rebalancing",
                "Greedy Capacity Allocation",
                "Forecast-guided allocation of eligible vehicles"
            ),
            (
                "Fleet Rebalancing",
                "Constrained Virtual Reassignment",
                "Allocation with fleet, zone-floor and move limits"
            ),
            (
                "Fleet Rebalancing",
                "Retrospective Policy Replay",
                "Static, historical and predictive policy comparison"
            ),

            # Scenario analysis

            (
                "Scenario Analysis",
                "Parameter Sensitivity Analysis",
                "Fleet size, demand, capacity and move-limit scenarios"
            ),
            (
                "Scenario Analysis",
                "Gaussian Multiplicative Noise",
                "Illustrative forecast robustness stress testing"
            ),
            (
                "Scenario Analysis",
                "Fleet-Demand Interaction Analysis",
                "Joint hypothetical supply and demand scenarios"
            ),

            # Research validation

            (
                "Research Validation",
                "SHA-256 Artifact Verification",
                "Integrity checks for recorded research artifacts"
            ),
            (
                "Research Validation",
                "Schema and Consistency Validation",
                "Structural checks and research output reconciliation"
            )
        ]

        architecture_df = pd.DataFrame(
            architecture_rows,
            columns=[
                "Research Domain",
                "Algorithm / Method",
                "Application"
            ]
        )

        st.dataframe(
            architecture_df,
            hide_index=True,
            width="stretch"
        )

        st.info(
            "Deterministic safety rules support transparency "
            "and reproducibility. The risk engine uses the "
            "highest detected severity rather than averaging risks. "
            "Machine learning models estimate synthetic demand "
            "within retrospective research scenarios. "
            "Fleet rebalancing evaluates potential coverage "
            "under illustrative capacity and movement assumptions. "
            "The platform does not predict crash probabilities "
            "or claim globally optimal dispatch decisions."
        )

    # ==========================================================
    # TAB 3 — KPI DICTIONARY
    # ==========================================================

    with kpi_tab:

        st.subheader(
            "Operational and safety KPI definitions"
        )

        rows = [
            (
                "Fleet availability",
                "(In Service + Available) / selected fleet × 100",
                "Operator: snapshot readiness"
            ),
            (
                "Active service rate",
                "In Service / selected fleet × 100",
                "Operator: snapshot service activity"
            ),
            (
                "Revenue per trip",
                "Generated static revenue / static completed trips",
                "Operator: illustrative yield"
            ),
            (
                "Trips per vehicle",
                "Static completed trips / selected vehicles",
                "Operator: illustrative productivity"
            ),
            (
                "Active fleet share",
                "(In Service + Heading to Pickup) / live fleet × 100",
                "Operator: current activity, not time utilization"
            ),
            (
                "Average pickup time",
                "Mean assignment-to-pickup duration for completed dispatched jobs",
                "Operator: pickup performance, not customer request wait"
            ),
            (
                "Deadheading share",
                "Pickup distance / (pickup + service distance) × 100",
                "Operator: modeled empty movement"
            ),
            (
                "Live revenue",
                "Sum of fares for completed newly dispatched jobs",
                "Operator: simulated revenue since reset"
            ),
            (
                "Geographic compliance",
                "Inside / all selected vehicles × 100",
                "MOT: boundary adherence; unknown not compliant"
            ),
            (
                "Assessment coverage",
                "(Inside + Outside) / all selected vehicles × 100",
                "MOT: location assessment completeness"
            ),
            (
                "Partial ODD compliance",
                "Compliant / all monitored vehicles × 100",
                "MOT: selected rule adherence"
            ),
            (
                "Priority risk rate",
                "(High + Critical) / monitored vehicles × 100",
                "MOT: review workload"
            ),
            (
                "Recorded events",
                "Count of manual scenario injections since reset",
                "MOT: event review, not crash frequency"
            ),
            (
                "IPMM",
                "Incidents / exposure miles × 1,000,000",
                "MOT: published external exposure-adjusted safety evidence"
            ),
            (
                "Rate ratio / reduction",
                "Waymo rate / human benchmark rate; (1 − ratio) × 100",
                "MOT: published comparative context"
            )
        ]

        st.dataframe(
            pd.DataFrame(
                rows,
                columns=[
                    "Metric",
                    "Definition",
                    "Decision purpose"
                ]
            ),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "Live trip and revenue totals exclude initial "
            "in-service journeys. Distance includes initial "
            "service movement. Undefined live ratios "
            "are shown as N/A."
        )

        st.divider()

        render_research_kpis()

    # ==========================================================
    # TAB 4 — VALIDATION & LIMITATIONS
    # ==========================================================

    with limits_tab:

        render_research_validation()

        st.divider()

        render_research_transparency()

        st.divider()

        st.subheader(
            "Historical simulation validation evidence"
        )

        st.markdown("""
- 89 automated tests passed in the local regression on
  2026-12-04, as reported by the project author:
  risk (15), dispatch (22), geofence (4),
  geographic scenarios (6), route (10), simulation (22)
  and geographic metrics (10).

- Nine manual event-map checks passed as reported by the
  project author. All 47 local data validation checks
  also passed.

- A fresh Python virtual environment successfully installed
  all 35 pinned packages and started Streamlit.
  Two deprecation warnings were observed.

- Full fresh-environment browser verification is not
  separately documented.

- Tests cover route continuity, reproducibility,
  snapshot isolation, risk classification, geographic
  exceptions, reset and KPI consistency.
""")

        st.caption(
            "These are historical validation results for the "
            "simulation components, not a completed regression "
            "test of the entire integrated research dashboard."
        )

        st.code(
            'python -m unittest discover -s . -p "test_*.py" -v',
            language="powershell"
        )

        st.code(
            "python validate_mowasalat_data.py",
            language="powershell"
        )

        st.divider()

        st.subheader(
            "Operational limitations and interpretation"
        )

        st.markdown("""
- No live Mowasalat telemetry, individual local trip records,
  actual local crash exposure or complete official ODD
  specification is available in the project datasets.

- NHTSA report counts cannot establish comparative operator
  safety or fault. The processed records do not provide
  verified point coordinates for a crash map;
  no coordinates are invented.

- Waymo benchmarks cannot be directly transferred to Doha.
  Different environments, reporting rules and exposure
  definitions affect comparisons.

- Synthetic boundaries can include non-drivable areas.
  Road routing and geographic checks do not establish
  road legality or full ODD compliance.

- Operating hours, real traffic, sensor perception,
  passenger demand and remote assistance workflows
  are not fully modeled.

- Initial available vehicles are not independently
  assigned customer requests in the live simulation.

- Scenario history is session-local, resettable and not
  an audit-grade persistent log.

- No real vehicle commands are issued.

- Internet access may be needed for map tiles and frontend
  CDN assets. Cached routes support simulation without
  requesting new routes each tick.

- Passing software tests verifies selected software
  behaviors, not real-world autonomous vehicle safety
  or deployment readiness.
""")

        st.warning(
            "Technical validation and artifact integrity checks "
            "do not replace independent source verification, "
            "licensing review or real-world operational validation."
        )
elif page == "Live Simulation":
    st.markdown('<div class="page-intro"><h2>Live Simulation</h2><p>Monitor simulated movement, dispatch activity and safety scenarios.</p></div>', unsafe_allow_html=True)
    from simulation_engine import SimulationEngine, SCENARIOS, UPDATE_INTERVAL
    import time

    st.info("SYNTHETIC DATA | Hypothetical Doha fleet. Not live Mowasalat telemetry.")
    if "live_engine" not in st.session_state:
        st.session_state.live_engine = SimulationEngine()
        st.session_state.live_last_step = time.monotonic()
    engine = st.session_state.live_engine

    @st.fragment(run_every=UPDATE_INTERVAL)
    def live_panel():
        now = time.monotonic()
        if engine.running and now - st.session_state.live_last_step >= UPDATE_INTERVAL:
            for _ in range(int(st.session_state.get("live_speed", 1))):
                engine.step()
            st.session_state.live_last_step = now

        st.caption("Running" if engine.running else "Paused")
        st.subheader("Scenario Control")
        candidates = engine.get_snapshot()
        candidates = candidates.loc[candidates.status.eq("In Service"), "vehicle_id"].tolist()
        x, y = st.columns(2)
        vehicle = x.selectbox("In-service vehicle", candidates, key="live_target")
        scenario = y.selectbox("Scenario", SCENARIOS, key="live_scenario")
        if st.button("Apply Scenario", disabled=not candidates or scenario == "Normal Operation", key="live_apply"):
            try:
                engine.apply_scenario(scenario, vehicle)
                st.success(f"Applied {scenario} to {vehicle}.")
            except ValueError as exc:
                st.error(str(exc))
        st.caption("Scenarios persist and can accumulate. Reset restores the initial fleet. Pause stops automatic movement, not manual scenario injection.")
        snapshot = engine.get_snapshot()
        summary = engine.get_summary()
        cols = st.columns(4)
        for col, label, value in zip(cols, ["Total Fleet", "In Service", "High / Critical Risk", "Partial ODD Violations"], [summary["total_vehicles"], summary["in_service"], summary["high_risk"] + summary["critical_risk"], summary["odd_violations"]]):
            col.metric(label, value)
        cols = st.columns(4)
        for col, label, value in zip(cols, ["Average Battery", "Charging", "Simulation Tick", "Simulated Time"], [f'{summary["average_battery"]:.2f}%', summary["charging"], summary["tick"], f'{summary["elapsed_seconds"]} s']):
            col.metric(label, value)
                # ==========================================
        # GEOGRAPHIC ODD COMPLIANCE
        # ==========================================

        st.divider()

        st.subheader("Active Risk Alerts — Entire Fleet")
        alerts = engine.get_alerts()
        if alerts.empty:
            st.success("No current risk or unknown ODD flags.")
        else:
            st.warning(f"{len(alerts)} vehicles flagged for review.")
            st.dataframe(alerts[["vehicle_id","zone","status","risk_level","risk_reasons","odd_assessment"]], hide_index=True, use_container_width=True)
        st.subheader("Live Fleet Map")
        zone_col, speed_col, a, b, c = st.columns([3, 2, 1, 1, 1], vertical_alignment="bottom")
        zone = zone_col.selectbox("Operating zone", ["All zones"] + sorted(snapshot.zone.unique().tolist()), key="live_zone")
        speed = speed_col.selectbox("Simulation Speed", [1, 2, 5, 10], format_func=lambda v: f"{v}×", key="live_speed")
        def start_live():
            engine.start()
            st.session_state.live_last_step = time.monotonic()

        def pause_live():
            engine.pause()

        def reset_live():
            engine.reset()
            st.session_state.live_last_step = time.monotonic()

        a.button("Start", disabled=engine.running, key="live_start", on_click=start_live, width="stretch")
        b.button("Pause", disabled=not engine.running, key="live_pause", on_click=pause_live, width="stretch")
        c.button("Reset", key="live_reset", on_click=reset_live, width="stretch")
        st.caption(f"Playback: {speed}× | {speed * UPDATE_INTERVAL} simulated seconds per refresh. Vehicle speed limits remain unchanged.")
        view = snapshot if zone == "All zones" else snapshot[snapshot.zone.eq(zone)]
        from live_map import render_live_map
        map_events = engine.get_event_history()
        if zone != "All zones" and "zone" in map_events.columns:
            map_events = map_events.loc[map_events["zone"].eq(zone)]
        render_live_map(view, zone=zone, running=engine.running,
                        tick=engine.tick, interval=UPDATE_INTERVAL, routes=engine.routes,
                        events=map_events)
        st.caption("Synthetic road-based movement using OpenStreetMap / OSRM geometry; not official Mowasalat routes. Map filter affects map only.")
        st.subheader("Geographic ODD Compliance")

        st.caption(
            "SYNTHETIC | Entire fleet. "
            "Operating boundaries are simulated, "
            "not official MOT authorizations."
        )

        geo = calculate_geographic_metrics(snapshot)

        geo_rate = geo["compliance_rate"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Geographic Compliance",
            f"{geo_rate:.1f}%"
            if geo_rate is not None else "N/A"
        )

        c2.metric(
            "Inside ODD",
            geo["inside"]
        )

        c3.metric(
            "Outside ODD",
            geo["outside"]
        )

        c4.metric(
            "Unknown Location Status",
            geo["unknown"]
        )

        if geo_rate is not None:
            st.progress(geo_rate / 100)

        if geo["outside"] > 0:

            st.error(
                f'{geo["outside"]} vehicle(s) outside '
                "their assigned operating boundaries."
            )

        elif geo["unknown"] > 0:

            st.warning(
                "Geographic compliance cannot be "
                "confirmed for all vehicles."
            )

        elif geo["total_vehicles"] > 0:

            st.success(
                "All vehicles are within their "
                "assigned operating boundaries."
            )

        history = engine.get_event_history()

        geographic_events = 0

        if "scenario" in history.columns:

            geographic_events = int(
                history["scenario"]
                .eq("Geographic ODD Violation")
                .sum()
            )

        c1, c2 = st.columns(2)

        c1.metric(
            "Geographic Violation Events",
            geographic_events
        )

        coverage = geo["coverage_rate"]

        c2.metric(
            "Geographic Assessment Coverage",
            f"{coverage:.1f}%"
            if coverage is not None else "N/A"
        )

        with st.expander("Compliance by Operating Zone"):

            st.dataframe(
                calculate_zone_metrics(snapshot),
                hide_index=True,
                width="stretch"
            )

        with st.expander("Geographic Exceptions"):

            exceptions = geo["fleet"].loc[
                geo["fleet"]["geographic_odd"]
                .ne("Inside")
            ]

            if exceptions.empty:

                st.success(
                    "No geographic exceptions detected."
                )

            else:

                st.dataframe(
                    exceptions[
                        [
                            "vehicle_id",
                            "zone",
                            "status",
                            "latitude",
                            "longitude",
                            "geographic_odd",
                            "risk_level"
                        ]
                    ],
                    hide_index=True,
                    width="stretch"
                )

        st.caption(
            "Compliance = vehicles inside ODD / "
            "total fleet. Unknown locations are not "
            "counted as compliant. Violation events "
            "count manually injected geographic "
            "scenarios since simulation reset."
        )

        st.divider()
        st.subheader("Live Dispatch Performance")
        st.caption("SYNTHETIC | Entire fleet since simulation reset. Trip and revenue KPIs count newly dispatched jobs only.")
        dispatch = engine.get_dispatch_summary()
        pickup_time = dispatch["average_pickup_time_seconds"]
        for metrics in [
            [("Assigned Trips", dispatch["assigned_trips"]), ("Completed Trips", dispatch["completed_trips"]), ("Active Jobs", dispatch["active_jobs"]), ("Cancelled Trips", dispatch["cancelled_trips"])],
            [("Passengers Transported", dispatch["passengers_transported"]), ("Generated Revenue", f'{dispatch["revenue_qar"]:,.2f} QAR'), ("Average Pickup Time", "N/A" if pickup_time is None else f"{pickup_time / 60:.2f} min"), ("Waiting Vehicles", dispatch["waiting_vehicles"])],
        ]:
            for col, (label, value) in zip(st.columns(4), metrics):
                col.metric(label, value)
        pickup = dispatch["pickup_distance_km"]
        service = dispatch["service_distance_km"]
        total_distance = pickup + service
        moving = snapshot.status.isin(["Heading to Pickup", "In Service"]).sum()
        for col, (label, value) in zip(st.columns(4), [
            ("Active Fleet Share", f"{100 * moving / len(snapshot):.1f}%"),
            ("Pickup Distance", f"{pickup:.2f} km"),
            ("Service Distance", f"{service:.2f} km"),
            ("Deadheading Share", f"{100 * pickup / total_distance:.1f}%" if total_distance else "N/A")
        ]):
            col.metric(label, value)
        st.caption("Active fleet share is a snapshot, not time-based utilization. Distance includes initial in-service journeys; pickup share excludes other non-service movement not modeled here.")
        left, right = st.columns(2)
        status_counts = snapshot.status.value_counts().rename_axis("Status").reset_index(name="Vehicles")
        with left:
            st.plotly_chart(style_chart(px.pie(status_counts, names="Status", values="Vehicles", hole=.55, color="Status", color_discrete_map=STATUS_COLORS, title="Live Fleet Status")), key="live_dispatch_status", width="stretch", theme=None)
        with right:
            distances = pd.DataFrame({"Trip phase": ["Pickup", "Passenger service"], "Distance (km)": [pickup, service]})
            st.plotly_chart(style_chart(px.bar(distances, x="Trip phase", y="Distance (km)", color="Trip phase", color_discrete_map={"Pickup":"#818CF8", "Passenger service":"#14B8A6"}, title="Distance by Trip Phase").update_yaxes(rangemode="tozero")), key="live_dispatch_distance", width="stretch", theme=None)
        st.subheader("Active Trip Monitor")
        jobs = pd.DataFrame(list(engine.dispatch.active_jobs.values()))
        if jobs.empty:
            st.info("No newly dispatched jobs yet.")
        else:
            st.dataframe(jobs, hide_index=True, use_container_width=True)
        st.caption("Initial in-service journeys are not newly dispatched jobs. Map zone selection does not filter these KPIs.")
        st.subheader("Vehicle Details")
        selected = st.selectbox("Inspect vehicle", snapshot.vehicle_id.tolist(), key="live_inspect")
        row = snapshot.loc[snapshot.vehicle_id.eq(selected)].iloc[0]
        a,b,c,d = st.columns(4)
        a.metric("Risk", row.risk_level)
        b.metric("Partial ODD", row.odd_assessment)
        c.metric("Speed", f"{row.speed_kmh:.2f} km/h")
        d.metric("Battery", f"{row.battery_level:.2f}%")
        st.write(f"**{row.status}** | {row.zone} | {row.weather_condition} | {row.road_type}")
        st.write("Risk reasons:", row.risk_reasons)
        st.subheader("Scenario Event History")
        history = engine.get_event_history()
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.download_button("Export Scenario History", history.to_csv(index=False), "simulation_events.csv", "text/csv", key="live_export")
        st.caption("History records manual scenario injections only. "
            "Risk rules are illustrative. Partial ODD checks "
            "cover speed, weather, road type and geographic "
            "boundaries. Operating hours are not yet evaluated. "
            "No real vehicle commands are issued.")
    live_panel()
    st.caption("Automatic updates occur while this page is open. Regulator / MOT reads the last simulation snapshot; other fleet pages retain their original static snapshots. No catch-up simulation is performed while away.")