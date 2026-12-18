
import pandas as pd
import streamlit as st

from .research_data import (
    ROOT,
    read_json,
    require,
    load_final_test_report,
    load_rebalancing_report,
    load_sensitivity_report,
)


# ============================================================
# DATA PATHS
# ============================================================

DATA = ROOT / "data"

QATAR_REGISTRY = (
    DATA / "qatar" / "metadata" / "source_registry.json"
)

QATAR_AUDIT = (
    DATA / "qatar" / "metadata"
    / "data_quality_audit_report.json"
)

DEMAND_MANIFEST = (
    DATA / "demand" / "metadata"
    / "raw_data_manifest.json"
)

MOWASALAT_REGISTRY = (
    DATA / "mowasalat" / "sources.json"
)


# ============================================================
# SOURCE REGISTRY
# ============================================================

def load_provenance_registry():

    qatar = read_json(QATAR_REGISTRY)
    mowasalat = read_json(MOWASALAT_REGISTRY)

    rows = []

    for group, document in [
        ("Qatar Context", qatar),
        ("Mowasalat & Simulation", mowasalat),
    ]:

        for source in document["sources"]:

            synthetic = (
                source.get("data_type") == "Synthetic"
            )

            rows.append({
                "Source ID": source["source_id"],
                "Group": group,
                "Title": source["title"],
            "Publisher": (
                source.get("publisher")
                or source.get("organization")
                or source.get("provider")
                or (
                "AlAdhan"
            if source["source_id"] == "QAT-C001"
            else "Qatar University journal"
            if source["source_id"] == "QAT-T001"
            else "Not recorded"
        )
    ),
                "Data Type": source.get(
                    "data_type", "Not recorded"
                ),
                "Source Type": source.get(
                    "source_type", "Not recorded"
                ),
                "URL": (
                    source.get("url")
                    or next(iter(source.get("urls") or []), "")
                ),
                "Additional URLs": " | ".join(
                   source.get("urls") or []
),
                "License URL": source.get("license_url") or "",
                "License": source.get("license") or "Not confirmed",
                "Recorded Verification": source.get(
                    "verification_status", "Not recorded"
                ),
                "Independent Audit": (
                    "Not applicable - synthetic"
                    if synthetic else "PENDING"
                ),
                "Limitations": "; ".join(
                    source.get("limitations", [])
                ),
            })

    external_sources = [
        (
            "EXT-NHTSA",
            "NHTSA Standing General Order",
            "NHTSA",
            "Public crash reports",
            "https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting",
            "Report counts are not exposure-adjusted rates.",
        ),
        (
            "EXT-WAYMO",
            "Waymo Safety Impact Data Hub",
            "Waymo",
            "Published safety benchmarks",
            "https://waymo.com/safety/impact/",
            "External benchmark, not Qatar safety evidence.",
        ),
        (
            "EXT-NYC",
            "NYC TLC Yellow Taxi Trip Records",
            "NYC Taxi and Limousine Commission",
            "Public historical trip records",
            "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
            "New York taxi trips are not observed Doha demand.",
        ),
        (
            "EXT-OSRM",
            "Open Source Routing Machine",
            "OSRM Project",
            "External routing service",
            "https://project-osrm.org/",
            "Road routing does not establish autonomous driving authorization.",
        ),
    ]

    for source_id, title, publisher, dtype, url, limits in external_sources:

        rows.append({
            "Source ID": source_id,
            "Group": "External Evidence",
            "Title": title,
            "Publisher": publisher,
            "Data Type": dtype,
            "Source Type": "External public source",
            "URL": url,
            "Additional URLs": "",
            "License URL": "",
            "License": "Review required",
            "Recorded Verification": "Project source reference",
            "Independent Audit": "PENDING",
            "Limitations": limits,
        })

    registry = pd.DataFrame(rows)
    

    require(
        registry["Source ID"].is_unique,
        "Duplicate provenance source IDs"
    )

    require(
        not registry.isna().any().any(),
        "Missing provenance fields"
    )

    return registry


# ============================================================
# VALIDATION REPORTS
# ============================================================

def load_validation_summary():

    audit = read_json(QATAR_AUDIT)
    manifest = read_json(DEMAND_MANIFEST)

    final, verified_count = load_final_test_report()
    final["verified_artifact_count"] = verified_count
    rebalancing = load_rebalancing_report()
    sensitivity = load_sensitivity_report()

    counts = audit["counts"]

    rows = [
        {
            "Research Component": "Qatar Context",
            "Technical Status": audit["technical_status"],
            "Validation Evidence": (
                f"{counts['PASS']} passed; "
                f"{counts['WARNING']} warnings; "
                f"{counts['FAIL']} failed"
            ),
            "Source Audit": audit["source_audit_status"],
        },
        {
            "Research Component": "NYC Taxi Raw Data",
            "Technical Status": manifest["validation"],
            "Validation Evidence": (
                f"{manifest['passed_files']}/"
                f"{manifest['expected_files']} files; "
                f"{manifest['total_rows']:,} rows"
            ),
            "Source Audit": "PENDING",
        },
    ]

    for name, report in [
        ("Demand Forecasting", final),
        ("Fleet Rebalancing", rebalancing),
        ("Scenario Analysis", sensitivity),
    ]:

        rows.append({
            "Research Component": name,
            "Technical Status": report["validation_status"],
            "Validation Evidence": (
                f"{report['verified_artifact_count']} "
                "verified artifacts"
            ),
            "Source Audit": report.get(
                "source_audit_status", "PENDING"
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# DATA PROVENANCE UI
# ============================================================

def render_data_provenance():

    st.subheader("Data Source Registry")

    st.caption(
        "Central inventory of public evidence, "
        "contextual data and project-generated data."
    )

    try:
        registry = load_provenance_registry()

    except Exception as exc:
        st.error("Source registry could not be loaded.")
        st.caption(str(exc))
        return

    external = registry["Independent Audit"].eq("PENDING")

    a, b, c = st.columns(3)

    a.metric("Registered Sources", len(registry))
    b.metric("External Sources", int(external.sum()))
    c.metric("Independent Source Audit", "PENDING")

    st.warning(
        "Technical validation and recorded source "
        "verification do not establish independent "
        "source accuracy or redistribution permission."
    )

    group = st.selectbox(
        "Source Group",
        ["All Sources"] + sorted(
            registry["Group"].unique().tolist()
        ),
        key="provenance_source_group",
    )

    view = registry.copy()

    if group != "All Sources":
        view = view.loc[view["Group"].eq(group)]

    st.dataframe(
        view[[
            "Source ID",
            "Title",
            "Publisher",
            "Data Type",
            "Independent Audit",
            "URL",
        ]],
        column_config={
            "URL": st.column_config.LinkColumn(
                "Source Link",
                display_text="Open source",
            )
        },
        hide_index=True,
        width="stretch",
    )

    with st.expander("Source Details & Licensing"):

        source_id = st.selectbox(
            "Inspect Source",
            view["Source ID"].tolist(),
            key="provenance_source_id",
        )

        row = view.loc[
            view["Source ID"].eq(source_id)
        ].iloc[0]

        st.markdown(f"**{row['Title']}**")

        st.write("Publisher:", row["Publisher"])
        st.write("Source type:", row["Source Type"])
        st.write("License:", row["License"])

        st.write(
            "Recorded verification:",
            row["Recorded Verification"]
        )

        st.write(
            "Independent audit:",
            row["Independent Audit"]
        )

        st.markdown("**Limitations**")

        limitations = [
            item.strip().rstrip(".")
            for item in row["Limitations"].split(";")
            if item.strip()
        ]

        if limitations:
            for item in limitations:
                st.markdown(f"- {item}.")
        else:
            st.caption("Not recorded")

    links = []

    if row["URL"]:
        links.append(row["URL"])

    if row["Additional URLs"]:
        links.extend(
        row["Additional URLs"].split(" | ")
    )

    links = list(dict.fromkeys(links))

    if links:
        st.markdown("**Source References**")

    for index, url in enumerate(links, start=1):
        st.markdown(
            f"[Open source reference {index}]({url})"
        )
    else:
        st.caption(
        "No external source URL recorded."
    )

    if row["License URL"]:
        st.markdown(
        f"[View license terms]({row['License URL']})"
    )

    st.download_button(
        "Download Source Registry (CSV)",
        data=registry.to_csv(index=False),
        file_name="data_provenance_registry.csv",
        mime="text/csv",
        key="provenance_download",
    )


# ============================================================
# DATA QUALITY UI
# ============================================================

def render_research_validation():

    st.subheader("Research Data Quality & Validation")

    try:

        summary = load_validation_summary()
        audit = read_json(QATAR_AUDIT)

    except Exception as exc:

        st.error("Validation reports could not be loaded.")
        st.caption(str(exc))
        return

    counts = audit["counts"]

    a, b, c = st.columns(3)

    a.metric("Context Checks Passed", counts["PASS"])
    b.metric("Context Warnings", counts["WARNING"])
    c.metric("Context Failures", counts["FAIL"])

    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Artifact verification checks file integrity. "
        "It does not independently validate external "
        "source claims or real-world performance."
    )

    with st.expander("Data Quality Warnings"):

        checks = pd.DataFrame(audit["checks"])

        warnings = checks.loc[
            checks["status"].eq("WARNING")
        ]

        st.dataframe(
            warnings,
            hide_index=True,
            width="stretch",
        )

    st.warning(
        "Independent source review and publication "
        "readiness remain unresolved."
    )


# ============================================================
# RESEARCH TRANSPARENCY
# ============================================================

def render_research_transparency():

    st.subheader("Research Transparency")

    rows = [
        (
            "Mowasalat Pilot",
            "Published local evidence",
            "Deployment context, not live telemetry",
        ),
        (
            "NHTSA & Waymo",
            "External empirical evidence",
            "Safety context, not Doha safety rates",
        ),
        (
            "NYC Taxi",
            "External historical trip data",
            "Not observed Qatar passenger demand",
        ),
        (
            "Qatar Context",
            "External contextual data",
            "Temporal, environmental and spatial context",
        ),
        (
            "Robotaxi Fleet",
            "Synthetic data",
            "Hypothetical vehicle inventory and simulation",
        ),
        (
            "Qatar Demand",
            "Synthetic data",
            "Illustrative demand generation",
        ),
        (
            "Demand Forecasting",
            "Synthetic research output",
            "Retrospective model evaluation",
        ),
        (
            "Fleet Rebalancing",
            "Synthetic research output",
            "Offline capacity allocation replay",
        ),
        (
            "Scenario Analysis",
            "Synthetic research output",
            "Precomputed sensitivity experiments",
        ),
    ]

    st.dataframe(
        pd.DataFrame(
            rows,
            columns=[
                "Component",
                "Evidence Type",
                "Interpretation",
            ],
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("""
### Research assumptions and limitations

- No actual Doha passenger-demand records or live
  Mowasalat telemetry are used in the forecasting
  and allocation experiments.
- Synthetic demand is not an estimate of actual
  Mowasalat market demand.
- Calendar Static and Weather Scenario are
  retrospective research configurations.
- Weather Scenario uses realized target weather,
  not an operational weather forecast.
- Model selection uses validation data rather
  than held-out test performance.
- SHAP explains model behavior, not causality.
- Fleet rebalancing uses illustrative vehicle
  capacity and instantaneous virtual transfers.
- Potential coverage does not represent completed
  passenger trips.
- Scenario results are not validated operational
  fleet-sizing recommendations.
- External source accuracy, licensing and
  redistribution permissions require further review.
    """)

    st.info(
        "Research prototype only. No operational "
        "deployment, real vehicle control or safety "
        "certification is claimed."
    )


# ============================================================
# RESEARCH KPI DICTIONARY
# ============================================================

def render_research_kpis():

    st.subheader("Forecasting & Allocation KPIs")

    rows = [
        (
            "MAE",
            "Mean absolute prediction error",
            "Forecast accuracy",
        ),
        (
            "RMSE",
            "Square root of mean squared prediction error",
            "Sensitivity to large prediction errors",
        ),
        (
            "WAPE",
            "Sum of absolute errors / sum of absolute actuals × 100",
            "Relative aggregate prediction error",
        ),
        (
            "R²",
            "1 - residual sum of squares / total sum of squares",
            "Explained variation relative to the mean",
        ),
        (
            "Potential Coverage",
            "Potentially covered requests / synthetic demand × 100",
            "Illustrative demand coverage",
        ),
        (
            "Uncovered Requests",
            "Synthetic demand - potentially covered requests",
            "Illustrative capacity shortfall",
        ),
        (
            "Capacity Utilization Proxy",
            "Potentially covered requests / potential capacity × 100",
            "Modeled capacity use, not vehicle time utilization",
        ),
        (
            "Virtual Reassignments",
            "Number of virtual vehicle allocation transfers",
            "Allocation movement burden",
        ),
        (
            "Coverage Gain",
            "Strategy coverage - static coverage",
            "Absolute percentage-point improvement",
        ),
        (
            "Forecast Noise",
            "Injected multiplicative forecast perturbation",
            "Sensitivity to simulated uncertainty",
        ),
    ]

    st.dataframe(
        pd.DataFrame(
            rows,
            columns=[
                "Metric",
                "Definition",
                "Decision Purpose",
            ],
        ),
        hide_index=True,
        width="stretch",
    )


# ============================================================
# SMOKE TEST
# ============================================================

def smoke_test():

    registry = load_provenance_registry()
    validation = load_validation_summary()

    require(
        len(registry) == 22,
        "Unexpected source registry count"
    )

    require(
        len(validation) == 5,
        "Unexpected validation component count"
    )

    require(
        validation["Technical Status"].eq("PASS").all(),
        "One or more technical validations failed"
    )

    require(
        validation["Source Audit"].eq("PENDING").all(),
        "Unexpected source audit status"
    )

    print("\nDATA PROVENANCE MODULE")
    print("=" * 60)

    print("Registered sources:", len(registry))

    print("\nSource groups:")
    print(registry["Group"].value_counts().to_string())

    print("\nValidation summary:")
    print(validation.to_string(index=False))

    print("\nMissing registry values:",
          registry.isna().sum().sum())

    print("Unique source IDs: PASS")
    print("Technical validation: PASS")
    print("Independent source audit: PENDING")

    print("\nDATA PROVENANCE MODULE: SUCCESS")


if __name__ == "__main__":
    smoke_test()
