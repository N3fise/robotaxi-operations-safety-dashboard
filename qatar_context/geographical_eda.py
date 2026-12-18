import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pyproj import Transformer

from qatar_context.build_geographical_data import (
    CATEGORY_GROUPS
)


ROOT = Path(__file__).resolve().parents[1]
QATAR_DIR = ROOT / "data" / "qatar"

INPUT_DIR = QATAR_DIR / "raw" / "geographical"
EDA_DIR = QATAR_DIR / "research" / "geographical"
METADATA_DIR = QATAR_DIR / "metadata"

CATEGORIES = list(CATEGORY_GROUPS)
GROUPS = sorted(set(CATEGORY_GROUPS.values()))


def load_data():

    poi = pd.read_csv(
        INPUT_DIR / "points_of_interest.csv",
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    profiles = pd.read_csv(
        INPUT_DIR / "zone_poi_profiles.csv"
    )

    zones = pd.read_csv(
        INPUT_DIR / "zone_metadata.csv"
    )

    assert len(poi) > 0
    assert poi["object_id"].is_unique
    assert len(profiles) == 5
    assert len(zones) == 5

    assert profiles["zone_id"].is_unique
    assert zones["zone_id"].is_unique

    assert set(poi["zone_id"]) == set(
        profiles["zone_id"]
    )

    assert set(zones["zone_id"]) == set(
        profiles["zone_id"]
    )

    assert (
        profiles["total_unique_osm_objects"].sum()
        == len(poi)
    )

    for category in CATEGORIES:

        column = f"is_{category}"

        assert pd.api.types.is_bool_dtype(
            poi[column]
        )

        assert (
            profiles[f"{category}_count"].sum()
            == poi[column].sum()
        )

    assert not poi["is_taxi_demand"].any()

    print("Input validation: PASS")

    return poi, profiles, zones


def save_chart(fig, filename):

    fig.update_layout(
        template="plotly_white",
        font=dict(family="Arial"),
        margin=dict(l=50, r=30, t=70, b=50)
    )

    fig.write_html(
        EDA_DIR / filename,
        include_plotlyjs=True
    )

    print(f"Chart saved: {filename}")


def save_csv(df, filename):

    df.to_csv(
        EDA_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )


# 1. ZONE OBJECT DISTRIBUTION

def zone_distribution(profiles):

    fig = px.bar(
        profiles.sort_values(
            "total_unique_osm_objects"
        ),
        x="total_unique_osm_objects",
        y="zone_name",
        orientation="h",
        text="total_unique_osm_objects",
        title="Mapped OSM Objects by Zone",
        labels={
            "zone_name": "Zone",
            "total_unique_osm_objects": "Objects"
        }
    )

    save_chart(
        fig,
        "01_zone_object_distribution.html"
    )


# 2. ZONE DENSITY

def zone_density(profiles):

    fig = px.bar(
        profiles.sort_values(
            "poi_density_per_km2"
        ),
        x="poi_density_per_km2",
        y="zone_name",
        orientation="h",
        text_auto=".2f",
        title="OSM Object Density per Gross Geofence Area",
        labels={
            "zone_name": "Zone",
            "poi_density_per_km2": "Objects/km²"
        }
    )

    save_chart(
        fig,
        "02_zone_density.html"
    )


# 3. CATEGORY DISTRIBUTION

def category_distribution(profiles):

    records = []

    for category in CATEGORIES:

        records.append({
            "category": category,
            "group": CATEGORY_GROUPS[category],
            "object_count": int(
                profiles[
                    f"{category}_count"
                ].sum()
            )
        })

    summary = pd.DataFrame(records)

    summary = summary.sort_values(
        "object_count",
        ascending=False
    )

    save_csv(
        summary,
        "category_distribution.csv"
    )

    fig = px.bar(
        summary.sort_values("object_count"),
        x="object_count",
        y="category",
        color="group",
        orientation="h",
        text="object_count",
        title="OSM Category Distribution"
    )

    fig.update_layout(height=700)

    save_chart(
        fig,
        "03_category_distribution.html"
    )

    return summary


# 4. CATEGORY COUNTS AND DENSITIES

def category_comparison(profiles):

    records = []

    for row in profiles.itertuples(index=False):

        for category in CATEGORIES:

            count = getattr(
                row,
                f"{category}_count"
            )

            records.append({
                "zone_name": row.zone_name,
                "category": category,
                "group": CATEGORY_GROUPS[category],
                "object_count": int(count),
                "density_per_km2": round(
                    count / row.area_km2,
                    3
                ),
                "share_of_zone_objects_pct": round(
                    count
                    / row.total_unique_osm_objects
                    * 100,
                    3
                )
            })

    comparison = pd.DataFrame(records)

    save_csv(
        comparison,
        "zone_category_comparison.csv"
    )

    count_matrix = comparison.pivot(
        index="zone_name",
        columns="category",
        values="object_count"
    )

    fig = px.imshow(
        count_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Zone Category Count Matrix"
    )

    save_chart(
        fig,
        "04_category_count_matrix.html"
    )

    density_matrix = comparison.pivot(
        index="zone_name",
        columns="category",
        values="density_per_km2"
    )

    fig = px.imshow(
        density_matrix,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Teal",
        title="Zone Category Density Matrix"
    )

    save_chart(
        fig,
        "05_category_density_matrix.html"
    )

    return comparison


# 5. GROUP PROFILES

def group_analysis(profiles):

    records = []

    for row in profiles.itertuples(index=False):

        for group in GROUPS:

            count = getattr(
                row,
                f"{group.lower()}_object_count"
            )

            records.append({
                "zone_name": row.zone_name,
                "group": group,
                "object_count": int(count),
                "density_per_km2": round(
                    count / row.area_km2,
                    3
                ),
                "share_of_zone_objects_pct": round(
                    count
                    / row.total_unique_osm_objects
                    * 100,
                    3
                )
            })

    summary = pd.DataFrame(records)

    save_csv(
        summary,
        "zone_group_profiles.csv"
    )

    matrix = summary.pivot(
        index="zone_name",
        columns="group",
        values="share_of_zone_objects_pct"
    )

    fig = px.imshow(
        matrix,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Blues",
        title="Relative Representation of OSM Groups (%)"
    )

    save_chart(
        fig,
        "06_zone_group_profiles.html"
    )

    return summary


# 6. LOCATION QUOTIENT

def location_quotient(profiles):

    total_objects = int(
        profiles["total_unique_osm_objects"].sum()
    )

    records = []

    for row in profiles.itertuples(index=False):

        zone_total = row.total_unique_osm_objects

        for category in CATEGORIES:

            local_count = int(
                getattr(
                    row,
                    f"{category}_count"
                )
            )

            global_count = int(
                profiles[
                    f"{category}_count"
                ].sum()
            )

            local_share = local_count / zone_total
            global_share = global_count / total_objects

            lq = (
                local_share / global_share
                if global_share > 0
                else None
            )

            records.append({
                "zone_name": row.zone_name,
                "category": category,
                "local_count": local_count,
                "global_count": global_count,
                "local_share": round(
                    local_share, 6
                ),
                "global_share": round(
                    global_share, 6
                ),
                "location_quotient": (
                    round(lq, 4)
                    if lq is not None
                    else None
                ),
                "low_count_flag": (
                    local_count < 5
                    or global_count < 10
                )
            })

    lq_df = pd.DataFrame(records)

    save_csv(
        lq_df,
        "location_quotients.csv"
    )

    matrix = lq_df.pivot(
        index="zone_name",
        columns="category",
        values="location_quotient"
    )

    fig = px.imshow(
        matrix,
        text_auto=".1f",
        aspect="auto",
        zmin=0,
        zmax=5,
        color_continuous_scale=[
            (0.0, "#dbeafe"),
            (0.2, "#ffffff"),
            (0.4, "#fde68a"),
            (0.6, "#f59e0b"),
            (0.8, "#ea580c"),
            (1.0, "#991b1b")
        ],
        title=(
            "Location Quotient by Zone and Category"
            "<br><sup>"
            "LQ = 1: Reference level | "
            "Color scale capped at 5"
            "</sup>"
        ),
        labels={
            "x": "OSM Category",
            "y": "Research Zone",
            "color": "LQ"
        }
    )

    fig.update_layout(
        height=650,
        coloraxis_colorbar=dict(
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=["0", "1", "2", "3", "4", "5+"]
        )
    )

    save_chart(
        fig,
        "07_location_quotient.html"
    )

    return lq_df


# 7. DATA COVERAGE INDICATORS

def coverage_analysis(profiles):

    coverage = profiles[[
        "zone_name",
        "area_km2",
        "total_unique_osm_objects",
        "named_objects",
        "unnamed_objects",
        "node_count",
        "way_count",
        "relation_count",
        "poi_density_per_km2"
    ]].copy()

    coverage["named_object_pct"] = (
        coverage["named_objects"]
        / coverage["total_unique_osm_objects"]
        * 100
    ).round(3)

    coverage["low_object_count_flag"] = (
        coverage["total_unique_osm_objects"] < 50
    )

    coverage["coverage_completeness_verified"] = False

    save_csv(
        coverage,
        "zone_coverage_indicators.csv"
    )

    fig = px.bar(
        coverage,
        x="zone_name",
        y=["named_objects", "unnamed_objects"],
        barmode="stack",
        title="Named and Unnamed OSM Objects"
    )

    save_chart(
        fig,
        "08_data_coverage.html"
    )

    return coverage


# 8. OBJECT TYPE DISTRIBUTION

def object_type_analysis(poi):

    summary = (
        poi.groupby(
            ["zone_name", "osm_type"],
            as_index=False
        )
        .size()
        .rename(columns={"size": "object_count"})
    )

    save_csv(
        summary,
        "object_type_distribution.csv"
    )

    fig = px.bar(
        summary,
        x="zone_name",
        y="object_count",
        color="osm_type",
        barmode="stack",
        title="OSM Object Types by Zone"
    )

    save_chart(
        fig,
        "09_object_type_distribution.html"
    )


# 9. GEOGRAPHICAL SCATTER MAP

def geographical_map(poi, zones):
    plot_data = poi.copy()
    plot_data["display_name"] = plot_data["name"].replace("", "Unnamed OSM object")
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32639", always_xy=True)
    x, y = transformer.transform(plot_data["longitude"].tolist(), plot_data["latitude"].tolist())
    plot_data["easting_km"] = [v / 1000 for v in x]
    plot_data["northing_km"] = [v / 1000 for v in y]
    colors = {"Education City": "#8b5cf6", "Lusail": "#2563eb", "Msheireb": "#d97706", "The Pearl": "#db2777", "West Bay": "#0d9488"}
    fig = px.scatter(
        plot_data, x="easting_km", y="northing_km", color="zone_name",
        color_discrete_map=colors, hover_name="display_name",
        hover_data={"categories": True, "osm_type": True, "object_id": True,
                    "latitude": ":.6f", "longitude": ":.6f", "easting_km": False, "northing_km": False},
        title="Mapped OSM Objects and Research Geofences<br><sup>Offline spatial visualisation | WGS84 / UTM Zone 39N</sup>"
    )
    fig.update_traces(marker=dict(size=6, opacity=0.7))
    geojson = json.loads((INPUT_DIR / "zone_boundaries.geojson").read_text(encoding="utf-8-sig"))
    for feature in geojson["features"]:
        name = feature["properties"]["zone"]
        ring = feature["geometry"]["coordinates"][0]
        bx, by = transformer.transform([p[0] for p in ring], [p[1] for p in ring])
        bx, by = [v / 1000 for v in bx], [v / 1000 for v in by]
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", name=name + " boundary",
                                 line=dict(color=colors[name], width=2, dash="dash"),
                                 hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=sum(bx[:-1]) / (len(bx)-1), y=max(by), text=name,
                           showarrow=False, yshift=12, font=dict(color=colors[name], size=13))
    fig.update_xaxes(title="UTM Easting (km)", showgrid=True, zeroline=False)
    fig.update_yaxes(title="UTM Northing (km)", scaleanchor="x", scaleratio=1, showgrid=True, zeroline=False)
    fig.update_layout(height=850, legend_title="Research Zones")
    fig.add_annotation(text="© OpenStreetMap contributors | ODbL | Synthetic geofence boundaries",
                       xref="paper", yref="paper", x=0, y=-0.08, showarrow=False)
    save_chart(fig, "10_geographical_poi_map.html")


# 10. EDA REPORT

def save_report(
    poi,
    profiles,
    categories,
    lq_df,
    coverage
):

    highest_density = profiles.loc[
        profiles["poi_density_per_km2"].idxmax()
    ]

    lowest_density = profiles.loc[
        profiles["poi_density_per_km2"].idxmin()
    ]

    strongest_lq = lq_df[
        ~lq_df["low_count_flag"]
    ].sort_values(
        "location_quotient",
        ascending=False
    ).head(10)

    report = {
        "analysis_status": "SUCCESS",
        "zone_count": len(profiles),
        "total_objects": len(poi),
        "category_count": len(CATEGORIES),
        "group_count": len(GROUPS),
        "total_area_km2": round(
            float(profiles["area_km2"].sum()),
            3
        ),
        "overall_density_per_km2": round(
            len(poi) / profiles["area_km2"].sum(),
            3
        ),
        "highest_density_zone": {
            "zone": highest_density["zone_name"],
            "density": float(
                highest_density["poi_density_per_km2"]
            )
        },
        "lowest_density_zone": {
            "zone": lowest_density["zone_name"],
            "density": float(
                lowest_density["poi_density_per_km2"]
            )
        },
        "density_ratio_max_min": (
            round(
                float(
                    highest_density["poi_density_per_km2"]
                    / lowest_density["poi_density_per_km2"]
                ),
                3
            )
            if lowest_density["poi_density_per_km2"] > 0
            else None
        ),
        "named_object_percentage": round(
            float(poi["has_name"].mean() * 100),
            3
        ),
        "top_categories": categories.head(5).to_dict(
            orient="records"
        ),
        "top_location_quotients": strongest_lq[
            [
                "zone_name",
                "category",
                "local_count",
                "global_count",
                "location_quotient"
            ]
        ].to_dict(orient="records"),
        "low_object_count_zones": coverage.loc[
            coverage["low_object_count_flag"],
            "zone_name"
        ].tolist(),
        "coverage_completeness_verified": False,
        "actual_taxi_demand": False,
        "synthetic_boundaries": True,
        "historical_geography": False,
        "source_id": "QAT-G001",
        "license": "ODbL",
        "attribution": "© OpenStreetMap contributors",
        "limitations": [
            "OSM object counts are not demand counts.",
            "Mapping completeness is not verified.",
            "Geofence areas may include water.",
            "Location quotients are descriptive.",
            "Low counts may produce unstable ratios.",
            "Group percentages may overlap.",
            "Current geography is not historical geography."
        ]
    }

    path = (
        METADATA_DIR
        / "geographical_eda_report.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    return report


def main():

    EDA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("QATAR GEOGRAPHICAL EDA")
    print("=" * 65)

    poi, profiles, zones = load_data()

    zone_distribution(profiles)
    zone_density(profiles)

    categories = category_distribution(profiles)

    category_comparison(profiles)
    group_analysis(profiles)

    lq_df = location_quotient(profiles)

    coverage = coverage_analysis(profiles)

    object_type_analysis(poi)
    geographical_map(poi, zones)

    report = save_report(
        poi,
        profiles,
        categories,
        lq_df,
        coverage
    )

    print("\nZONE COVERAGE")

    print(
        coverage[[
            "zone_name",
            "total_unique_osm_objects",
            "poi_density_per_km2",
            "named_object_pct",
            "low_object_count_flag"
        ]].to_string(index=False)
    )

    print("\nTOP LOCATION QUOTIENTS")

    print(
        lq_df[
            ~lq_df["low_count_flag"]
        ].sort_values(
            "location_quotient",
            ascending=False
        ).head(15).to_string(index=False)
    )

    print("\nEDA REPORT")

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n" + "=" * 65)
    print("GEOGRAPHICAL EDA: SUCCESS")
    print("=" * 65)


if __name__ == "__main__":
    main()