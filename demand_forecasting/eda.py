
"""Exploratory data analysis for hourly taxi demand."""

import json
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from demand_forecasting.config import (
    DEMAND_DATA_DIR,
    HOURLY_DEMAND_FILE,
    METADATA_DIR,
    DATA_SOURCE,
    DATASET_CITY,
    DATASET_TYPE,
)


# ==================================================
# CONFIGURATION
# ==================================================

EDA_DIR = DEMAND_DATA_DIR / "eda"
EDA_REPORT = METADATA_DIR / "eda_summary.json"

TARGET = "trip_count"

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

PRIMARY_COLOR = "#0F766E"
SECONDARY_COLOR = "#2563EB"

CHART_TEMPLATE = "plotly_white"


# ==================================================
# DATA LOADING
# ==================================================

def load_hourly_data():

    if not HOURLY_DEMAND_FILE.exists():
        raise FileNotFoundError(
            "Run preprocessing before EDA."
        )

    df = pd.read_parquet(HOURLY_DEMAND_FILE)

    required = {
        "timestamp",
        "zone_id",
        "borough",
        "zone_name",
        TARGET,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    if df.isna().any().any():
        raise ValueError("Missing values detected.")

    if df.duplicated(
        ["timestamp", "zone_id"]
    ).any():
        raise ValueError("Duplicate hourly keys.")

    if (df[TARGET] < 0).any():
        raise ValueError("Negative trip counts.")

    df = df.sort_values(
        ["timestamp", "zone_id"]
    ).reset_index(drop=True)

    df["date"] = df["timestamp"].dt.normalize()
    df["hour"] = df["timestamp"].dt.hour

    df["day_of_week"] = (
        df["timestamp"].dt.day_name()
    )

    df["day_type"] = (
        df["timestamp"].dt.day_of_week
        .ge(5)
        .map({
            True: "Weekend",
            False: "Weekday",
        })
    )

    return df


# ==================================================
# CHART UTILITIES
# ==================================================

def save_chart(fig, filename):

    fig.update_layout(
        template=CHART_TEMPLATE,
        font=dict(
            family="Arial",
            size=13,
        ),
        margin=dict(
            l=50,
            r=30,
            t=70,
            b=50,
        ),
        hovermode="closest",
    )

    path = EDA_DIR / filename

    fig.write_html(
        str(path),
        include_plotlyjs=True,
    )

    print(f"Chart saved: {filename}")


# ==================================================
# 1. DAILY DEMAND
# ==================================================

def daily_demand_analysis(df):

    daily = (
        df.groupby("date", as_index=False)[TARGET]
        .sum()
    )

    fig = px.line(
        daily,
        x="date",
        y=TARGET,
        markers=True,
        title="Daily Taxi Trip Volume",
        labels={
            "date": "Date",
            TARGET: "Observed trips",
        },
    )

    fig.update_traces(
        line_color=PRIMARY_COLOR
    )

    save_chart(fig, "01_daily_demand.html")

    return daily


# ==================================================
# 2. HOURLY DEMAND PROFILE
# ==================================================

def hourly_demand_analysis(df):

    city_hourly = (
        df.groupby(
            "timestamp",
            as_index=False,
        )[TARGET]
        .sum()
    )

    city_hourly["hour"] = (
        city_hourly["timestamp"].dt.hour
    )

    hourly = (
        city_hourly.groupby(
            "hour",
            as_index=False,
        )[TARGET]
        .mean()
    )

    fig = px.bar(
        hourly,
        x="hour",
        y=TARGET,
        title="Average Hourly Taxi Trip Volume",
        labels={
            "hour": "Hour of day",
            TARGET: "Average observed trips",
        },
        color=TARGET,
        color_continuous_scale="Teal",
    )

    fig.update_xaxes(dtick=1)

    save_chart(fig, "02_hourly_profile.html")

    return hourly, city_hourly


# ==================================================
# 3. WEEKDAY VS WEEKEND
# ==================================================

def weekday_weekend_analysis(city_hourly):

    data = city_hourly.copy()

    data["day_type"] = (
        data["timestamp"].dt.dayofweek
        .ge(5)
        .map({
            True: "Weekend",
            False: "Weekday",
        })
    )

    profile = (
        data.groupby(
            ["hour", "day_type"],
            as_index=False,
        )[TARGET]
        .mean()
    )

    fig = px.line(
        profile,
        x="hour",
        y=TARGET,
        color="day_type",
        markers=True,
        title="Weekday vs Weekend Demand",
        color_discrete_map={
            "Weekday": PRIMARY_COLOR,
            "Weekend": SECONDARY_COLOR,
        },
        labels={
            "hour": "Hour of day",
            TARGET: "Average observed trips",
            "day_type": "Day type",
        },
    )

    fig.update_xaxes(dtick=1)

    save_chart(
        fig,
        "03_weekday_weekend.html",
    )

    return profile


# ==================================================
# 4. BOROUGH ANALYSIS
# ==================================================

def borough_analysis(df):

    boroughs = (
        df.groupby(
            "borough",
            as_index=False,
        )[TARGET]
        .sum()
        .sort_values(
            TARGET,
            ascending=False,
        )
    )

    boroughs["share_pct"] = (
        boroughs[TARGET]
        / boroughs[TARGET].sum()
        * 100
    )

    fig = px.bar(
        boroughs,
        x="borough",
        y=TARGET,
        color="borough",
        title="Trip Volume by Borough",
        labels={
            "borough": "Borough",
            TARGET: "Observed trips",
        },
        hover_data=["share_pct"],
    )

    fig.update_layout(showlegend=False)

    save_chart(
        fig,
        "04_borough_distribution.html",
    )

    return boroughs


# ==================================================
# 5. TOP DEMAND ZONES
# ==================================================

def top_zone_analysis(df):

    zones = (
        df.groupby(
            [
                "zone_id",
                "zone_name",
                "borough",
            ],
            as_index=False,
        )[TARGET]
        .sum()
        .sort_values(
            TARGET,
            ascending=False,
        )
    )

    top_zones = zones.head(15).copy()

    top_zones["zone_label"] = (
        top_zones["zone_name"]
        + " ("
        + top_zones["zone_id"].astype(str)
        + ")"
    )

    fig = px.bar(
        top_zones.sort_values(TARGET),
        x=TARGET,
        y="zone_label",
        color="borough",
        orientation="h",
        title="Top 15 Taxi Pickup Zones",
        labels={
            TARGET: "Observed trips",
            "zone_label": "Taxi zone",
        },
    )

    fig.update_layout(height=650)

    save_chart(
        fig,
        "05_top_demand_zones.html",
    )

    return zones


# ==================================================
# 6. DEMAND HEATMAP
# ==================================================

def demand_heatmap(city_hourly):

    data = city_hourly.copy()

    data["day_of_week"] = (
        data["timestamp"].dt.day_name()
    )

    heatmap = data.pivot_table(
        index="day_of_week",
        columns="hour",
        values=TARGET,
        aggfunc="mean",
    ).reindex(
        index=DAY_ORDER,
        columns=range(24),
    )

    fig = px.imshow(
        heatmap,
        aspect="auto",
        color_continuous_scale="Teal",
        title="Demand Heatmap: Day vs Hour",
        labels={
            "x": "Hour of day",
            "y": "Day of week",
            "color": "Average trips",
        },
    )

    fig.update_xaxes(dtick=1)

    save_chart(
        fig,
        "06_demand_heatmap.html",
    )

    return heatmap


# ==================================================
# 7. AUTOCORRELATION
# ==================================================

def autocorrelation_analysis(city_hourly):

    series = (
        city_hourly
        .set_index("timestamp")[TARGET]
        .sort_index()
    )

    lags = list(range(1, 169))

    correlations = [
        series.autocorr(lag=lag)
        for lag in lags
    ]

    acf = pd.DataFrame({
        "lag_hours": lags,
        "correlation": correlations,
    })

    fig = px.bar(
        acf,
        x="lag_hours",
        y="correlation",
        title="Hourly Demand Autocorrelation",
        labels={
            "lag_hours": "Lag (hours)",
            "correlation": "Correlation",
        },
    )

    fig.update_traces(
        marker_color=PRIMARY_COLOR
    )

    for lag in [24, 48, 168]:
        fig.add_vline(
            x=lag,
            line_dash="dash",
            line_color="red",
            annotation_text=f"{lag}h",
        )

    save_chart(
        fig,
        "07_autocorrelation.html",
    )

    return acf


# ==================================================
# 8. DEMAND VOLATILITY
# ==================================================

def volatility_analysis(df):

    stats = (
        df.groupby(
            ["zone_id", "zone_name", "borough"]
        )[TARGET]
        .agg(["mean", "std", "max", "sum"])
        .reset_index()
    )

    stats["coefficient_of_variation"] = (
        stats["std"]
        / stats["mean"].where(stats["mean"] > 0)
    )

    active = stats.loc[
        stats["mean"] > 0
    ].copy()

    fig = px.scatter(
        active,
        x="mean",
        y="coefficient_of_variation",
        color="borough",
        size="sum",
        hover_name="zone_name",
        hover_data=["zone_id", "max"],
        title="Demand Volume vs Demand Volatility",
        labels={
            "mean": "Mean hourly trips",
            "coefficient_of_variation": (
                "Coefficient of variation"
            ),
        },
    )

    save_chart(
        fig,
        "08_demand_volatility.html",
    )

    return stats


# ==================================================
# 9. ZERO DEMAND ANALYSIS
# ==================================================

def zero_demand_analysis(df):

    data = df.assign(
        zero_demand=df[TARGET].eq(0)
    )

    zero_stats = (
        data.groupby(
            "borough",
            as_index=False,
        )["zero_demand"]
        .mean()
    )

    zero_stats["zero_demand_pct"] = (
        zero_stats["zero_demand"] * 100
    )

    fig = px.bar(
        zero_stats,
        x="borough",
        y="zero_demand_pct",
        color="borough",
        title="Zero-Trip Hour-Zone Share",
        labels={
            "borough": "Borough",
            "zero_demand_pct": (
                "Zero-trip observations (%)"
            ),
        },
    )

    fig.update_layout(showlegend=False)

    save_chart(
        fig,
        "09_zero_demand.html",
    )

    return zero_stats


# ==================================================
# EDA PIPELINE
# ==================================================

def run_eda():

    EDA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_hourly_data()

    print("\n===== DATASET OVERVIEW =====")
    print(f"Rows: {len(df):,}")
    print(f"Trips: {df[TARGET].sum():,}")
    print(f"Zones: {df['zone_id'].nunique()}")
    print(f"Days: {df['date'].nunique()}")

    daily = daily_demand_analysis(df)

    hourly, city_hourly = (
        hourly_demand_analysis(df)
    )

    profiles = weekday_weekend_analysis(
        city_hourly
    )

    boroughs = borough_analysis(df)
    zones = top_zone_analysis(df)

    demand_heatmap(city_hourly)

    acf = autocorrelation_analysis(
        city_hourly
    )

    volatility = volatility_analysis(df)
    zero_stats = zero_demand_analysis(df)

    peak_hour = hourly.loc[
        hourly[TARGET].idxmax()
    ]

    lowest_hour = hourly.loc[
        hourly[TARGET].idxmin()
    ]

    peak_day = daily.loc[
        daily[TARGET].idxmax()
    ]

    day_type_means = (
        profiles.groupby("day_type")[TARGET]
        .mean()
    )

    selected_lags = {}

    for lag in [1, 2, 3, 24, 48, 168]:

        value = acf.loc[
            acf["lag_hours"] == lag,
            "correlation",
        ].iloc[0]

        selected_lags[str(lag)] = (
            round(float(value), 4)
            if pd.notna(value)
            else None
        )

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": DATA_SOURCE,
        "city": DATASET_CITY,
        "data_type": DATASET_TYPE,

        "dataset": {
            "rows": len(df),
            "total_trips": int(df[TARGET].sum()),
            "zones": int(df["zone_id"].nunique()),
            "days": int(df["date"].nunique()),
            "start": str(df["timestamp"].min()),
            "end": str(df["timestamp"].max()),
        },

        "daily_demand": {
            "average_daily_trips": round(
                float(daily[TARGET].mean()), 2
            ),
            "peak_date": str(peak_day["date"]),
            "peak_daily_trips": int(
                peak_day[TARGET]
            ),
        },

        "hourly_demand": {
            "peak_hour": int(peak_hour["hour"]),
            "peak_average_trips": round(
                float(peak_hour[TARGET]), 2
            ),
            "lowest_hour": int(lowest_hour["hour"]),
            "lowest_average_trips": round(
                float(lowest_hour[TARGET]), 2
            ),
        },

        "day_type": {
            str(key): round(float(value), 2)
            for key, value
            in day_type_means.items()
        },

        "borough_distribution": (
            boroughs.to_dict(orient="records")
        ),

        "top_10_zones": (
            zones.head(10)
            .to_dict(orient="records")
        ),

        "autocorrelation": selected_lags,

        "zero_demand": {
            "zero_rows": int(
                df[TARGET].eq(0).sum()
            ),
            "zero_percentage": round(
                float(df[TARGET].eq(0).mean())
                * 100,
                4,
            ),
            "completely_inactive_zones": int(
                volatility["sum"].eq(0).sum()
            ),
            "borough_statistics": (
                zero_stats.to_dict(orient="records")
            ),
        },

        "methodology": {
            "target": "Observed taxi trip records",
            "scope": "Descriptive analysis only",
            "autocorrelation_level": "City-wide",
            "causal_claims": False,
            "doha_transferability_validated": False,
        },

        "charts_generated": 9,
    }

    with EDA_REPORT.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\n" + "=" * 55)
    print("EXPLORATORY DATA ANALYSIS COMPLETE")
    print("=" * 55)

    print(
        json.dumps(
            report["daily_demand"],
            indent=4,
        )
    )

    print(
        json.dumps(
            report["hourly_demand"],
            indent=4,
        )
    )

    print("\n===== AUTOCORRELATION =====")
    print(
        json.dumps(
            selected_lags,
            indent=4,
        )
    )

    print("\nCharts directory:", EDA_DIR)
    print("Summary report:", EDA_REPORT)

    return report


if __name__ == "__main__":
    run_eda()
