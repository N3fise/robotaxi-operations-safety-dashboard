import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# CONFIGURATION

ROOT = Path(__file__).resolve().parents[1]
QATAR_DIR = ROOT / "data" / "qatar"

INPUT_FILE = (
    QATAR_DIR / "raw" / "environmental"
    / "hourly_weather.csv"
)

EDA_DIR = QATAR_DIR / "research" / "environmental"
METADATA_DIR = QATAR_DIR / "metadata"

TEMPERATURE_THRESHOLDS = [30, 35, 40, 45]
HUMIDITY_THRESHOLDS = [60, 70, 80, 90]
WIND_THRESHOLDS = [20, 30, 40, 50]

WEATHER_COLUMNS = [
    "temperature_c",
    "apparent_temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "rain_mm",
    "wind_speed_kmh",
    "wind_gusts_kmh",
    "solar_radiation_wm2"
]

WEATHER_LABELS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail"
}


# LOAD AND VALIDATE

def load_data():

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["timestamp"]
    )

    assert len(df) == 16776
    assert df["timestamp"].is_unique
    assert not df.isna().any().any()

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    df["hour"] = df["timestamp"].dt.hour
    df["month"] = df["timestamp"].dt.month
    df["year"] = df["timestamp"].dt.year

    df["apparent_difference_c"] = (
        df["apparent_temperature_c"]
        - df["temperature_c"]
    )

    df["weather_description"] = (
        df["weather_code"].map(WEATHER_LABELS)
    )

    assert df["weather_description"].notna().all()

    return df


# SAVE CHART

def save_chart(fig, filename):

    fig.update_layout(
        template="plotly_white",
        font=dict(family="Arial"),
        margin=dict(l=50, r=30, t=70, b=50)
    )

    fig.write_html(
        str(EDA_DIR / filename),
        include_plotlyjs=True
    )

    print(f"Chart saved: {filename}")


# TEMPERATURE DISTRIBUTION

def temperature_distribution(df):

    fig = go.Figure()

    for column, label in [
        ("temperature_c", "Air temperature"),
        ("apparent_temperature_c", "Apparent temperature")
    ]:

        fig.add_trace(
            go.Histogram(
                x=df[column],
                name=label,
                opacity=0.65,
                xbins=dict(
                    start=0,
                    end=55,
                    size=1
                )
            )
        )

    fig.update_layout(
        title="Doha Temperature Distribution",
        xaxis_title="Temperature (°C)",
        yaxis_title="Hourly records",
        barmode="overlay"
    )

    save_chart(
        fig, "01_temperature_distribution.html"
    )


# HOURLY TEMPERATURE PROFILE

def hourly_profile(df):

    hourly = df.groupby(
        "hour", as_index=False
    ).agg(
        mean_temperature_c=("temperature_c", "mean"),
        mean_apparent_c=("apparent_temperature_c", "mean"),
        mean_humidity_pct=("humidity_pct", "mean"),
        mean_solar_wm2=("solar_radiation_wm2", "mean")
    )

    hourly.to_csv(
        EDA_DIR / "hourly_profile.csv",
        index=False
    )

    fig = px.line(
        hourly,
        x="hour",
        y=["mean_temperature_c", "mean_apparent_c"],
        markers=True,
        title="Average Hourly Temperature Profile"
    )

    fig.update_layout(
        xaxis_title="Local hour",
        yaxis_title="Temperature (°C)"
    )

    save_chart(
        fig, "02_hourly_temperature_profile.html"
    )

    return hourly


# MONTHLY TEMPERATURE PROFILE

def monthly_profile(df):

    fig = px.box(
        df,
        x="month",
        y="temperature_c",
        color=df["year"].astype(str),
        title="Monthly Temperature Distribution",
        labels={
            "month": "Month",
            "temperature_c": "Temperature (°C)",
            "color": "Year"
        }
    )

    save_chart(
        fig, "03_monthly_temperature_profile.html"
    )


# TEMPERATURE AND HUMIDITY

def temperature_humidity(df):

    fig = px.scatter(
        df,
        x="temperature_c",
        y="humidity_pct",
        color="apparent_temperature_c",
        opacity=0.4,
        color_continuous_scale="Turbo",
        title="Temperature, Humidity and Apparent Temperature",
        labels={
            "temperature_c": "Temperature (°C)",
            "humidity_pct": "Humidity (%)",
            "apparent_temperature_c": "Apparent (°C)"
        }
    )

    save_chart(
        fig, "04_temperature_humidity.html"
    )


# APPARENT TEMPERATURE DIFFERENCE

def apparent_temperature_analysis(df):

    fig = px.histogram(
        df,
        x="apparent_difference_c",
        nbins=60,
        title="Apparent Temperature Minus Air Temperature",
        labels={
            "apparent_difference_c": "Difference (°C)"
        }
    )

    save_chart(
        fig, "05_apparent_temperature_difference.html"
    )


# THRESHOLD EXPOSURE

def build_exposure_summary(df):

    records = []

    configurations = [
        ("temperature_c", TEMPERATURE_THRESHOLDS),
        ("apparent_temperature_c", TEMPERATURE_THRESHOLDS),
        ("humidity_pct", HUMIDITY_THRESHOLDS),
        ("wind_speed_kmh", WIND_THRESHOLDS),
        ("wind_gusts_kmh", WIND_THRESHOLDS)
    ]

    for variable, thresholds in configurations:

        for threshold in thresholds:

            mask = df[variable] >= threshold

            hours = int(mask.sum())

            days = int(
                df.loc[mask, "date"].nunique()
            )

            records.append({
                "variable": variable,
                "threshold": threshold,
                "comparison": ">=",
                "hours": hours,
                "days": days,
                "percentage": round(
                    hours / len(df) * 100, 3
                ),
                "threshold_type": "Exploratory"
            })

    exposure = pd.DataFrame(records)

    exposure.to_csv(
        EDA_DIR / "threshold_exposure.csv",
        index=False
    )

    heat = exposure[
        exposure["variable"].isin([
            "temperature_c",
            "apparent_temperature_c"
        ])
    ]

    fig = px.bar(
        heat,
        x="threshold",
        y="hours",
        color="variable",
        barmode="group",
        title="Hourly Heat Exposure by Threshold",
        labels={
            "threshold": "Temperature threshold (°C)",
            "hours": "Hours at or above threshold"
        }
    )

    save_chart(
        fig, "06_heat_exposure.html"
    )

    return exposure


# PRECIPITATION ANALYSIS

def precipitation_analysis(df):

    monthly = df.groupby(
        ["year", "month"],
        as_index=False
    ).agg(
        precipitation_mm=("precipitation_mm", "sum"),
        rain_mm=("rain_mm", "sum"),
        precipitation_hours=(
            "precipitation_mm",
            lambda x: int((x > 0).sum())
        )
    )

    monthly["period"] = (
        monthly["year"].astype(str)
        + "-"
        + monthly["month"].astype(str).str.zfill(2)
    )

    monthly.to_csv(
        EDA_DIR / "precipitation_summary.csv",
        index=False
    )

    fig = px.bar(
        monthly,
        x="period",
        y="precipitation_mm",
        title="Monthly Total Precipitation",
        labels={
            "period": "Month",
            "precipitation_mm": "Precipitation (mm)"
        }
    )

    save_chart(
        fig, "07_precipitation_analysis.html"
    )


# WIND ANALYSIS

def wind_analysis(df):

    fig = go.Figure()

    for column, label in [
        ("wind_speed_kmh", "Wind speed"),
        ("wind_gusts_kmh", "Wind gusts")
    ]:

        fig.add_trace(
            go.Histogram(
                x=df[column],
                name=label,
                opacity=0.65,
                xbins=dict(
                    start=0,
                    end=80,
                    size=2
                )
            )
        )

    fig.update_layout(
        title="Wind Speed and Gust Distribution",
        xaxis_title="Speed (km/h)",
        yaxis_title="Hourly records",
        barmode="overlay"
    )

    save_chart(
        fig, "08_wind_analysis.html"
    )


# SOLAR RADIATION

def solar_analysis(df):

    solar = df.pivot_table(
        index="month",
        columns="hour",
        values="solar_radiation_wm2",
        aggfunc="mean"
    )

    fig = px.imshow(
        solar,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Average Solar Radiation by Month and Hour",
        labels={
            "x": "Local hour",
            "y": "Month",
            "color": "W/m²"
        }
    )

    save_chart(
        fig, "09_solar_radiation.html"
    )


# CORRELATION ANALYSIS

def correlation_analysis(df):

    correlation = df[
        WEATHER_COLUMNS
    ].corr(method="pearson")

    correlation.to_csv(
        EDA_DIR / "weather_correlation.csv"
    )

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Meteorological Correlation Matrix"
    )

    save_chart(
        fig, "10_correlation_matrix.html"
    )


# WEATHER CODE DISTRIBUTION

def weather_code_analysis(df):

    summary = df.groupby(
        ["weather_code", "weather_description"],
        as_index=False
    ).size()

    summary = summary.rename(
        columns={"size": "hours"}
    )

    summary["percentage"] = (
        summary["hours"] / len(df) * 100
    ).round(3)

    summary = summary.sort_values(
        "hours", ascending=False
    )

    assert summary["hours"].sum() == len(df)

    summary.to_csv(
        EDA_DIR / "weather_code_distribution.csv",
        index=False
    )

    return summary


# EDA REPORT

def save_report(df, hourly):

    peak_hour = hourly.loc[
        hourly["mean_temperature_c"].idxmax(),
        "hour"
    ]

    coolest_hour = hourly.loc[
        hourly["mean_temperature_c"].idxmin(),
        "hour"
    ]

    max_apparent_row = df.loc[
        df["apparent_temperature_c"].idxmax()
    ]

    max_temp_row = df.loc[
        df["temperature_c"].idxmax()
    ]

    rain_mask = df["precipitation_mm"] > 0

    report = {
        "analysis_status": "SUCCESS",
        "hourly_records": len(df),
        "unique_days": int(df["date"].nunique()),

        "temperature": {
            "minimum_c": float(
                df["temperature_c"].min()
            ),
            "maximum_c": float(
                df["temperature_c"].max()
            ),
            "mean_c": round(
                float(df["temperature_c"].mean()), 3
            ),
            "maximum_timestamp": str(
                max_temp_row["timestamp"]
            ),
            "peak_average_hour": int(peak_hour),
            "coolest_average_hour": int(coolest_hour)
        },

        "apparent_temperature": {
            "maximum_c": float(
                df["apparent_temperature_c"].max()
            ),
            "maximum_timestamp": str(
                max_apparent_row["timestamp"]
            ),
            "mean_difference_c": round(
                float(df["apparent_difference_c"].mean()), 3
            ),
            "maximum_difference_c": round(
                float(df["apparent_difference_c"].max()), 3
            )
        },

        "precipitation": {
            "total_mm": round(
                float(df["precipitation_mm"].sum()), 3
            ),
            "hours_with_precipitation": int(
                rain_mask.sum()
            ),
            "days_with_precipitation": int(
                df.loc[rain_mask, "date"].nunique()
            ),
            "maximum_hourly_mm": float(
                df["precipitation_mm"].max()
            )
        },

        "correlations": {
            "temperature_humidity": round(
                float(df["temperature_c"].corr(
                    df["humidity_pct"]
                )), 3
            ),
            "temperature_apparent": round(
                float(df["temperature_c"].corr(
                    df["apparent_temperature_c"]
                )), 3
            )
        },

        "threshold_type": "Exploratory",
        "actual_taxi_demand": False,
        "operational_safety_thresholds": False,
        "source_id": "QAT-E001"
    }

    with open(
        METADATA_DIR / "environmental_eda_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    return report


# MAIN

def main():

    EDA_DIR.mkdir(
        parents=True, exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True, exist_ok=True
    )

    print("=" * 60)
    print("QATAR ENVIRONMENTAL EDA")
    print("=" * 60)

    df = load_data()

    print(f"Loaded records: {len(df)}")
    print("Input validation: PASS")

    temperature_distribution(df)
    hourly = hourly_profile(df)
    monthly_profile(df)
    temperature_humidity(df)
    apparent_temperature_analysis(df)

    exposure = build_exposure_summary(df)

    precipitation_analysis(df)
    wind_analysis(df)
    solar_analysis(df)
    correlation_analysis(df)

    weather_codes = weather_code_analysis(df)

    report = save_report(df, hourly)

    print("\nTHRESHOLD EXPOSURE")
    print(exposure.to_string(index=False))

    print("\nWEATHER CODE DISTRIBUTION")
    print(weather_codes.to_string(index=False))

    print("\nEDA REPORT")
    print(json.dumps(report, indent=4))

    print("\n" + "=" * 60)
    print("ENVIRONMENTAL EDA: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()