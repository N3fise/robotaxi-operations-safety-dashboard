import calendar
import json
import math
import time

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QATAR_DATA_DIR = PROJECT_ROOT / "data" / "qatar"

ENVIRONMENTAL_DIR = (
    QATAR_DATA_DIR / "raw" / "environmental"
)

API_RAW_DIR = ENVIRONMENTAL_DIR / "api_responses"

METADATA_DIR = QATAR_DATA_DIR / "metadata"

SOURCE_REGISTRY = METADATA_DIR / "source_registry.json"

API_BASE = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = 25.2854473
LONGITUDE = 51.5310398

TIMEZONE = "Asia/Qatar"
UTC_OFFSET_SECONDS = 10800

MODEL = "era5"

START_DATE = "2025-01-01"
END_DATE = "2026-11-30"

SOURCE_ID = "QAT-E001"

EXPECTED_RECORDS = 16776

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "weather_code",
    "wind_speed_10m",
    "wind_gusts_10m",
    "shortwave_radiation"
]

EXPECTED_UNITS = {
    "time": "iso8601",
    "temperature_2m": "°C",
    "relative_humidity_2m": "%",
    "apparent_temperature": "°C",
    "precipitation": "mm",
    "rain": "mm",
    "weather_code": "wmo code",
    "wind_speed_10m": "km/h",
    "wind_gusts_10m": "km/h",
    "shortwave_radiation": "W/m²"
}


# ==================================================
# DIRECTORY SETUP
# ==================================================

def ensure_directories():

    for directory in [
        ENVIRONMENTAL_DIR,
        API_RAW_DIR,
        METADATA_DIR
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ==================================================
# MONTHLY PERIODS
# ==================================================

def get_monthly_periods():

    periods = []

    for year in [2025, 2026]:

        last_month = 12 if year == 2025 else 11

        for month in range(1, last_month + 1):

            last_day = calendar.monthrange(
                year, month
            )[1]

            periods.append({
                "year": year,
                "month": month,
                "start_date": (
                    f"{year}-{month:02d}-01"
                ),
                "end_date": (
                    f"{year}-{month:02d}-{last_day:02d}"
                ),
                "expected_hours": last_day * 24
            })

    return periods


# ==================================================
# GEOGRAPHIC DISTANCE
# ==================================================

def haversine_distance(lat1, lon1, lat2, lon2):

    radius = 6371.0

    lat1 = math.radians(lat1)
    lat2 = math.radians(lat2)

    delta_lat = lat2 - lat1

    delta_lon = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_lon / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    return radius * 2 * math.asin(math.sqrt(a))


# ==================================================
# API VALIDATION
# ==================================================

def validate_api_response(payload, period):

    assert not payload.get("error", False)

    assert payload["timezone"] == TIMEZONE

    assert (
        payload["utc_offset_seconds"]
        == UTC_OFFSET_SECONDS
    )

    grid_latitude = float(payload["latitude"])
    grid_longitude = float(payload["longitude"])

    distance = haversine_distance(
        LATITUDE,
        LONGITUDE,
        grid_latitude,
        grid_longitude
    )

    assert distance <= 30, (
        f"Unexpected grid distance: {distance:.2f} km"
    )

    hourly = payload["hourly"]

    expected_hours = period["expected_hours"]

    assert len(hourly["time"]) == expected_hours

    for variable in VARIABLES:

        assert variable in hourly

        assert (
            len(hourly[variable])
            == expected_hours
        )

        assert all(
            value is not None
            for value in hourly[variable]
        ), f"Missing values in {variable}"

    for variable, unit in EXPECTED_UNITS.items():

        assert (
            payload["hourly_units"][variable]
            == unit
        ), f"Unexpected unit for {variable}"

    expected_times = pd.date_range(
        start=period["start_date"],
        end=period["end_date"] + " 23:00",
        freq="h"
    ).strftime("%Y-%m-%dT%H:%M").tolist()

    assert hourly["time"] == expected_times


# ==================================================
# API DOWNLOAD
# ==================================================

def download_month(period):

    year = period["year"]
    month = period["month"]

    file_path = (
        API_RAW_DIR /
        f"weather_{year}_{month:02d}.json"
    )

    if file_path.exists():

        with open(
            file_path,
            encoding="utf-8"
        ) as file:

            payload = json.load(file)

        validate_api_response(
            payload, period
        )

        print(f"{year}-{month:02d}: Cached")

        return payload

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": period["start_date"],
        "end_date": period["end_date"],
        "hourly": ",".join(VARIABLES),
        "timezone": TIMEZONE,
        "models": MODEL,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm"
    }

    url = f"{API_BASE}?{urlencode(params)}"

    for attempt in range(3):

        try:

            with urlopen(
                url, timeout=90
            ) as response:

                payload = json.loads(
                    response.read().decode("utf-8")
                )

            validate_api_response(
                payload, period
            )

            temporary_path = file_path.with_suffix(
                ".json.part"
            )

            with open(
                temporary_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    payload,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

            temporary_path.replace(file_path)

            print(
                f"{year}-{month:02d}: Downloaded "
                f"({period['expected_hours']} hours)"
            )

            time.sleep(1)

            return payload

        except Exception as error:

            print(
                f"{year}-{month:02d} "
                f"Attempt {attempt + 1}/3: {error}"
            )

            if attempt == 2:
                raise

            time.sleep(2 ** attempt)


# ==================================================
# BUILD HOURLY DATASET
# ==================================================

def build_hourly_weather():

    frames = []

    for period in get_monthly_periods():

        payload = download_month(period)

        df = pd.DataFrame(
            payload["hourly"]
        )

        df = df.rename(columns={
            "time": "timestamp",
            "temperature_2m": "temperature_c",
            "relative_humidity_2m": "humidity_pct",
            "apparent_temperature": "apparent_temperature_c",
            "precipitation": "precipitation_mm",
            "rain": "rain_mm",
            "wind_speed_10m": "wind_speed_kmh",
            "wind_gusts_10m": "wind_gusts_kmh",
            "shortwave_radiation": "solar_radiation_wm2"
        })

        df["timestamp"] = pd.to_datetime(
            df["timestamp"]
        )

        df["date"] = df[
            "timestamp"
        ].dt.strftime("%Y-%m-%d")

        df["year"] = df["timestamp"].dt.year
        df["month"] = df["timestamp"].dt.month
        df["hour"] = df["timestamp"].dt.hour

        df["day_of_week"] = (
            df["timestamp"].dt.dayofweek
        )

        df["requested_latitude"] = LATITUDE
        df["requested_longitude"] = LONGITUDE

        df["grid_latitude"] = payload["latitude"]
        df["grid_longitude"] = payload["longitude"]

        df["grid_elevation_m"] = payload["elevation"]

        df["grid_distance_km"] = haversine_distance(
            LATITUDE,
            LONGITUDE,
            payload["latitude"],
            payload["longitude"]
        )

        df["timezone"] = TIMEZONE
        df["model"] = MODEL
        df["source_id"] = SOURCE_ID

        df["data_type"] = "Historical Weather Reanalysis"

        df["is_taxi_demand"] = False

        frames.append(df)

    weather = pd.concat(
        frames,
        ignore_index=True
    )

    return weather.sort_values(
        "timestamp"
    ).reset_index(drop=True)


# ==================================================
# FINAL VALIDATION
# ==================================================

def validate_data(weather):

    assert len(weather) == EXPECTED_RECORDS

    assert weather["timestamp"].is_unique

    assert not weather.isna().any().any()

    expected_times = pd.date_range(
        start=START_DATE,
        end=END_DATE + " 23:00",
        freq="h"
    )

    assert (
        weather["timestamp"].tolist()
        == expected_times.tolist()
    )

    assert (
        weather.groupby("year").size().to_dict()
        == {2025: 8760, 2026: 8016}
    )

    assert weather["date"].nunique() == 699

    assert (
        weather.groupby("date").size() == 24
    ).all()

    print("Timestamp coverage: PASS")
    print("Duplicate timestamps: PASS")
    print("Missing values: PASS")
    print("Daily hourly coverage: PASS")

    numeric_columns = [
        "temperature_c",
        "humidity_pct",
        "apparent_temperature_c",
        "precipitation_mm",
        "rain_mm",
        "weather_code",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "solar_radiation_wm2"
    ]

    for column in numeric_columns:

        assert pd.api.types.is_numeric_dtype(
            weather[column]
        )

        assert weather[column].map(
            math.isfinite
        ).all()

    assert weather["temperature_c"].between(
        -20, 65
    ).all()

    assert weather["apparent_temperature_c"].between(
        -40, 85
    ).all()

    assert weather["humidity_pct"].between(
        0, 100
    ).all()

    nonnegative_columns = [
        "precipitation_mm",
        "rain_mm",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "solar_radiation_wm2"
    ]

    for column in nonnegative_columns:

        assert (
            weather[column] >= 0
        ).all(), f"Negative values in {column}"

    valid_weather_codes = {
        0, 1, 2, 3,
        45, 48,
        51, 53, 55, 56, 57,
        61, 63, 65, 66, 67,
        71, 73, 75, 77,
        80, 81, 82, 85, 86,
        95, 96, 99
    }

    assert set(
        weather["weather_code"]
    ).issubset(valid_weather_codes)

    assert (
        weather["rain_mm"]
        <= weather["precipitation_mm"] + 0.11
    ).all()

    assert (
        weather["grid_distance_km"] <= 30
    ).all()

    assert (
        weather["timezone"] == TIMEZONE
    ).all()

    assert (
        weather["model"] == MODEL
    ).all()

    assert (
        weather["source_id"] == SOURCE_ID
    ).all()

    assert not weather["is_taxi_demand"].any()

    print("Numeric values: PASS")
    print("Physical range checks: PASS")
    print("Weather code validation: PASS")
    print("Geographic validation: PASS")
    print("Source validation: PASS")


# ==================================================
# MONTHLY SUMMARY
# ==================================================

def build_monthly_summary(weather):

    summary = weather.groupby(
        ["year", "month"],
        as_index=False
    ).agg(
        hourly_records=("timestamp", "size"),

        mean_temperature_c=(
            "temperature_c", "mean"
        ),

        min_temperature_c=(
            "temperature_c", "min"
        ),

        max_temperature_c=(
            "temperature_c", "max"
        ),

        mean_apparent_temperature_c=(
            "apparent_temperature_c", "mean"
        ),

        max_apparent_temperature_c=(
            "apparent_temperature_c", "max"
        ),

        mean_humidity_pct=(
            "humidity_pct", "mean"
        ),

        total_precipitation_mm=(
            "precipitation_mm", "sum"
        ),

        total_rain_mm=(
            "rain_mm", "sum"
        ),

        mean_wind_speed_kmh=(
            "wind_speed_kmh", "mean"
        ),

        max_wind_gusts_kmh=(
            "wind_gusts_kmh", "max"
        ),

        mean_solar_radiation_wm2=(
            "solar_radiation_wm2", "mean"
        )
    )

    summary["source_id"] = SOURCE_ID

    summary["data_type"] = (
        "Derived Meteorological Summary"
    )

    summary["is_taxi_demand"] = False

    assert len(summary) == 23

    assert (
        summary["hourly_records"].sum()
        == EXPECTED_RECORDS
    )

    assert not summary.isna().any().any()

    return summary.round(3)


# ==================================================
# SOURCE REGISTRY
# ==================================================

def save_source_registry():

    source = {
        "source_id": SOURCE_ID,
        "title": "Open-Meteo Historical Weather API",
        "publisher": "Open-Meteo",
        "url": (
            "https://open-meteo.com/en/docs/"
            "historical-weather-api"
        ),
        "api_endpoint": API_BASE,
        "underlying_model": "ECMWF ERA5",
        "requested_model": MODEL,
        "source_type": "Historical Weather API",
        "data_type": "Historical Weather Reanalysis",
        "geographic_scope": "Doha, Qatar",
        "requested_latitude": LATITUDE,
        "requested_longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "temporal_resolution": "Hourly",
        "spatial_resolution": "Approximately 25 km",
        "variables": VARIABLES,
        "license": "Terms require final review",
        "verification_status": (
            "API connectivity and response validated"
        ),
        "limitations": [
            "Gridded reanalysis rather than street-level observations",
            "Single reference location for Doha",
            "Some variables are derived by the provider",
            "December 2026 is excluded",
            "Not observed taxi demand",
            "Not measured vehicle energy consumption"
        ]
    }

    if SOURCE_REGISTRY.exists():

        with open(
            SOURCE_REGISTRY,
            encoding="utf-8"
        ) as file:

            registry = json.load(file)

    else:

        registry = {
            "project": "Qatar Mobility Intelligence",
            "timezone": TIMEZONE,
            "sources": []
        }

    existing_sources = {
        item["source_id"]: item
        for item in registry["sources"]
    }

    existing_sources[SOURCE_ID] = source

    registry["sources"] = list(
        existing_sources.values()
    )

    with open(
        SOURCE_REGISTRY,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            registry,
            file,
            indent=4,
            ensure_ascii=False
        )

    return len(existing_sources)


# ==================================================
# VALIDATION REPORT
# ==================================================

def save_validation_report(
    weather,
    monthly_summary,
    source_count
):

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_status": "PASS",

        "start_date": START_DATE,
        "end_date": END_DATE,

        "hourly_records": len(weather),

        "monthly_summary_records": len(
            monthly_summary
        ),

        "unique_days": int(
            weather["date"].nunique()
        ),

        "records_by_year": {
            str(year): int(count)
            for year, count in weather.groupby(
                "year"
            ).size().items()
        },

        "expected_monthly_json_files": 23,

        "missing_values": int(
            weather.isna().sum().sum()
        ),

        "duplicate_timestamps": int(
            weather["timestamp"].duplicated().sum()
        ),

        "minimum_temperature_c": float(
            weather["temperature_c"].min()
        ),

        "maximum_temperature_c": float(
            weather["temperature_c"].max()
        ),

        "mean_temperature_c": round(
            float(weather["temperature_c"].mean()),
            3
        ),

        "maximum_apparent_temperature_c": float(
            weather["apparent_temperature_c"].max()
        ),

        "maximum_grid_distance_km": round(
            float(weather["grid_distance_km"].max()),
            3
        ),

        "timezone": TIMEZONE,
        "model": MODEL,
        "registered_sources": source_count,
        "actual_taxi_demand": False
    }

    with open(
        METADATA_DIR /
        "environmental_validation_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )


# ==================================================
# MAIN
# ==================================================

def main():

    ensure_directories()

    print("=" * 60)
    print("QATAR ENVIRONMENTAL DATA BUILDER")
    print("=" * 60)

    weather = build_hourly_weather()

    validate_data(weather)

    monthly_summary = build_monthly_summary(
        weather
    )

    weather.to_csv(
        ENVIRONMENTAL_DIR / "hourly_weather.csv",
        index=False
    )

    monthly_summary.to_csv(
        ENVIRONMENTAL_DIR / "monthly_weather_summary.csv",
        index=False
    )

    source_count = save_source_registry()

    save_validation_report(
        weather,
        monthly_summary,
        source_count
    )

    print("\nMONTHLY WEATHER SUMMARY")

    print(
        monthly_summary[
            [
                "year",
                "month",
                "mean_temperature_c",
                "max_temperature_c",
                "mean_humidity_pct",
                "total_precipitation_mm"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("ENVIRONMENTAL DATA SUMMARY")
    print("=" * 60)

    print(f"Hourly records: {len(weather)}")

    print(
        f"Monthly summary records: "
        f"{len(monthly_summary)}"
    )

    print(
        f"Unique days: "
        f"{weather['date'].nunique()}"
    )

    print(
        f"Missing values: "
        f"{weather.isna().sum().sum()}"
    )

    print(
        f"Duplicate timestamps: "
        f"{weather['timestamp'].duplicated().sum()}"
    )

    print(f"Registered sources: {source_count}")

    print("Actual taxi demand data: No")
    print("Dataset generation: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()