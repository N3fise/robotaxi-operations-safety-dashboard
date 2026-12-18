
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QATAR_DIR = PROJECT_ROOT / "data" / "qatar"

RAW_DIR = QATAR_DIR / "raw"
PROCESSED_DIR = QATAR_DIR / "processed"
METADATA_DIR = QATAR_DIR / "metadata"

TEMPORAL_DIR = RAW_DIR / "temporal"
CULTURAL_DIR = RAW_DIR / "cultural"
ENVIRONMENTAL_DIR = RAW_DIR / "environmental"
GEOGRAPHICAL_DIR = RAW_DIR / "geographical"

START_DATE = "2025-01-01"
END_DATE = "2026-11-30"

TIMEZONE = "Asia/Qatar"

EXPECTED_HOURS = 16776
EXPECTED_ZONES = 5
EXPECTED_ROWS = EXPECTED_HOURS * EXPECTED_ZONES

EXPECTED_ZONES_NAMES = {
    "West Bay",
    "The Pearl",
    "Lusail",
    "Msheireb",
    "Education City"
}

OUTPUT_CSV = PROCESSED_DIR / "unified_qatar_context.csv"
OUTPUT_PARQUET = PROCESSED_DIR / "unified_qatar_context.parquet"

REPORT_PATH = (
    METADATA_DIR / "unified_context_validation_report.json"
)

DICTIONARY_PATH = (
    METADATA_DIR / "unified_context_data_dictionary.csv"
)

checks = []


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate(condition, name, detail=""):

    status = "PASS" if condition else "FAIL"

    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail)
    })

    print(f"[{status}] {name}")

    if not condition:
        raise ValueError(
            f"{name}: {detail}"
        )


def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    print(
        f"Loaded: {path.name} | "
        f"{len(df):,} rows"
    )

    return df


def require_columns(df, columns, name):

    missing = set(columns) - set(df.columns)

    validate(
        not missing,
        f"{name} required columns",
        sorted(missing)
    )


def parse_boolean(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False
        })
    )

    if values.isna().any():
        raise ValueError(
            f"Invalid boolean values: {series.name}"
        )

    return values.astype(bool)


def time_to_minutes(value):

    parts = str(value).strip().split(":")

    if len(parts) < 2:
        raise ValueError(
            f"Invalid time: {value}"
        )

    hour = int(parts[0])
    minute = int(parts[1])

    if not 0 <= hour <= 23:
        raise ValueError(value)

    if not 0 <= minute <= 59:
        raise ValueError(value)

    return hour * 60 + minute


def in_time_window(minutes, start, end):

    start = time_to_minutes(start)
    end = time_to_minutes(end)

    if start < end:
        return (
            (minutes >= start)
            & (minutes < end)
        )

    if start > end:
        return (
            (minutes >= start)
            | (minutes < end)
        )

    return minutes == start


# ============================================================
# CHECK PREVIOUS TECHNICAL AUDIT
# ============================================================

def check_previous_audit():

    path = (
        METADATA_DIR
        / "data_quality_audit_report.json"
    )

    report = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    validate(
        report["technical_status"] == "PASS",
        "Previous technical audit"
    )

    validate(
        report["counts"]["FAIL"] == 0,
        "No unresolved technical failures"
    )

    source_status = report.get(
        "source_audit_status",
        "PENDING"
    )

    print(
        "Source audit status:",
        source_status
    )

    return source_status


# ============================================================
# 1. ENVIRONMENTAL BASE
# ============================================================

def build_environmental_base():

    weather = read_csv(
        ENVIRONMENTAL_DIR / "hourly_weather.csv"
    )

    required = [
        "timestamp",
        "temperature_c",
        "humidity_pct",
        "apparent_temperature_c",
        "precipitation_mm",
        "rain_mm",
        "weather_code",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "solar_radiation_wm2",
        "source_id"
    ]

    require_columns(
        weather,
        required,
        "Environmental"
    )

    weather["timestamp"] = pd.to_datetime(
        weather["timestamp"],
        errors="raise"
    )

    validate(
        len(weather) == EXPECTED_HOURS,
        "Expected hourly weather records",
        len(weather)
    )

    validate(
        weather["timestamp"].is_unique,
        "Unique weather timestamps"
    )

    weather = (
        weather.sort_values("timestamp")
        .reset_index(drop=True)
    )

    expected = pd.date_range(
        start=START_DATE,
        end=f"{END_DATE} 23:00:00",
        freq="h"
    )

    validate(
        pd.DatetimeIndex(
            weather["timestamp"]
        ).equals(expected),
        "Complete hourly timeline"
    )

    if "timezone" in weather.columns:

        validate(
            weather["timezone"].eq(
                TIMEZONE
            ).all(),
            "Weather timezone consistency"
        )

    if "is_taxi_demand" in weather.columns:

        validate(
            not parse_boolean(
                weather["is_taxi_demand"]
            ).any(),
            "Weather is not taxi demand"
        )

    weather = weather.rename(columns={
        "source_id": "environmental_source_id",
        "data_type": "environmental_data_type"
    })

    weather = weather.drop(
        columns=["is_taxi_demand"],
        errors="ignore"
    )

    # Rebuild calendar columns consistently.

    weather["date"] = (
        weather["timestamp"].dt.normalize()
    )

    weather["year"] = (
        weather["timestamp"].dt.year
    )

    weather["month"] = (
        weather["timestamp"].dt.month
    )

    weather["day"] = (
        weather["timestamp"].dt.day
    )

    weather["hour"] = (
        weather["timestamp"].dt.hour
    )

    weather["day_of_week"] = (
        weather["timestamp"].dt.day_of_week
    )

    weather["day_name"] = (
        weather["timestamp"].dt.day_name()
    )

    weather["minute_of_day"] = (
        weather["hour"] * 60
    )

    weather["timezone"] = TIMEZONE

    weather["weather_spatial_scope"] = (
        "Shared Doha reference grid"
    )

    weather["weather_information_type"] = (
        "Retrospective reanalysis"
    )

    return weather


# ============================================================
# 2. TEMPORAL CONTEXT
# ============================================================

def add_temporal_context(df):

    calendar = read_csv(
        TEMPORAL_DIR / "weekly_calendar.csv"
    )

    require_columns(
        calendar,
        ["day_of_week"],
        "Weekly calendar"
    )

    validate(
        calendar["day_of_week"].is_unique,
        "Unique weekly calendar keys"
    )

    validate(
        set(calendar["day_of_week"]) == set(range(7)),
        "Complete weekly calendar"
    )

    calendar_columns = [
        "day_of_week"
    ]

    if "private_workday_possible" in calendar.columns:

        calendar = calendar.rename(columns={
            "private_workday_possible":
                "is_saturday_private_work_exception"
        })

        calendar_columns.append(
            "is_saturday_private_work_exception"
        )

    if "source_id" in calendar.columns:

        calendar = calendar.rename(columns={
            "source_id": "weekly_calendar_source_id"
        })

        calendar_columns.append(
            "weekly_calendar_source_id"
        )

    for column in [
        "exception_source_id",
        "school_source_id"
    ]:

        if column in calendar.columns:
            calendar_columns.append(column)

    df = df.merge(
        calendar[calendar_columns],
        on="day_of_week",
        how="left",
        validate="many_to_one"
    )

    # Qatar standard Sunday-Thursday workweek.

    df["is_weekend"] = (
        df["day_of_week"].isin([4, 5])
    )

    df["is_standard_workday"] = (
        ~df["is_weekend"]
    )

    df["is_friday"] = (
        df["day_of_week"] == 4
    )

    df["is_saturday"] = (
        df["day_of_week"] == 5
    )

    if "is_saturday_private_work_exception" in df.columns:

        df["is_saturday_private_work_exception"] = (
            parse_boolean(
                df["is_saturday_private_work_exception"]
            )
        )

        validate(
            (
                df["is_saturday_private_work_exception"]
                == df["is_saturday"]
            ).all(),
            "Saturday exception flag semantics"
        )

    # Historical traffic peak windows.
    # These are contextual indicators, not demand observations.

    peaks = read_csv(
        TEMPORAL_DIR / "traffic_peak_hours.csv"
    )

    require_columns(
        peaks,
        [
            "period_id",
            "start_time",
            "end_time",
            "source_id"
        ],
        "Traffic peak hours"
    )

    peak_mapping = {
        "TP001": "is_morning_traffic_peak",
        "TP002": "is_midday_traffic_peak",
        "TP003": "is_evening_traffic_peak",
        "TP004": "is_workday_evening_congestion"
    }

    for period_id, column in peak_mapping.items():

        selected = peaks.loc[
            peaks["period_id"] == period_id
        ]

        validate(
            len(selected) == 1,
            f"Traffic period {period_id}"
        )

        row = selected.iloc[0]

        mask = in_time_window(
            df["minute_of_day"],
            row["start_time"],
            row["end_time"]
        )

        if period_id == "TP004":

            mask = (
                mask
                & df["is_standard_workday"]
            )

        df[column] = mask

        df[f"{column}_source_id"] = (
            row["source_id"]
        )

    df["is_traffic_peak"] = (
        df[
            [
                "is_morning_traffic_peak",
                "is_midday_traffic_peak",
                "is_evening_traffic_peak"
            ]
        ].any(axis=1)
    )

    # Typical normal-period working schedules.

    working = read_csv(
        TEMPORAL_DIR / "working_hours.csv"
    )

    work_mapping = {
        "WH001": "typical_public_work_window",
        "WH002": "typical_private_work_window",
        "WH003": "typical_private_split_morning",
        "WH004": "typical_private_split_evening"
    }

    for schedule_id, column in work_mapping.items():

        selected = working.loc[
            working["schedule_id"] == schedule_id
        ]

        validate(
            len(selected) == 1,
            f"Working schedule {schedule_id}"
        )

        row = selected.iloc[0]

        df[column] = (
            in_time_window(
                df["minute_of_day"],
                row["start_time"],
                row["end_time"]
            )
            & df["is_standard_workday"]
        )

        df[f"{column}_source_id"] = (
            row["source_id"]
        )

    # School schedules are kept as a single-school proxy.
    # Actual attendance and school holiday dates are unknown.

    school = read_csv(
        TEMPORAL_DIR / "school_hours.csv"
    )

    validate(
        len(school) == 12,
        "School schedule inventory"
    )

    school_source_ids = sorted(
        school["source_id"].unique()
    )

    df["school_schedule_source_ids"] = (
        "|".join(school_source_ids)
    )

    df["school_schedule_scope"] = (
        "Single institution schedule proxy"
    )

    df["is_school_schedule_day"] = (
        df["is_standard_workday"]
    )

    df["temporal_context_type"] = (
        "Historical and typical schedule proxies"
    )

    return df


# ============================================================
# 3. CULTURAL CONTEXT
# ============================================================

def add_cultural_context(df):

    prayer = read_csv(
        CULTURAL_DIR / "prayer_times.csv"
    )

    require_columns(
        prayer,
        [
            "date",
            "fajr",
            "sunrise",
            "dhuhr",
            "asr",
            "sunset",
            "maghrib",
            "isha",
            "imsak",
            "is_ramadan",
            "ramadan_day",
            "source_id"
        ],
        "Prayer calendar"
    )

    prayer["date"] = pd.to_datetime(
        prayer["date"],
        errors="raise"
    ).dt.normalize()

    validate(
        prayer["date"].is_unique,
        "Unique prayer calendar dates"
    )

    prayer = prayer.rename(columns={
        "source_id": "prayer_source_id",
        "calendar_source_id":
            "ramadan_calendar_source_id",
        "data_type": "prayer_data_type"
    })

    prayer_columns = [
        "date",
        "fajr",
        "sunrise",
        "dhuhr",
        "asr",
        "sunset",
        "maghrib",
        "isha",
        "imsak",
        "is_ramadan",
        "ramadan_day",
        "prayer_source_id"
    ]

    for column in [
        "ramadan_calendar_source_id",
        "prayer_data_type",
        "calculation_method"
    ]:

        if column in prayer.columns:
            prayer_columns.append(column)

    df = df.merge(
        prayer[prayer_columns],
        on="date",
        how="left",
        validate="many_to_one"
    )

    validate(
        df["prayer_source_id"].notna().all(),
        "Complete prayer calendar merge"
    )

    df["is_ramadan"] = parse_boolean(
        df["is_ramadan"]
    )

    ramadan = read_csv(
        CULTURAL_DIR / "ramadan_calendar.csv"
    )

    expected_ramadan = pd.Series(
        False,
        index=df.index
    )

    for _, row in ramadan.iterrows():

        start = pd.Timestamp(row["start_date"])
        end = pd.Timestamp(row["end_date"])

        expected_ramadan |= (
            df["date"].between(start, end)
        )

    validate(
        df["is_ramadan"].eq(
            expected_ramadan
        ).all(),
        "Ramadan calendar reconciliation"
    )

    # Public holiday context.
    # National holidays and public-sector leave are distinct.

    holidays = read_csv(
        CULTURAL_DIR / "public_holidays.csv"
    )

    df["is_listed_holiday"] = False
    df["is_national_holiday"] = False
    df["is_public_sector_holiday"] = False

    df["holiday_name"] = "None"
    df["holiday_source_id"] = "Not applicable"

    for _, row in holidays.iterrows():

        start = pd.Timestamp(row["start_date"])
        end = pd.Timestamp(row["end_date"])

        mask = df["date"].between(
            start,
            end
        )

        validate(
            not (
                mask & df["is_listed_holiday"]
            ).any(),
            f"Non-overlapping holiday {row['holiday_name']}"
        )

        df.loc[
            mask, "is_listed_holiday"
        ] = True

        df.loc[
            mask, "holiday_name"
        ] = row["holiday_name"]

        df.loc[
            mask, "holiday_source_id"
        ] = row["source_id"]

        scope = str(
            row["sector_scope"]
        ).strip().lower()

        if scope == "national holiday":

            df.loc[
                mask, "is_national_holiday"
            ] = True

        elif scope == "public sector":

            df.loc[
                mask, "is_public_sector_holiday"
            ] = True

        else:
            raise ValueError(
                f"Unknown holiday scope: {scope}"
            )

    # Public-sector holiday includes national holidays.

    df["is_public_sector_day_off"] = (
        df["is_national_holiday"]
        | df["is_public_sector_holiday"]
    )

    # Ramadan working schedules.

    schedules = read_csv(
        CULTURAL_DIR / "ramadan_working_hours.csv"
    )

    df["is_ramadan_public_work_window"] = False

    df["ramadan_public_work_source_id"] = (
        "Not applicable"
    )

    df["ramadan_private_daily_max_hours"] = 0

    df["ramadan_private_work_source_id"] = (
        "Not applicable"
    )

    for year in sorted(df["year"].unique()):

        yearly = schedules.loc[
            schedules["year"] == year
        ]

        public = yearly.loc[
            yearly["start_time"].notna()
            & yearly["end_time"].notna()
        ]

        private = yearly.loc[
            yearly["start_time"].isna()
            & yearly["end_time"].isna()
        ]

        validate(
            len(public) == 1,
            f"Ramadan public schedule {year}"
        )

        validate(
            len(private) == 1,
            f"Ramadan private legal limit {year}"
        )

        public_row = public.iloc[0]
        private_row = private.iloc[0]

        ramadan_mask = (
            (df["year"] == year)
            & df["is_ramadan"]
        )

        public_mask = (
            ramadan_mask
            & df["is_standard_workday"]
            & ~df["is_public_sector_day_off"]
            & in_time_window(
                df["minute_of_day"],
                public_row["start_time"],
                public_row["end_time"]
            )
        )

        df.loc[
            public_mask,
            "is_ramadan_public_work_window"
        ] = True

        df.loc[
            ramadan_mask,
            "ramadan_public_work_source_id"
        ] = public_row["source_id"]

        df.loc[
            ramadan_mask,
            "ramadan_private_daily_max_hours"
        ] = private_row["daily_working_hours"]

        df.loc[
            ramadan_mask,
            "ramadan_private_work_source_id"
        ] = private_row["source_id"]

    # Normal public work window excludes Ramadan and holidays.

    df["is_normal_public_work_window"] = (
        df["typical_public_work_window"]
        & ~df["is_ramadan"]
        & ~df["is_public_sector_day_off"]
    )

    df["is_contextual_public_work_window"] = (
        df["is_normal_public_work_window"]
        | df["is_ramadan_public_work_window"]
    )

    df["prayer_information_type"] = (
        "Calculated prayer timetable"
    )

    df["cultural_context_type"] = (
        "Calendar and schedule context"
    )

    return df


# ============================================================
# 4. GEOGRAPHICAL CONTEXT
# ============================================================

def add_geographical_context(df):

    zones = read_csv(
        GEOGRAPHICAL_DIR / "zone_poi_profiles.csv"
    )

    require_columns(
        zones,
        [
            "zone_name",
            "area_km2",
            "total_unique_osm_objects",
            "poi_density_per_km2",
            "source_id"
        ],
        "Geographical profiles"
    )

    validate(
        len(zones) == EXPECTED_ZONES,
        "Expected geographical zones"
    )

    validate(
        zones["zone_name"].is_unique,
        "Unique zone names"
    )

    validate(
        set(zones["zone_name"]) == EXPECTED_ZONES_NAMES,
        "Expected research zone names"
    )

    # Preserve existing zone IDs where available.

    if "zone_id" not in zones.columns:

        metadata = read_csv(
            GEOGRAPHICAL_DIR / "zone_metadata.csv"
        )

        require_columns(
            metadata,
            ["zone_id", "zone_name"],
            "Zone metadata"
        )

        zones = zones.merge(
            metadata[["zone_id", "zone_name"]],
            on="zone_name",
            how="left",
            validate="one_to_one"
        )

    validate(
        zones["zone_id"].notna().all()
        and zones["zone_id"].is_unique,
        "Unique zone identifiers"
    )

    zones = zones.rename(columns={
        "source_id": "geographical_source_id",
        "data_type": "geographical_data_type"
    })

    zones = zones.drop(
        columns=["is_taxi_demand"],
        errors="ignore"
    )

    # Prevent ambiguous column names.

    overlapping = (
        set(df.columns)
        & set(zones.columns)
    )

    zones = zones.rename(columns={
        column: f"geo_{column}"
        for column in overlapping
    })

    zones["geography_is_static_context"] = True
    zones["geography_is_historical"] = False
    zones["geofence_is_official"] = False

    zones["geography_information_type"] = (
        "December 2026 OSM snapshot"
    )

    # Every hourly record is combined with all five zones.

    df = df.merge(
        zones,
        how="cross"
    )

    return df


# ============================================================
# 5. DATA PROVENANCE
# ============================================================

def add_provenance(df, source_status):
    
    df = df.copy()

    df["is_taxi_demand"] = False

    df["context_dataset_type"] = (
        "Research scenario context"
    )

    df["source_audit_status"] = (
        source_status
    )

    df["is_operational_forecast"] = False

    df["is_validated_demand_model"] = False

    return df
    


# ============================================================
# 6. FINAL VALIDATION
# ============================================================

def validate_final_dataset(df):

    validate(
        len(df) == EXPECTED_ROWS,
        "Expected unified row count",
        len(df)
    )

    validate(
        df["timestamp"].nunique() == EXPECTED_HOURS,
        "Expected unique timestamps"
    )

    validate(
        df["zone_id"].nunique() == EXPECTED_ZONES,
        "Expected unique zone IDs"
    )

    validate(
        not df.duplicated(
            subset=["timestamp", "zone_id"]
        ).any(),
        "Unique timestamp-zone primary key"
    )

    validate(
        not df.duplicated().any(),
        "No duplicate complete rows"
    )

    hourly_counts = df.groupby(
        "timestamp"
    ).size()

    validate(
        hourly_counts.eq(EXPECTED_ZONES).all(),
        "Five zones per timestamp"
    )

    zone_counts = df.groupby(
        "zone_id"
    ).size()

    validate(
        zone_counts.eq(EXPECTED_HOURS).all(),
        "Complete hourly coverage per zone"
    )

    validate(
        df["date"].nunique() == 699,
        "Expected daily coverage"
    )

    validate(
        df["timezone"].eq(TIMEZONE).all(),
        "Consistent timezone"
    )

    missing = df.isna().sum()

    missing = missing[
        missing > 0
    ]

    validate(
        missing.empty,
        "No missing unified values",
        missing.to_dict()
    )

    numeric = df.select_dtypes(
        include="number"
    )

    validate(
        np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all(),
        "Finite numeric values"
    )

    validate(
        not df["is_taxi_demand"].any(),
        "No actual taxi demand claims"
    )

    validate(
        "demand_count" not in df.columns,
        "Demand target not generated"
    )

    validate(
        df["geography_is_static_context"].all(),
        "Static geography provenance"
    )

    validate(
        not df["geography_is_historical"].any(),
        "No historical geography claims"
    )

    validate(
        not df["geofence_is_official"].any(),
        "No official geofence claims"
    )

    validate(
        df["is_weekend"].eq(
            df["day_of_week"].isin([4, 5])
        ).all(),
        "Qatar weekend consistency"
    )

    validate(
        df["is_ramadan"].sum()
        == 59 * 24 * EXPECTED_ZONES,
        "Expected Ramadan zone-hour records"
    )

    weather_columns = [
        "temperature_c",
        "humidity_pct",
        "apparent_temperature_c",
        "precipitation_mm",
        "rain_mm",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "solar_radiation_wm2"
    ]

    shared_weather = df.groupby(
        "timestamp"
    )[weather_columns].nunique()

    validate(
        shared_weather.eq(1).all().all(),
        "Shared weather reference across zones"
    )

    validate(
        not (
            df["is_normal_public_work_window"]
            & df["is_ramadan_public_work_window"]
        ).any(),
        "Normal and Ramadan work windows separated"
    )

    validate(
        not (
            df["is_contextual_public_work_window"]
            & df["is_public_sector_day_off"]
        ).any(),
        "Public work and holiday consistency"
    )

    return df


# ============================================================
# 7. DATA DICTIONARY
# ============================================================

def create_data_dictionary(df):

    records = []

    for column in df.columns:

        records.append({
            "column_name": column,
            "data_type": str(df[column].dtype),
            "missing_values": int(
                df[column].isna().sum()
            ),
            "unique_values": int(
                df[column].nunique()
            ),
            "example_value": str(
                df[column].iloc[0]
            )
        })

    dictionary = pd.DataFrame(records)

    dictionary.to_csv(
        DICTIONARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 8. SAVE DATA AND REPORT
# ============================================================

def save_outputs(df, source_status):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = (
        df.sort_values(
            ["timestamp", "zone_id"]
        )
        .reset_index(drop=True)
    )

    first_columns = [
        "timestamp",
        "zone_id",
        "zone_name",
        "date",
        "year",
        "month",
        "day",
        "hour",
        "day_of_week",
        "day_name"
    ]

    remaining_columns = [
        column
        for column in df.columns
        if column not in first_columns
    ]

    df = df[
        first_columns + remaining_columns
    ]

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    df.to_parquet(
        OUTPUT_PARQUET,
        index=False,
        compression="snappy"
    )

    create_data_dictionary(df)

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_status": "PASS",

        "source_audit_status": source_status,

        "dataset_name": (
            "Unified Qatar Context Dataset"
        ),

        "total_rows": len(df),

        "total_columns": len(df.columns),

        "unique_timestamps": int(
            df["timestamp"].nunique()
        ),

        "unique_days": int(
            df["date"].nunique()
        ),

        "zone_count": int(
            df["zone_id"].nunique()
        ),

        "start_timestamp": str(
            df["timestamp"].min()
        ),

        "end_timestamp": str(
            df["timestamp"].max()
        ),

        "timezone": TIMEZONE,

        "primary_key": [
            "timestamp",
            "zone_id"
        ],

        "duplicate_primary_keys": int(
            df.duplicated(
                ["timestamp", "zone_id"]
            ).sum()
        ),

        "missing_values": int(
            df.isna().sum().sum()
        ),

        "records_by_zone": {
            str(key): int(value)
            for key, value in (
                df.groupby("zone_name")
                .size()
                .items()
            )
        },

        "records_by_year": {
            str(key): int(value)
            for key, value in (
                df.groupby("year")
                .size()
                .items()
            )
        },

        "ramadan_records": int(
            df["is_ramadan"].sum()
        ),

        "weekend_records": int(
            df["is_weekend"].sum()
        ),

        "national_holiday_records": int(
            df["is_national_holiday"].sum()
        ),

        "public_sector_holiday_records": int(
            df["is_public_sector_holiday"].sum()
        ),

        "actual_taxi_demand": False,

        "synthetic_demand_generated": False,

        "operational_forecast": False,

        "historical_geography": False,

        "official_geofences": False,

        "csv_size_mb": round(
            OUTPUT_CSV.stat().st_size / 1024**2,
            3
        ),

        "parquet_size_mb": round(
            OUTPUT_PARQUET.stat().st_size / 1024**2,
            3
        ),

        "validation_checks": checks,

        "limitations": [
            "Independent source audit is not fully closed.",
            "Current OSM geography is static scenario context.",
            "OSM coverage completeness is not verified.",
            "OSM object counts are not passenger counts.",
            "One Doha weather reference is shared across zones.",
            "Weather reanalysis is retrospective.",
            "Historical traffic windows are scenario proxies.",
            "Typical working hours are not actual attendance.",
            "School schedule represents one institution.",
            "Private-sector legal hours are not shift times.",
            "Holiday scope does not represent all employers.",
            "Hourly flags use the start of each hour.",
            "Zero Ramadan legal hours outside Ramadan means not applicable.",
            "No actual taxi demand observations are included.",
            "Redistribution permissions require source-specific review."
        ]
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("UNIFIED DATASET SUMMARY")
    print("=" * 65)

    print("Rows:", f"{len(df):,}")
    print("Columns:", len(df.columns))
    print("Zones:", df["zone_id"].nunique())
    print("Missing values:", report["missing_values"])

    print("\nRECORDS BY ZONE")

    print(
        df.groupby("zone_name")
        .size()
        .to_string()
    )

    print("\nRECORDS BY YEAR")

    print(
        df.groupby("year")
        .size()
        .to_string()
    )

    print("\nOUTPUT FILES")

    print(OUTPUT_CSV)
    print(OUTPUT_PARQUET)
    print(DICTIONARY_PATH)
    print(REPORT_PATH)

    print("\n" + "=" * 65)
    print("UNIFIED QATAR CONTEXT: SUCCESS")
    print("=" * 65)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    checks.clear()

    print("=" * 65)
    print("BUILD UNIFIED QATAR CONTEXT DATASET")
    print("=" * 65)

    source_status = check_previous_audit()

    print("\nSTEP 1: ENVIRONMENTAL BASE")
    df = build_environmental_base()

    print("\nSTEP 2: TEMPORAL CONTEXT")
    df = add_temporal_context(df)

    print("\nSTEP 3: CULTURAL CONTEXT")
    df = add_cultural_context(df)

    print("\nSTEP 4: GEOGRAPHICAL CONTEXT")
    df = add_geographical_context(df)

    print("\nSTEP 5: DATA PROVENANCE")
    df = add_provenance(
        df,
        source_status
    )

    print("\nSTEP 6: FINAL VALIDATION")
    df = validate_final_dataset(df)

    print("\nSTEP 7: SAVE OUTPUTS")
    save_outputs(
        df,
        source_status
    )


if __name__ == "__main__":
    main()
