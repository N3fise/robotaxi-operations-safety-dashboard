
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

INPUT_PATH = (
    PROCESSED_DIR / "unified_qatar_context.parquet"
)

OUTPUT_PATH = (
    PROCESSED_DIR / "qatar_context_features.parquet"
)

REPORT_PATH = (
    METADATA_DIR / "feature_engineering_report.json"
)

DICTIONARY_PATH = (
    METADATA_DIR / "feature_dictionary.csv"
)

GROUPS_PATH = (
    METADATA_DIR / "feature_groups.json"
)

EXPECTED_ROWS = 83880
EXPECTED_ZONES = 5
EXPECTED_HOURS = 16776

TIMEZONE = "Asia/Qatar"

# Exploratory scenario thresholds.
# These are NOT official vehicle safety limits.

THRESHOLDS = {
    "hot_temperature_c": 35,
    "extreme_temperature_c": 40,
    "high_thermal_load_c": 40,
    "very_high_thermal_load_c": 45,
    "high_humidity_pct": 70,
    "strong_wind_kmh": 30,
    "strong_gust_kmh": 50,
    "pre_iftar_minutes": 90,
    "post_iftar_minutes": 120,
    "school_arrival_before_minutes": 45,
    "school_departure_after_minutes": 60
}

checks = []
feature_groups = {}
feature_descriptions = {}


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


def require_columns(df, columns, name):

    missing = set(columns) - set(df.columns)

    validate(
        not missing,
        f"{name} required columns",
        sorted(missing)
    )


def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def to_minutes(value):

    hour, minute = map(
        int,
        str(value).strip().split(":")[:2]
    )

    if not 0 <= hour <= 23:
        raise ValueError(value)

    if not 0 <= minute <= 59:
        raise ValueError(value)

    return hour * 60 + minute


def series_to_minutes(series):

    return series.map(to_minutes)


def overlap_ratio(hour_start, start, end):

    hour_start = np.asarray(hour_start)
    start = np.asarray(start)
    end = np.asarray(end)

    hour_end = hour_start + 60

    normal_overlap = np.maximum(
        0,
        np.minimum(hour_end, end)
        - np.maximum(hour_start, start)
    )

    midnight_first = np.maximum(
        0,
        np.minimum(hour_end, 1440)
        - np.maximum(hour_start, start)
    )

    midnight_second = np.maximum(
        0,
        np.minimum(hour_end, end)
        - np.maximum(hour_start, 0)
    )

    overlap = np.where(
        end >= start,
        normal_overlap,
        midnight_first + midnight_second
    )

    return np.clip(
        overlap / 60.0,
        0,
        1
    )

def circular_distance(minutes, event_minutes):

    return (
        (minutes - event_minutes + 720)
        % 1440
    ) - 720


def register_features(
    df,
    features,
    group,
    descriptions=None
):

    overlap = (
        set(features)
        & set(df.columns)
    )

    validate(
        not overlap,
        f"{group} new feature names",
        sorted(overlap)
    )

    new_df = pd.DataFrame(
        features,
        index=df.index
    )

    feature_groups[group] = list(
        new_df.columns
    )

    descriptions = descriptions or {}

    for column in new_df.columns:

        feature_descriptions[column] = {
            "group": group,
            "description": descriptions.get(
                column,
                column.replace("_", " ")
            )
        }

    result = pd.concat(
        [df, new_df],
        axis=1
    ).copy()

    print(
        f"Created {len(new_df.columns)} "
        f"{group} features"
    )

    return result


# ============================================================
# 1. LOAD UNIFIED CONTEXT
# ============================================================

def load_context():

    report_path = (
        METADATA_DIR
        / "unified_context_validation_report.json"
    )

    report = json.loads(
        report_path.read_text(
            encoding="utf-8-sig"
        )
    )

    validate(
        report["validation_status"] == "PASS",
        "Previous unified dataset validation"
    )

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_parquet(INPUT_PATH)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.normalize()

    df = (
        df.sort_values(
            ["timestamp", "zone_id"]
        )
        .reset_index(drop=True)
    )

    validate(
        len(df) == EXPECTED_ROWS,
        "Expected input rows",
        len(df)
    )

    validate(
        df["zone_id"].nunique()
        == EXPECTED_ZONES,
        "Expected input zones"
    )

    validate(
        df["timestamp"].nunique()
        == EXPECTED_HOURS,
        "Expected input hours"
    )

    validate(
        not df.duplicated(
            ["timestamp", "zone_id"]
        ).any(),
        "Unique input primary keys"
    )

    validate(
        df["timezone"].eq(TIMEZONE).all(),
        "Input timezone consistency"
    )

    validate(
        not df["is_taxi_demand"].any(),
        "Input contains no actual taxi demand"
    )

    validate(
        not df.isna().any().any(),
        "Input contains no missing values"
    )

    print(
        f"Loaded context: "
        f"{len(df):,} rows | "
        f"{len(df.columns)} columns"
    )

    return df, report


# ============================================================
# 2. TEMPORAL FEATURE ENGINEERING
# ============================================================

def add_temporal_features(df):

    require_columns(
        df,
        [
            "hour",
            "month",
            "day_of_week",
            "minute_of_day",
            "is_standard_workday",
            "is_weekend",
            "is_ramadan",
            "is_public_sector_day_off",
            "is_school_schedule_day"
        ],
        "Temporal"
    )

    features = {}

    # Cyclical encoding.

    features["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    features["weekday_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    features["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    # Historical traffic windows.
    # Use hourly overlap rather than only hour start.

    peaks = read_csv(
        RAW_DIR
        / "temporal"
        / "traffic_peak_hours.csv"
    )

    peak_mapping = {
        "TP001": "morning_peak_overlap_ratio",
        "TP002": "midday_peak_overlap_ratio",
        "TP003": "evening_peak_overlap_ratio",
        "TP004": "workday_congestion_overlap_ratio"
    }

    for period_id, name in peak_mapping.items():

        selected = peaks.loc[
            peaks["period_id"] == period_id
        ]

        validate(
            len(selected) == 1,
            f"Traffic window {period_id}"
        )

        row = selected.iloc[0]

        ratio = overlap_ratio(
            df["minute_of_day"],
            to_minutes(row["start_time"]),
            to_minutes(row["end_time"])
        )

        if period_id == "TP004":

            ratio = (
                ratio
                * df["is_standard_workday"]
            )

        features[name] = ratio

    features["traffic_peak_overlap_ratio"] = (
        np.maximum.reduce([
            features["morning_peak_overlap_ratio"],
            features["midday_peak_overlap_ratio"],
            features["evening_peak_overlap_ratio"]
        ])
    )

    # Standard commute scenario.
    # Ramadan commute is treated separately.

    normal_workday = (
        df["is_standard_workday"]
        & ~df["is_ramadan"]
        & ~df["is_public_sector_day_off"]
    )

    features["is_morning_commute_window"] = (
        normal_workday
        & (
            features["morning_peak_overlap_ratio"]
            > 0
        )
    )

    features["is_evening_commute_window"] = (
        normal_workday
        & (
            features["evening_peak_overlap_ratio"]
            > 0
        )
    )

    # Typical normal working schedules.

    working = read_csv(
        RAW_DIR
        / "temporal"
        / "working_hours.csv"
    )

    work_mapping = {
        "WH001": "normal_public_work_overlap_ratio",
        "WH002": "normal_private_work_overlap_ratio",
        "WH003": "private_split_morning_overlap_ratio",
        "WH004": "private_split_evening_overlap_ratio"
    }

    for schedule_id, name in work_mapping.items():

        selected = working.loc[
            working["schedule_id"] == schedule_id
        ]

        validate(
            len(selected) == 1,
            f"Normal work window {schedule_id}"
        )

        row = selected.iloc[0]

        ratio = overlap_ratio(
            df["minute_of_day"],
            to_minutes(row["start_time"]),
            to_minutes(row["end_time"])
        )

        if schedule_id == "WH001":

            applicable = normal_workday

        else:

            # Do not assume public-sector leave
            # applies to every private employer.

            applicable = (
                df["is_standard_workday"]
                & ~df["is_ramadan"]
                & ~df["is_national_holiday"]
            )

        features[name] = ratio * applicable

    # Single-school schedule proxy.

    school = read_csv(
        RAW_DIR
        / "temporal"
        / "school_hours.csv"
    )

    arrival_rows = school.loc[
        school["activity"]
        .astype(str)
        .str.contains(
            "gates open",
            case=False,
            regex=False
        )
    ]

    validate(
        not arrival_rows.empty,
        "School gate opening records"
    )

    arrival_start = min(
        arrival_rows["start_time"].map(
            to_minutes
        )
    )

    # Derive a conservative arrival scenario
    # around the published gate opening.

    school_arrival_start = (
        arrival_start
        - THRESHOLDS[
            "school_arrival_before_minutes"
        ]
    )

    school_arrival_end = (
        arrival_start + 45
    )

    # Published last lesson end: 13:55.
    # Explicit scenario parameter based on
    # the collected Doha College timetable.

    school_departure_start = to_minutes(
        "13:55"
    )

    school_departure_end = (
        school_departure_start
        + THRESHOLDS[
            "school_departure_after_minutes"
        ]
    )

    school_proxy_day = (
        df["is_school_schedule_day"]
        & ~df["is_national_holiday"]
    )

    features["school_arrival_overlap_ratio"] = (
        overlap_ratio(
            df["minute_of_day"],
            school_arrival_start,
            school_arrival_end
        )
        * school_proxy_day
    )

    features["school_departure_overlap_ratio"] = (
        overlap_ratio(
            df["minute_of_day"],
            school_departure_start,
            school_departure_end
        )
        * school_proxy_day
    )

    features["is_school_arrival_window"] = (
        features["school_arrival_overlap_ratio"]
        > 0
    )

    features["is_school_departure_window"] = (
        features["school_departure_overlap_ratio"]
        > 0
    )

    features["is_night_time"] = (
        (df["hour"] >= 22)
        | (df["hour"] < 6)
    )

    features["is_daytime"] = (
        (df["hour"] >= 6)
        & (df["hour"] < 18)
    )

    features["is_evening_time"] = (
        (df["hour"] >= 18)
        & (df["hour"] < 22)
    )

    descriptions = {
        "traffic_peak_overlap_ratio":
            "Maximum hourly overlap with historical traffic windows.",
        "is_morning_commute_window":
            "Normal-period morning commute scenario proxy.",
        "is_evening_commute_window":
            "Normal-period evening commute scenario proxy.",
        "school_arrival_overlap_ratio":
            "Single-school arrival scenario overlap; not actual attendance.",
        "school_departure_overlap_ratio":
            "Single-school departure scenario overlap; not actual attendance."
    }

    return register_features(
        df,
        features,
        "temporal",
        descriptions
    )


# ============================================================
# 3. CULTURAL FEATURE ENGINEERING
# ============================================================

def add_cultural_features(df):

    require_columns(
        df,
        [
            "maghrib",
            "fajr",
            "isha",
            "is_ramadan",
            "ramadan_day",
            "minute_of_day",
            "holiday_name",
            "is_listed_holiday",
            "is_standard_workday",
            "is_public_sector_day_off"
        ],
        "Cultural"
    )

    features = {}

    maghrib_minutes = series_to_minutes(
        df["maghrib"]
    )

    fajr_minutes = series_to_minutes(
        df["fajr"]
    )

    isha_minutes = series_to_minutes(
        df["isha"]
    )

    # Daily Maghrib distance is meaningful all year.
    # Iftar-specific indicators apply only in Ramadan.

    features["maghrib_minute_of_day"] = (
        maghrib_minutes
    )

    features["fajr_minute_of_day"] = (
        fajr_minutes
    )

    features["isha_minute_of_day"] = (
        isha_minutes
    )

    features["minutes_to_maghrib"] = (
        maghrib_minutes
        - df["minute_of_day"]
    )

    # Outside Ramadan, zero is an explicit
    # not-applicable encoding.

    features["minutes_to_iftar"] = np.where(
        df["is_ramadan"],
        features["minutes_to_maghrib"],
        0
    )

    features["is_iftar_context_applicable"] = (
        df["is_ramadan"]
    )

    features["pre_iftar_overlap_ratio"] = (
        overlap_ratio(
            df["minute_of_day"],
            maghrib_minutes
            - THRESHOLDS["pre_iftar_minutes"],
            maghrib_minutes
        )
        * df["is_ramadan"]
    )

    features["post_iftar_overlap_ratio"] = (
        overlap_ratio(
            df["minute_of_day"],
            maghrib_minutes,
            maghrib_minutes
            + THRESHOLDS["post_iftar_minutes"]
        )
        * df["is_ramadan"]
    )

    features["is_pre_iftar_window"] = (
        features["pre_iftar_overlap_ratio"]
        > 0
    )

    features["is_post_iftar_window"] = (
        features["post_iftar_overlap_ratio"]
        > 0
    )

    features["is_ramadan_night"] = (
        df["is_ramadan"]
        & (
            (
                df["minute_of_day"]
                >= maghrib_minutes
            )
            | (
                df["minute_of_day"]
                < fajr_minutes
            )
        )
    )

    features["is_ramadan_fasting_window"] = (
        df["is_ramadan"]
        & (
            df["minute_of_day"]
            >= fajr_minutes
        )
        & (
            df["minute_of_day"]
            < maghrib_minutes
        )
    )

    # Ramadan progress uses actual calendar duration.

    ramadan_calendar = read_csv(
        RAW_DIR
        / "cultural"
        / "ramadan_calendar.csv"
    )

    duration_map = (
        ramadan_calendar
        .set_index("year")["duration_days"]
        .to_dict()
    )

    duration = df["year"].map(
        duration_map
    )

    validate(
        duration.notna().all(),
        "Ramadan duration mapping"
    )

    features["ramadan_progress"] = np.where(
        df["is_ramadan"],
        df["ramadan_day"] / duration,
        0.0
    )

    features["is_ramadan_first_ten_days"] = (
        df["is_ramadan"]
        & df["ramadan_day"].between(1, 10)
    )

    features["is_ramadan_last_ten_days"] = (
        df["is_ramadan"]
        & (
            df["ramadan_day"]
            > duration - 10
        )
    )

    # Holiday leave periods, not exact religious
    # festival dates or observed passenger behaviour.

    holiday_names = (
        df["holiday_name"]
        .astype(str)
        .str.lower()
    )

    features["is_eid_al_fitr_holiday"] = (
        df["is_listed_holiday"]
        & holiday_names.str.contains(
            "fitr",
            regex=False
        )
    )

    features["is_eid_al_adha_holiday"] = (
        df["is_listed_holiday"]
        & holiday_names.str.contains(
            "adha",
            regex=False
        )
    )

    features["is_eid_holiday"] = (
        features["is_eid_al_fitr_holiday"]
        | features["is_eid_al_adha_holiday"]
    )

    features["is_eid_al_fitr_date"] = (
        df["date"].isin(
            pd.to_datetime(
                ramadan_calendar[
                    "eid_al_fitr_date"
                ]
            )
        )
    )

    # Ramadan public-sector commute proxies.
    # Derived from the announced schedule records.

    schedules = read_csv(
        RAW_DIR
        / "cultural"
        / "ramadan_working_hours.csv"
    )

    arrival_ratio = np.zeros(
        len(df),
        dtype=float
    )

    departure_ratio = np.zeros(
        len(df),
        dtype=float
    )

    for year in sorted(
        df["year"].unique()
    ):

        selected = schedules.loc[
            (schedules["year"] == year)
            & schedules["start_time"].notna()
            & schedules["end_time"].notna()
        ]

        validate(
            len(selected) == 1,
            f"Ramadan commute schedule {year}"
        )

        row = selected.iloc[0]

        start = to_minutes(
            row["start_time"]
        )

        end = to_minutes(
            row["end_time"]
        )

        applicable = (
            (df["year"] == year)
            & df["is_ramadan"]
            & df["is_standard_workday"]
            & ~df["is_public_sector_day_off"]
        )

        arrival_ratio += (
            overlap_ratio(
                df["minute_of_day"],
                start - 60,
                start + 30
            )
            * applicable
        )

        departure_ratio += (
            overlap_ratio(
                df["minute_of_day"],
                end - 15,
                end + 60
            )
            * applicable
        )

    features["ramadan_commute_arrival_ratio"] = (
        arrival_ratio
    )

    features["ramadan_commute_departure_ratio"] = (
        departure_ratio
    )

    features["is_ramadan_commute_window"] = (
        (arrival_ratio > 0)
        | (departure_ratio > 0)
    )

    # Prayer proximity is a contextual variable,
    # not a measured mobility effect.

    dhuhr_minutes = series_to_minutes(
        df["dhuhr"]
    )

    features["friday_prayer_overlap_ratio"] = (
        overlap_ratio(
            df["minute_of_day"],
            dhuhr_minutes - 30,
            dhuhr_minutes + 60
        )
        * df["is_friday"]
    )

    descriptions = {
        "minutes_to_iftar":
            "Signed minutes to Maghrib during Ramadan; zero outside Ramadan.",
        "is_iftar_context_applicable":
            "Indicates whether iftar-specific variables apply.",
        "pre_iftar_overlap_ratio":
            "Hourly overlap with the assumed 90-minute pre-iftar window.",
        "post_iftar_overlap_ratio":
            "Hourly overlap with the assumed 120-minute post-iftar window.",
        "ramadan_progress":
            "Ramadan day divided by calendar duration; zero outside Ramadan.",
        "is_eid_al_fitr_holiday":
            "Listed Eid al-Fitr leave period, not only the festival date.",
        "is_eid_al_adha_holiday":
            "Listed Eid al-Adha leave period, not only the festival date.",
        "friday_prayer_overlap_ratio":
            "Friday prayer proximity scenario based on calculated Dhuhr."
    }

    return register_features(
        df,
        features,
        "cultural",
        descriptions
    )


# ============================================================
# 4. ENVIRONMENTAL FEATURE ENGINEERING
# ============================================================

def add_environmental_features(df):

    require_columns(
        df,
        [
            "temperature_c",
            "apparent_temperature_c",
            "humidity_pct",
            "rain_mm",
            "precipitation_mm",
            "wind_speed_kmh",
            "wind_gusts_kmh",
            "solar_radiation_wm2"
        ],
        "Environmental"
    )

    features = {}

    features["is_hot"] = (
        df["temperature_c"]
        >= THRESHOLDS["hot_temperature_c"]
    )

    features["is_extreme_heat"] = (
        df["temperature_c"]
        >= THRESHOLDS["extreme_temperature_c"]
    )

    features["is_high_thermal_load"] = (
        df["apparent_temperature_c"]
        >= THRESHOLDS["high_thermal_load_c"]
    )

    features["is_very_high_thermal_load"] = (
        df["apparent_temperature_c"]
        >= THRESHOLDS[
            "very_high_thermal_load_c"
        ]
    )

    features["is_high_humidity"] = (
        df["humidity_pct"]
        >= THRESHOLDS["high_humidity_pct"]
    )

    features["is_raining"] = (
        df["rain_mm"] > 0
    )

    features["has_precipitation"] = (
        df["precipitation_mm"] > 0
    )

    features["is_strong_wind"] = (
        df["wind_speed_kmh"]
        >= THRESHOLDS["strong_wind_kmh"]
    )

    features["is_strong_gust"] = (
        df["wind_gusts_kmh"]
        >= THRESHOLDS["strong_gust_kmh"]
    )

    features["thermal_difference_c"] = (
        df["apparent_temperature_c"]
        - df["temperature_c"]
    )

    features["temperature_excess_35c"] = (
        np.maximum(
            df["temperature_c"] - 35,
            0
        )
    )

    features["apparent_temperature_excess_40c"] = (
        np.maximum(
            df["apparent_temperature_c"] - 40,
            0
        )
    )

    features["humidity_fraction"] = (
        df["humidity_pct"] / 100.0
    )

    features["wind_gust_difference_kmh"] = (
        df["wind_gusts_kmh"]
        - df["wind_speed_kmh"]
    )

    features["heat_humidity_interaction"] = (
        features["temperature_excess_35c"]
        * features["humidity_fraction"]
    )

    features["is_hot_and_humid"] = (
        features["is_hot"]
        & features["is_high_humidity"]
    )

    features["is_hot_daytime"] = (
        features["is_hot"]
        & df["is_daytime"]
    )

    descriptions = {
        column:
            "Retrospective weather-derived scenario feature; "
            "not an official ODD or safety limit."
        for column in features
    }

    return register_features(
        df,
        features,
        "environmental",
        descriptions
    )


# ============================================================
# 5. GEOGRAPHICAL FEATURE ENGINEERING
# ============================================================

def add_geographical_features(df):

    require_columns(
        df,
        [
            "total_unique_osm_objects",
            "area_km2",
            "poi_density_per_km2",
            "named_objects",
            "unnamed_objects"
        ],
        "Geographical"
    )

    features = {}

    total = df[
        "total_unique_osm_objects"
    ].astype(float)

    validate(
        total.gt(0).all(),
        "Positive geographical object counts"
    )

    validate(
        df["area_km2"].gt(0).all(),
        "Positive zone areas"
    )

    groups = [
        "commercial",
        "residential",
        "education",
        "leisure",
        "tourism",
        "transportation",
        "healthcare",
        "cultural"
    ]

    for group in groups:

        column = f"{group}_object_count"

        require_columns(
            df,
            [column],
            f"Geographical {group}"
        )

        features[f"{group}_share"] = (
            df[column] / total
        )

    features["named_object_share"] = (
        df["named_objects"] / total
    )

    features["unnamed_object_share"] = (
        df["unnamed_objects"] / total
    )

    features["log_poi_density"] = np.log1p(
        df["poi_density_per_km2"]
    )

    features["log_total_osm_objects"] = (
        np.log1p(total)
    )

    # Normalise using the five static zones,
    # not the full repeated zone-hour table.

    unique_zones = df.drop_duplicates(
        "zone_id"
    )

    max_density = unique_zones[
        "poi_density_per_km2"
    ].max()

    validate(
        max_density > 0,
        "Positive maximum POI density"
    )

    features["relative_poi_density"] = (
        df["poi_density_per_km2"]
        / max_density
    )

    # Exploratory data coverage flag.
    # Not a verified OSM completeness measure.

    features["is_low_osm_object_count"] = (
        total < 50
    )

    descriptions = {
        f"{group}_share":
            f"Share of mapped objects in the {group} group; "
            "groups may overlap and do not represent passenger shares."
        for group in groups
    }

    descriptions.update({
        "relative_poi_density":
            "Zone density relative to the highest density among five zones.",
        "is_low_osm_object_count":
            "Exploratory flag for zones with fewer than 50 mapped objects.",
        "named_object_share":
            "Share of mapped objects with names; not a completeness estimate."
    })

    return register_features(
        df,
        features,
        "geographical",
        descriptions
    )


# ============================================================
# 6. INTERACTION FEATURES
# ============================================================

def add_interaction_features(df):

    features = {}

    commute = (
        df["is_morning_commute_window"]
        | df["is_evening_commute_window"]
    ).astype(float)

    features["commercial_commute_interaction"] = (
        df["commercial_share"] * commute
    )

    features["residential_commute_interaction"] = (
        df["residential_share"] * commute
    )

    features["commercial_morning_interaction"] = (
        df["commercial_share"]
        * df["is_morning_commute_window"]
    )

    features["residential_evening_interaction"] = (
        df["residential_share"]
        * df["is_evening_commute_window"]
    )

    features["education_arrival_interaction"] = (
        df["education_share"]
        * df["school_arrival_overlap_ratio"]
    )

    features["education_departure_interaction"] = (
        df["education_share"]
        * df["school_departure_overlap_ratio"]
    )

    features["leisure_weekend_interaction"] = (
        df["leisure_share"]
        * df["is_weekend"]
    )

    features["leisure_evening_interaction"] = (
        df["leisure_share"]
        * df["is_evening_time"]
    )

    features["leisure_post_iftar_interaction"] = (
        df["leisure_share"]
        * df["post_iftar_overlap_ratio"]
    )

    features["commercial_pre_iftar_interaction"] = (
        df["commercial_share"]
        * df["pre_iftar_overlap_ratio"]
    )

    features["residential_pre_iftar_interaction"] = (
        df["residential_share"]
        * df["pre_iftar_overlap_ratio"]
    )

    features["commercial_ramadan_commute_interaction"] = (
        df["commercial_share"]
        * df["ramadan_commute_arrival_ratio"]
    )

    features["residential_ramadan_commute_interaction"] = (
        df["residential_share"]
        * df["ramadan_commute_departure_ratio"]
    )

    features["tourism_weekend_interaction"] = (
        df["tourism_share"]
        * df["is_weekend"]
    )

    features["tourism_eid_interaction"] = (
        df["tourism_share"]
        * df["is_eid_holiday"]
    )

    features["cultural_friday_interaction"] = (
        df["cultural_share"]
        * df["friday_prayer_overlap_ratio"]
    )

    features["commercial_heat_interaction"] = (
        df["commercial_share"]
        * df["temperature_excess_35c"]
    )

    features["leisure_heat_interaction"] = (
        df["leisure_share"]
        * df["temperature_excess_35c"]
    )

    features["transportation_rain_interaction"] = (
        df["transportation_share"]
        * df["is_raining"]
    )

    features["residential_heat_interaction"] = (
        df["residential_share"]
        * df["temperature_excess_35c"]
    )

    descriptions = {
        column:
            "Hypothesised contextual interaction; "
            "not an empirically estimated demand effect."
        for column in features
    }

    return register_features(
        df,
        features,
        "interactions",
        descriptions
    )


# ============================================================
# 7. FEATURE AVAILABILITY AND MODEL GROUPS
# ============================================================

def build_model_groups(df):

    calendar_features = [
        "hour",
        "month",
        "day_of_week",
        "is_weekend",
        "is_standard_workday",
        "is_friday",
        "is_saturday",
        "is_ramadan",
        "ramadan_day",
        "is_national_holiday",
        "is_public_sector_holiday"
    ]

    weather_features = [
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

    static_geo_features = [
        "area_km2",
        "total_unique_osm_objects",
        "poi_density_per_km2"
    ]

    # Explicit weather-dependent interaction list.

    weather_interactions = [
        "commercial_heat_interaction",
        "leisure_heat_interaction",
        "transportation_rain_interaction",
        "residential_heat_interaction"
    ]

    non_weather_interactions = [
        column
        for column in feature_groups["interactions"]
        if column not in weather_interactions
    ]

    # Candidate variables for retrospective
    # scenario simulation only.

    scenario_candidates = list(dict.fromkeys(
        calendar_features
        + weather_features
        + static_geo_features
        + feature_groups["temporal"]
        + feature_groups["cultural"]
        + feature_groups["environmental"]
        + feature_groups["geographical"]
        + feature_groups["interactions"]
    ))

    # Calendar-only forecast candidates.
    # Holiday and Ramadan schedule knowledge must
    # still be checked against prediction-time availability.

    calendar_candidates = list(dict.fromkeys(
        calendar_features
        + feature_groups["temporal"]
        + feature_groups["cultural"]
    ))

    weather_dependent = list(dict.fromkeys(
        weather_features
        + feature_groups["environmental"]
        + weather_interactions
    ))

    static_geography_dependent = list(dict.fromkeys(
        static_geo_features
        + feature_groups["geographical"]
        + feature_groups["interactions"]
    ))

    # Static geography is suitable for fixed-context
    # scenarios, not a historical geography backtest.

    fixed_context_candidates = list(dict.fromkeys(
        calendar_candidates
        + static_geo_features
        + feature_groups["geographical"]
        + non_weather_interactions
    ))

    require_columns(
        df,
        scenario_candidates,
        "Scenario model candidates"
    )

    constant_features = [
        column
        for column in scenario_candidates
        if df[column].nunique() <= 1
    ]

    scenario_model_features = [
        column
        for column in scenario_candidates
        if column not in constant_features
    ]

    validate(
        all(
            pd.api.types.is_numeric_dtype(
                df[column]
            )
            or pd.api.types.is_bool_dtype(
                df[column]
            )
            for column in scenario_model_features
        ),
        "Model candidates are numeric or boolean"
    )

    return {
        "engineered_feature_groups":
            feature_groups,

        "identity_columns": [
            "timestamp",
            "zone_id",
            "zone_name",
            "date"
        ],

        "scenario_model_candidates":
            scenario_model_features,

        "calendar_forecast_candidates": [
            column
            for column in calendar_candidates
            if column not in constant_features
        ],

        "fixed_context_forecast_candidates": [
            column
            for column in fixed_context_candidates
            if column not in constant_features
        ],

        "weather_dependent_features":
            weather_dependent,

        "static_geography_dependent_features":
            static_geography_dependent,

        "constant_features_excluded":
            constant_features,

        "metadata_and_unused_columns": [
            column
            for column in df.columns
            if column not in scenario_model_features
            and column not in [
                "timestamp",
                "zone_id",
                "zone_name",
                "date"
            ]
        ],

        "target_column": None,

        "actual_taxi_demand_available": False,

        "operational_forecast_ready": False,

        "availability_notes": [
            "Realised weather is retrospective.",
            "Weather-dependent forecast features require weather forecasts available at prediction time.",
            "Current OSM geography is fixed scenario context, not historical geography.",
            "Calendar candidates require announcement-time checks for historical backtesting.",
            "Feature candidates are not a final model selection.",
            "No demand lag or rolling target features exist yet.",
            "No empirical demand effects have been estimated."
        ]
    }


# ============================================================
# 8. FINAL VALIDATION
# ============================================================

def validate_features(
    df,
    original_columns,
    model_groups
):

    validate(
        len(df) == EXPECTED_ROWS,
        "Final feature row count",
        len(df)
    )

    validate(
        set(original_columns).issubset(
            df.columns
        ),
        "Original columns preserved"
    )

    validate(
        df.columns.is_unique,
        "Unique feature column names"
    )

    validate(
        not df.duplicated(
            ["timestamp", "zone_id"]
        ).any(),
        "Unique feature primary keys"
    )

    validate(
        df.groupby("zone_id")
        .size()
        .eq(EXPECTED_HOURS)
        .all(),
        "Complete coverage for every zone"
    )

    validate(
        not df.isna().any().any(),
        "No missing feature values"
    )

    numeric = df.select_dtypes(
        include="number"
    )

    validate(
        np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all(),
        "All numeric features are finite"
    )

    # Validate cyclic encodings.

    for prefix in [
        "hour",
        "weekday",
        "month"
    ]:

        magnitude = (
            df[f"{prefix}_sin"] ** 2
            + df[f"{prefix}_cos"] ** 2
        )

        validate(
            np.allclose(
                magnitude,
                1.0
            ),
            f"{prefix} cyclical encoding"
        )

    # Validate overlap ratios and shares.

    ratio_columns = [
        column
        for column in df.columns
        if column.endswith("_overlap_ratio")
        or column.endswith("_share")
        or column in [
            "ramadan_progress",
            "relative_poi_density",
            "ramadan_commute_arrival_ratio",
            "ramadan_commute_departure_ratio",
            "humidity_fraction"
        ]
    ]

    for column in ratio_columns:

        validate(
            df[column].between(
                0,
                1
            ).all(),
            f"Valid ratio range: {column}"
        )

    validate(
        np.allclose(
            df["named_object_share"]
            + df["unnamed_object_share"],
            1.0
        ),
        "Named and unnamed object shares"
    )

    # Cultural consistency.

    ramadan_only = [
        "is_pre_iftar_window",
        "is_post_iftar_window",
        "is_ramadan_night",
        "is_ramadan_fasting_window",
        "is_ramadan_commute_window",
        "is_ramadan_first_ten_days",
        "is_ramadan_last_ten_days"
    ]

    for column in ramadan_only:

        validate(
            not df.loc[
                ~df["is_ramadan"],
                column
            ].any(),
            f"Ramadan-only feature: {column}"
        )

    validate(
        df.loc[
            ~df["is_ramadan"],
            "ramadan_progress"
        ].eq(0).all(),
        "Ramadan progress outside Ramadan"
    )

    validate(
        df.loc[
            df["is_ramadan"],
            "ramadan_progress"
        ].gt(0).all(),
        "Positive Ramadan progress"
    )

    validate(
        not (
            df["is_ramadan_commute_window"]
            & df["is_public_sector_day_off"]
        ).any(),
        "Ramadan commute holiday consistency"
    )

    # Environmental consistency.

    validate(
        not (
            df["is_extreme_heat"]
            & ~df["is_hot"]
        ).any(),
        "Extreme heat implies hot conditions"
    )

    validate(
        not (
            df["is_very_high_thermal_load"]
            & ~df["is_high_thermal_load"]
        ).any(),
        "Thermal threshold consistency"
    )

    validate(
        df["is_raining"].eq(
            df["rain_mm"] > 0
        ).all(),
        "Rain feature consistency"
    )

    # Static geographical consistency.

    geo_columns = feature_groups[
        "geographical"
    ]

    validate(
        df.groupby("zone_id")[geo_columns]
        .nunique()
        .eq(1)
        .all()
        .all(),
        "Geographical features static per zone"
    )

    # Weather features must remain shared.

    env_columns = feature_groups[
        "environmental"
    ]

    validate(
        df.groupby("timestamp")[env_columns]
        .nunique()
        .eq(1)
        .all()
        .all(),
        "Weather features shared across zones"
    )

    validate(
        not df["is_taxi_demand"].any(),
        "No actual demand claims"
    )

    validate(
        "demand_count" not in df.columns,
        "No demand target generated"
    )

    validate(
        not (
            set(
                model_groups[
                    "calendar_forecast_candidates"
                ]
            )
            & set(
                model_groups[
                    "weather_dependent_features"
                ]
            )
        ),
        "Calendar candidates exclude realised weather"
    )

    validate(
        not df["is_operational_forecast"].any(),
        "No operational forecast claims"
    )


# ============================================================
# 9. FEATURE DICTIONARY
# ============================================================

def create_feature_dictionary(
    df,
    original_columns,
    model_groups
):

    model_candidates = set(
        model_groups[
            "scenario_model_candidates"
        ]
    )

    weather_dependent = set(
        model_groups[
            "weather_dependent_features"
        ]
    )

    static_geography = set(
        model_groups[
            "static_geography_dependent_features"
        ]
    )

    constants = set(
        model_groups[
            "constant_features_excluded"
        ]
    )

    records = []

    for column in df.columns:

        info = feature_descriptions.get(
            column,
            {
                "group": "original_context",
                "description":
                    "Preserved unified context column."
            }
        )

        if column in weather_dependent:

            availability = (
                "Retrospective weather dependent"
            )

        elif column in static_geography:

            availability = (
                "Fixed December 2026 geography"
            )

        elif column in model_candidates:

            availability = (
                "Calendar or scenario context; "
                "availability review required"
            )

        else:

            availability = (
                "Metadata or unused context"
            )

        record = {
            "column_name": column,
            "feature_group": info["group"],
            "description": info["description"],
            "dtype": str(df[column].dtype),
            "is_engineered":
                column not in original_columns,
            "is_model_candidate":
                column in model_candidates,
            "is_constant_candidate":
                column in constants,
            "availability": availability,
            "missing_values": int(
                df[column].isna().sum()
            ),
            "unique_values": int(
                df[column].nunique()
            ),
            "example_value": str(
                df[column].iloc[0]
            )
        }

        records.append(record)

    dictionary = pd.DataFrame(
        records
    )

    dictionary.to_csv(
        DICTIONARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

def save_outputs(
    df,
    original_columns,
    input_report,
    model_groups
):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_parquet(
        OUTPUT_PATH,
        index=False,
        compression="snappy"
    )

    create_feature_dictionary(
        df,
        original_columns,
        model_groups
    )

    GROUPS_PATH.write_text(
        json.dumps(
            model_groups,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Exposure statistics use unique timestamps
    # to avoid counting shared weather five times.

    hourly = df.drop_duplicates(
        "timestamp"
    )

    environmental_flags = [
        "is_hot",
        "is_extreme_heat",
        "is_high_thermal_load",
        "is_very_high_thermal_load",
        "is_high_humidity",
        "is_raining",
        "is_strong_wind",
        "is_strong_gust"
    ]

    exposure = {}

    for column in environmental_flags:

        count = int(
            hourly[column].sum()
        )

        exposure[column] = {
            "hours": count,
            "percentage": round(
                count / len(hourly) * 100,
                3
            )
        }

    cultural_flags = [
        "is_pre_iftar_window",
        "is_post_iftar_window",
        "is_ramadan_night",
        "is_ramadan_commute_window",
        "is_eid_al_fitr_holiday",
        "is_eid_al_adha_holiday"
    ]

    cultural_summary = {
        column: int(
            hourly[column].sum()
        )
        for column in cultural_flags
    }

    zone_summary = []

    unique_zones = (
        df.drop_duplicates("zone_id")
        .sort_values("zone_name")
    )

    for _, row in unique_zones.iterrows():

        zone_summary.append({
            "zone_id": row["zone_id"],
            "zone_name": row["zone_name"],
            "commercial_share": round(
                float(row["commercial_share"]),
                4
            ),
            "residential_share": round(
                float(row["residential_share"]),
                4
            ),
            "education_share": round(
                float(row["education_share"]),
                4
            ),
            "leisure_share": round(
                float(row["leisure_share"]),
                4
            ),
            "relative_poi_density": round(
                float(row["relative_poi_density"]),
                4
            )
        })

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_status": "PASS",

        "source_audit_status":
            input_report.get(
                "source_audit_status",
                "PENDING"
            ),

        "total_rows": len(df),

        "original_columns": len(
            original_columns
        ),

        "engineered_features":
            len(df.columns)
            - len(original_columns),

        "total_columns": len(
            df.columns
        ),

        "feature_counts_by_group": {
            group: len(columns)
            for group, columns
            in feature_groups.items()
        },

        "scenario_model_candidate_count": len(
            model_groups[
                "scenario_model_candidates"
            ]
        ),

        "calendar_forecast_candidate_count": len(
            model_groups[
                "calendar_forecast_candidates"
            ]
        ),

        "fixed_context_candidate_count": len(
            model_groups[
                "fixed_context_forecast_candidates"
            ]
        ),

        "constant_features_excluded":
            model_groups[
                "constant_features_excluded"
            ],

        "missing_values": int(
            df.isna().sum().sum()
        ),

        "duplicate_primary_keys": int(
            df.duplicated(
                ["timestamp", "zone_id"]
            ).sum()
        ),

        "zone_count": int(
            df["zone_id"].nunique()
        ),

        "unique_timestamps": int(
            df["timestamp"].nunique()
        ),

        "thresholds": THRESHOLDS,

        "environmental_exposure": exposure,

        "cultural_hour_counts":
            cultural_summary,

        "zone_feature_summary":
            zone_summary,

        "actual_taxi_demand": False,

        "synthetic_demand_generated": False,

        "operational_forecast_ready": False,

        "parquet_size_mb": round(
            OUTPUT_PATH.stat().st_size
            / 1024**2,
            3
        ),

        "validation_checks": checks,

        "limitations": [
            "All engineered relationships are scenario hypotheses.",
            "Environmental thresholds are exploratory, not safety limits.",
            "Historical traffic windows do not measure taxi demand.",
            "School windows represent one institution and do not include actual attendance or term calendars.",
            "Ramadan commute windows are assumed around public-sector schedules.",
            "Iftar windows are scenario assumptions, not measured behaviour.",
            "Zero iftar distance outside Ramadan means not applicable.",
            "Holiday leave periods differ from exact festival dates.",
            "OSM group shares may overlap.",
            "Current OSM geography is not historical geography.",
            "One weather grid is shared across all zones.",
            "Realised weather cannot be treated as future forecast information.",
            "Source verification and redistribution review remain pending."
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
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 65)

    print(
        "Rows:",
        f"{len(df):,}"
    )

    print(
        "Original columns:",
        len(original_columns)
    )

    print(
        "Engineered features:",
        report["engineered_features"]
    )

    print(
        "Total columns:",
        len(df.columns)
    )

    print("\nFEATURES BY GROUP")

    for group, columns in (
        feature_groups.items()
    ):

        print(
            f"{group}: {len(columns)}"
        )

    print(
        "\nScenario model candidates:",
        report[
            "scenario_model_candidate_count"
        ]
    )

    print(
        "Constant candidates excluded:",
        len(
            model_groups[
                "constant_features_excluded"
            ]
        )
    )

    print(
        "Missing values:",
        report["missing_values"]
    )

    print(
        "Duplicate primary keys:",
        report["duplicate_primary_keys"]
    )

    print("\nENVIRONMENTAL EXPOSURE")

    for column, values in exposure.items():

        print(
            f"{column}: "
            f"{values['hours']:,} hours "
            f"({values['percentage']:.2f}%)"
        )

    print("\nOUTPUT FILES")

    print(OUTPUT_PATH)
    print(DICTIONARY_PATH)
    print(GROUPS_PATH)
    print(REPORT_PATH)

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING: SUCCESS")
    print("=" * 65)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    checks.clear()
    feature_groups.clear()
    feature_descriptions.clear()

    print("=" * 65)
    print("QATAR CONTEXT FEATURE ENGINEERING")
    print("=" * 65)

    print("\nSTEP 1: LOAD CONTEXT")

    df, input_report = load_context()

    original_columns = list(
        df.columns
    )

    print("\nSTEP 2: TEMPORAL FEATURES")

    df = add_temporal_features(df)

    print("\nSTEP 3: CULTURAL FEATURES")

    df = add_cultural_features(df)

    print("\nSTEP 4: ENVIRONMENTAL FEATURES")

    df = add_environmental_features(df)

    print("\nSTEP 5: GEOGRAPHICAL FEATURES")

    df = add_geographical_features(df)

    print("\nSTEP 6: INTERACTION FEATURES")

    df = add_interaction_features(df)

    print("\nSTEP 7: MODEL FEATURE GROUPS")

    model_groups = build_model_groups(df)

    print("\nSTEP 8: VALIDATION")

    validate_features(
        df,
        original_columns,
        model_groups
    )

    print("\nSTEP 9: SAVE OUTPUTS")

    save_outputs(
        df,
        original_columns,
        input_report,
        model_groups
    )


if __name__ == "__main__":
    main()
