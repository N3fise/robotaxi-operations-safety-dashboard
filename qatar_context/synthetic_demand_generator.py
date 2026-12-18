
import hashlib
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

PROCESSED_DIR = QATAR_DIR / "processed"
SYNTHETIC_DIR = QATAR_DIR / "synthetic"
METADATA_DIR = QATAR_DIR / "metadata"

CONFIG_PATH = (
    PROJECT_ROOT
    / "qatar_context"
    / "demand_scenario_config.json"
)

INPUT_PATH = (
    PROCESSED_DIR
    / "qatar_context_features.parquet"
)

FEATURE_REPORT_PATH = (
    METADATA_DIR
    / "feature_engineering_report.json"
)

FEATURE_GROUPS_PATH = (
    METADATA_DIR
    / "feature_groups.json"
)

REPORT_PATH = (
    METADATA_DIR
    / "synthetic_demand_report.json"
)

VALIDATION_PATH = (
    METADATA_DIR
    / "synthetic_demand_validation.csv"
)

DICTIONARY_PATH = (
    METADATA_DIR
    / "synthetic_demand_dictionary.csv"
)

SCENARIO_SUMMARY_PATH = (
    METADATA_DIR
    / "demand_scenario_summary.csv"
)

ZONE_SUMMARY_PATH = (
    METADATA_DIR
    / "demand_zone_summary.csv"
)

HOURLY_SUMMARY_PATH = (
    METADATA_DIR
    / "demand_hourly_summary.csv"
)

EXPECTED_ROWS = 83880
EXPECTED_HOURS = 16776
EXPECTED_ZONES = 5

SCENARIOS = ["low", "base", "high"]

checks = []


# ============================================================
# 1. VALIDATION HELPERS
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


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def require_columns(df, columns, name):

    missing = (
        set(columns)
        - set(df.columns)
    )

    validate(
        not missing,
        f"{name} required columns",
        sorted(missing)
    )


def values(df, column):

    return df[column].to_numpy(
        dtype=float
    )


def flag(df, column):

    return df[column].to_numpy(
        dtype=bool
    )


def clip_factor(factor, config):

    return np.clip(
        factor,
        config["bounds"]["minimum_factor"],
        config["bounds"]["maximum_factor"]
    )


# ============================================================
# 2. LOAD AND VALIDATE CONFIGURATION
# ============================================================

def load_config():

    config = load_json(CONFIG_PATH)

    required_sections = [
        "config_version",
        "random_seed",
        "timezone",
        "fleet_reference_size",
        "distribution",
        "scenarios",
        "base_demand",
        "temporal",
        "cultural",
        "environmental",
        "geographical",
        "stochastic",
        "bounds",
        "provenance"
    ]

    validate(
        set(required_sections).issubset(
            config
        ),
        "Configuration sections"
    )

    validate(
        config["distribution"]["type"]
        == "negative_binomial",
        "Negative Binomial distribution"
    )

    validate(
        np.isfinite(
            config["distribution"]["dispersion"]
        )
        and config["distribution"]["dispersion"] > 0,
        "Positive dispersion parameter"
    )

    validate(
        set(config["scenarios"])
        == set(SCENARIOS),
        "Three demand scenarios"
    )

    multipliers = [
        config["scenarios"][name][
            "demand_multiplier"
        ]
        for name in SCENARIOS
    ]

    validate(
        np.isfinite(multipliers).all()
        and 0 < multipliers[0]
        < multipliers[1]
        < multipliers[2],
        "Ordered positive scenario multipliers"
    )

    validate(
        multipliers[1] == 1.0,
        "Base scenario multiplier"
    )

    hourly_profile = np.asarray(
        config["temporal"]["hourly_profile"],
        dtype=float
    )

    validate(
        len(hourly_profile) == 24,
        "24-hour demand profile"
    )

    validate(
        np.isfinite(hourly_profile).all()
        and (hourly_profile > 0).all(),
        "Positive finite hourly profile"
    )

    validate(
        config["base_demand"][
            "reference_trips_per_zone_hour"
        ] > 0,
        "Positive reference demand"
    )

    validate(
        0 < config["base_demand"]["zone_scale_min"]
        <= config["base_demand"]["zone_scale_max"],
        "Valid zone scaling bounds"
    )

    validate(
        0 < config["bounds"]["minimum_expected_demand"]
        < config["bounds"]["maximum_expected_demand"],
        "Valid expected demand bounds"
    )

    validate(
        0 < config["bounds"]["minimum_factor"]
        <= 1
        <= config["bounds"]["maximum_factor"],
        "Valid contextual factor bounds"
    )

    for name, sigma in (
        config["stochastic"].items()
    ):

        validate(
            np.isfinite(sigma)
            and sigma >= 0,
            f"Valid stochastic parameter: {name}"
        )

    validate(
        config["provenance"][
            "actual_taxi_demand"
        ] is False,
        "Configuration synthetic provenance"
    )

    validate(
        config["provenance"][
            "empirically_calibrated"
        ] is False,
        "No empirical calibration claims"
    )

    return config


# ============================================================
# 3. LOAD FEATURE DATASET
# ============================================================

def load_features(config):

    report = load_json(
        FEATURE_REPORT_PATH
    )

    groups = load_json(
        FEATURE_GROUPS_PATH
    )

    validate(
        report["validation_status"] == "PASS",
        "Previous feature engineering validation"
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

    required = [
        "timestamp",
        "date",
        "zone_id",
        "zone_name",
        "hour",
        "year",
        "month",
        "timezone",
        "is_weekend",
        "is_daytime",
        "is_evening_time",
        "is_ramadan",
        "is_taxi_demand",
        "relative_poi_density",
        "residential_share",
        "morning_peak_overlap_ratio",
        "midday_peak_overlap_ratio",
        "evening_peak_overlap_ratio",
        "is_morning_commute_window",
        "is_evening_commute_window",
        "school_arrival_overlap_ratio",
        "school_departure_overlap_ratio",
        "is_ramadan_fasting_window",
        "is_ramadan_night",
        "pre_iftar_overlap_ratio",
        "post_iftar_overlap_ratio",
        "ramadan_commute_arrival_ratio",
        "ramadan_commute_departure_ratio",
        "is_eid_al_fitr_holiday",
        "is_eid_al_adha_holiday",
        "is_national_holiday",
        "friday_prayer_overlap_ratio",
        "is_hot",
        "is_extreme_heat",
        "is_high_thermal_load",
        "is_high_humidity",
        "is_raining",
        "is_strong_wind",
        "is_strong_gust",
        "commercial_morning_interaction",
        "commercial_commute_interaction",
        "residential_evening_interaction",
        "education_arrival_interaction",
        "education_departure_interaction",
        "leisure_weekend_interaction",
        "leisure_evening_interaction",
        "leisure_post_iftar_interaction",
        "tourism_weekend_interaction",
        "tourism_eid_interaction",
        "commercial_ramadan_commute_interaction",
        "residential_ramadan_commute_interaction",
        "cultural_friday_interaction",
        "transportation_rain_interaction"
    ]

    require_columns(
        df,
        required,
        "Demand generation input"
    )

    validate(
        len(df) == EXPECTED_ROWS,
        "Expected feature records",
        len(df)
    )

    validate(
        df["zone_id"].nunique()
        == EXPECTED_ZONES,
        "Expected zone count"
    )

    validate(
        df["timestamp"].nunique()
        == EXPECTED_HOURS,
        "Expected hourly coverage"
    )

    validate(
        not df.duplicated(
            ["timestamp", "zone_id"]
        ).any(),
        "Unique input primary keys"
    )

    validate(
        not df.isna().any().any(),
        "No missing input values"
    )

    validate(
        df["timezone"].eq(
            config["timezone"]
        ).all(),
        "Timezone consistency"
    )

    validate(
        not df["is_taxi_demand"].any(),
        "No actual taxi demand input"
    )

    validate(
        "demand_count" not in df.columns,
        "No existing demand target"
    )

    validate(
        df["hour"].between(0, 23).all(),
        "Valid hour values"
    )

    print(
        f"Loaded {len(df):,} rows "
        f"and {len(df.columns)} columns"
    )

    return df, report, groups


# ============================================================
# 4. BASE DEMAND RATE
# ============================================================

def calculate_base_demand(df, config):

    params = config["base_demand"]

    reference = params[
        "reference_trips_per_zone_hour"
    ]

    lower = params["zone_scale_min"]
    upper = params["zone_scale_max"]

    # Conservative spatial scaling.
    # OSM density is not converted directly into trips.

    density = values(
        df,
        "relative_poi_density"
    )

    zone_scale = (
        lower
        + (upper - lower) * density
    )

    base_rate = (
        reference * zone_scale
    )

    validate(
        np.isfinite(base_rate).all()
        and (base_rate > 0).all(),
        "Valid base demand rates"
    )

    return base_rate, zone_scale


# ============================================================
# 5. TEMPORAL DEMAND FACTOR
# ============================================================

def calculate_temporal_factor(df, config):

    params = config["temporal"]

    profile = np.asarray(
        params["hourly_profile"],
        dtype=float
    )

    # Normalise the assumed profile to mean 1.

    profile = profile / profile.mean()

    hours = df["hour"].to_numpy(
        dtype=int
    )

    factor = profile[hours].copy()

    weekend_day = (
        flag(df, "is_weekend")
        & flag(df, "is_daytime")
    )

    weekend_evening = (
        flag(df, "is_weekend")
        & flag(df, "is_evening_time")
    )

    factor *= np.where(
        weekend_day,
        params["weekend_day_multiplier"],
        1.0
    )

    factor *= np.where(
        weekend_evening,
        params["weekend_evening_multiplier"],
        1.0
    )

    normal_commute_day = (
        flag(df, "is_standard_workday")
        & ~flag(df, "is_ramadan")
        & ~flag(df, "is_public_sector_day_off")
    )

    peak_effect = (
        params["morning_peak_effect"]
        * values(
            df,
            "morning_peak_overlap_ratio"
        )
        + params["midday_peak_effect"]
        * values(
            df,
            "midday_peak_overlap_ratio"
        )
        + params["evening_peak_effect"]
        * values(
            df,
            "evening_peak_overlap_ratio"
        )
    )

    factor *= (
        1.0
        + peak_effect * normal_commute_day
    )

    commute = (
        flag(df, "is_morning_commute_window")
        | flag(df, "is_evening_commute_window")
    )

    factor *= (
        1.0
        + params["normal_commute_effect"]
        * commute
    )

    school_effect = (
        params["school_arrival_effect"]
        * values(
            df,
            "school_arrival_overlap_ratio"
        )
        + params["school_departure_effect"]
        * values(
            df,
            "school_departure_overlap_ratio"
        )
    )

    factor *= (
        1.0 + school_effect
    )

    return clip_factor(
        factor,
        config
    )


# ============================================================
# 6. CULTURAL DEMAND FACTOR
# ============================================================

def calculate_cultural_factor(df, config):

    params = config["cultural"]

    factor = np.ones(
        len(df),
        dtype=float
    )

    factor *= np.where(
        flag(
            df,
            "is_ramadan_fasting_window"
        ),
        params[
            "ramadan_fasting_multiplier"
        ],
        1.0
    )

    factor *= np.where(
        flag(df, "is_ramadan_night"),
        params["ramadan_night_multiplier"],
        1.0
    )

    iftar_effect = (
        params["pre_iftar_effect"]
        * values(
            df,
            "pre_iftar_overlap_ratio"
        )
        + params["post_iftar_effect"]
        * values(
            df,
            "post_iftar_overlap_ratio"
        )
    )

    factor *= (
        1.0 + iftar_effect
    )

    commute_ratio = np.maximum(
        values(
            df,
            "ramadan_commute_arrival_ratio"
        ),
        values(
            df,
            "ramadan_commute_departure_ratio"
        )
    )

    factor *= (
        1.0
        + params["ramadan_commute_effect"]
        * commute_ratio
    )

    factor *= np.where(
        flag(df, "is_eid_al_fitr_holiday"),
        params["eid_al_fitr_multiplier"],
        1.0
    )

    factor *= np.where(
        flag(df, "is_eid_al_adha_holiday"),
        params["eid_al_adha_multiplier"],
        1.0
    )

    factor *= np.where(
        flag(df, "is_national_holiday"),
        params["national_holiday_multiplier"],
        1.0
    )

    factor *= (
        1.0
        + params["friday_prayer_effect"]
        * values(
            df,
            "friday_prayer_overlap_ratio"
        )
    )

    return clip_factor(
        factor,
        config
    )


# ============================================================
# 7. ENVIRONMENTAL DEMAND FACTOR
# ============================================================

def calculate_environmental_factor(
    df,
    config
):

    params = config["environmental"]

    effect = np.zeros(
        len(df),
        dtype=float
    )

    mapping = {
        "is_hot":
            "hot_effect",

        "is_extreme_heat":
            "extreme_heat_additional_effect",

        "is_high_thermal_load":
            "high_thermal_load_effect",

        "is_high_humidity":
            "high_humidity_effect",

        "is_raining":
            "rain_effect",

        "is_strong_wind":
            "strong_wind_effect",

        "is_strong_gust":
            "strong_gust_effect"
    }

    for column, parameter in (
        mapping.items()
    ):

        effect += (
            values(df, column)
            * params[parameter]
        )

    factor = 1.0 + effect

    # These assumptions model requested trips,
    # not vehicle availability or safety.

    return clip_factor(
        factor,
        config
    )


# ============================================================
# 8. GEOGRAPHICAL DEMAND FACTOR
# ============================================================

def calculate_geographical_factor(
    df,
    config
):

    params = config["geographical"]

    effect = np.zeros(
        len(df),
        dtype=float
    )

    mapping = {
        "commercial_morning_interaction":
            "commercial_morning_effect",

        "commercial_commute_interaction":
            "commercial_commute_effect",

        "residential_evening_interaction":
            "residential_evening_effect",

        "education_arrival_interaction":
            "education_arrival_effect",

        "education_departure_interaction":
            "education_departure_effect",

        "leisure_weekend_interaction":
            "leisure_weekend_effect",

        "leisure_evening_interaction":
            "leisure_evening_effect",

        "leisure_post_iftar_interaction":
            "leisure_post_iftar_effect",

        "tourism_weekend_interaction":
            "tourism_weekend_effect",

        "tourism_eid_interaction":
            "tourism_eid_effect",

        "commercial_ramadan_commute_interaction":
            "commercial_ramadan_commute_effect",

        "residential_ramadan_commute_interaction":
            "residential_ramadan_commute_effect",

        "cultural_friday_interaction":
            "cultural_friday_effect",

        "transportation_rain_interaction":
            "transportation_rain_effect"
    }

    for column, parameter in (
        mapping.items()
    ):

        effect += (
            values(df, column)
            * params[parameter]
        )

    # Residential-origin morning scenario.

    residential_morning = (
        values(df, "residential_share")
        * flag(
            df,
            "is_morning_commute_window"
        )
    )

    effect += (
        params["residential_morning_effect"]
        * residential_morning
    )

    factor = 1.0 + effect

    return clip_factor(
        factor,
        config
    )


# ============================================================
# 9. CONTEXTUAL DEMAND RATE
# ============================================================

def build_contextual_rate(df, config):

    base_rate, zone_scale = (
        calculate_base_demand(
            df,
            config
        )
    )

    temporal = (
        calculate_temporal_factor(
            df,
            config
        )
    )

    cultural = (
        calculate_cultural_factor(
            df,
            config
        )
    )

    environmental = (
        calculate_environmental_factor(
            df,
            config
        )
    )

    geographical = (
        calculate_geographical_factor(
            df,
            config
        )
    )

    contextual_rate = (
        base_rate
        * temporal
        * cultural
        * environmental
        * geographical
    )

    factors = pd.DataFrame({
        "base_demand_rate": base_rate,
        "zone_scale_factor": zone_scale,
        "temporal_factor": temporal,
        "cultural_factor": cultural,
        "environmental_factor": environmental,
        "geographical_factor": geographical,
        "contextual_demand_rate": contextual_rate
    })

    validate(
        np.isfinite(
            factors.to_numpy()
        ).all(),
        "Finite contextual factors"
    )

    validate(
        factors.gt(0).all().all(),
        "Positive contextual factors"
    )

    return factors


# ============================================================
# 10. STOCHASTIC VARIATION
# ============================================================

def mean_one_lognormal(
    rng,
    sigma,
    size
):

    # The correction -sigma^2/2
    # gives the multiplier expected value 1.

    return rng.lognormal(
        mean=-(sigma ** 2) / 2,
        sigma=sigma,
        size=size
    )


def generate_stochastic_factors(
    df,
    config,
    rng
):

    params = config["stochastic"]

    dates = pd.Index(
        sorted(df["date"].unique())
    )

    zones = pd.Index(
        sorted(df["zone_id"].unique())
    )

    daily_draws = (
        mean_one_lognormal(
            rng,
            params["daily_shared_log_sigma"],
            len(dates)
        )
    )

    daily_map = pd.Series(
        daily_draws,
        index=dates
    )

    shared_daily = (
        df["date"]
        .map(daily_map)
        .to_numpy(dtype=float)
    )

    zone_daily_index = (
        pd.MultiIndex.from_product(
            [dates, zones],
            names=["date", "zone_id"]
        )
    )

    zone_daily_draws = (
        mean_one_lognormal(
            rng,
            params["zone_daily_log_sigma"],
            len(zone_daily_index)
        )
    )

    zone_daily_map = pd.Series(
        zone_daily_draws,
        index=zone_daily_index
    )

    row_index = (
        pd.MultiIndex.from_frame(
            df[["date", "zone_id"]]
        )
    )

    zone_daily = (
        zone_daily_map
        .reindex(row_index)
        .to_numpy(dtype=float)
    )

    hourly_noise = (
        mean_one_lognormal(
            rng,
            params["hourly_log_sigma"],
            len(df)
        )
    )

    stochastic_factor = (
        shared_daily
        * zone_daily
        * hourly_noise
    )

    result = pd.DataFrame({
        "shared_daily_shock": shared_daily,
        "zone_daily_shock": zone_daily,
        "hourly_random_shock": hourly_noise,
        "stochastic_factor": stochastic_factor
    })

    validate(
        np.isfinite(
            result.to_numpy()
        ).all(),
        "Finite stochastic factors"
    )

    validate(
        result.gt(0).all().all(),
        "Positive stochastic factors"
    )

    return result


# ============================================================
# 11. GENERATE DEMAND SCENARIOS
# ============================================================

def generate_scenarios(
    df,
    factors,
    stochastic,
    config,
    rng
):

    dispersion = float(
        config["distribution"]["dispersion"]
    )

    minimum = config["bounds"][
        "minimum_expected_demand"
    ]

    maximum = config["bounds"][
        "maximum_expected_demand"
    ]

    common_rate = (
        factors["contextual_demand_rate"]
        .to_numpy(dtype=float)
        * stochastic["stochastic_factor"]
        .to_numpy(dtype=float)
    )

    # Gamma-Poisson representation of
    # the Negative Binomial distribution.
    #
    # Shared gamma variation and Poisson increments
    # produce comparable nested scenarios.

    gamma_noise = rng.gamma(
        shape=dispersion,
        scale=1.0 / dispersion,
        size=len(df)
    )

    previous_intensity = np.zeros(
        len(df),
        dtype=float
    )

    previous_counts = np.zeros(
        len(df),
        dtype=np.int64
    )

    results = {}

    for scenario in SCENARIOS:

        multiplier = config["scenarios"][
            scenario
        ]["demand_multiplier"]

        raw_expected = (
            common_rate * multiplier
        )

        expected = np.clip(
            raw_expected,
            minimum,
            maximum
        )

        poisson_intensity = (
            expected * gamma_noise
        )

        incremental_intensity = np.maximum(
            poisson_intensity
            - previous_intensity,
            0.0
        )

        additional_counts = rng.poisson(
            incremental_intensity
        )

        demand_count = (
            previous_counts
            + additional_counts
        )

        scenario_columns = pd.DataFrame({
            "scenario": scenario,

            "scenario_multiplier":
                multiplier,

            "expected_demand_rate":
                expected,

            "expected_rate_was_clipped":
                raw_expected != expected,

            "demand_count":
                demand_count.astype(
                    np.int64
                ),

            "negative_binomial_dispersion":
                dispersion,

            "is_synthetic_demand":
                True,

            "demand_is_empirically_calibrated":
                False,

            "demand_data_type":
                "Synthetic Simulation Data",

            "demand_generation_seed":
                config["random_seed"],

            "demand_model_version":
                config["config_version"]
        }, index=df.index)

        result = pd.concat(
            [
                df,
                factors,
                stochastic,
                scenario_columns
            ],
            axis=1
        ).copy()

        results[scenario] = result

        previous_intensity = (
            poisson_intensity.copy()
        )

        previous_counts = (
            demand_count.copy()
        )

        print(
            f"Generated {scenario.upper()}: "
            f"{len(result):,} records | "
            f"{demand_count.sum():,} trips"
        )

    return results


# ============================================================
# 12. VALIDATE GENERATED SCENARIOS
# ============================================================

def validate_scenarios(results, config):

    for scenario, df in results.items():

        prefix = scenario.upper()

        validate(
            len(df) == EXPECTED_ROWS,
            f"{prefix} expected rows"
        )

        validate(
            df.columns.is_unique,
            f"{prefix} unique columns"
        )

        validate(
            not df.duplicated(
                ["timestamp", "zone_id"]
            ).any(),
            f"{prefix} unique primary keys"
        )

        validate(
            not df.isna().any().any(),
            f"{prefix} no missing values"
        )

        validate(
            pd.api.types.is_integer_dtype(
                df["demand_count"]
            ),
            f"{prefix} integer demand counts"
        )

        validate(
            df["demand_count"].ge(0).all(),
            f"{prefix} non-negative demand"
        )

        validate(
            np.isfinite(
                df["expected_demand_rate"]
            ).all(),
            f"{prefix} finite expected demand"
        )

        validate(
            df["expected_demand_rate"].between(
                config["bounds"][
                    "minimum_expected_demand"
                ],
                config["bounds"][
                    "maximum_expected_demand"
                ]
            ).all(),
            f"{prefix} expected demand bounds"
        )

        validate(
            df["is_synthetic_demand"].all(),
            f"{prefix} synthetic provenance"
        )

        validate(
            not df["is_taxi_demand"].any(),
            f"{prefix} no actual demand claims"
        )

        validate(
            not df[
                "demand_is_empirically_calibrated"
            ].any(),
            f"{prefix} no calibration claims"
        )

        validate(
            df.groupby("zone_id")
            .size()
            .eq(EXPECTED_HOURS)
            .all(),
            f"{prefix} complete zone coverage"
        )

        validate(
            df["scenario"].eq(
                scenario
            ).all(),
            f"{prefix} scenario labels"
        )

    low = results["low"]
    base = results["base"]
    high = results["high"]

    key_columns = [
        "timestamp",
        "zone_id"
    ]

    validate(
        low[key_columns].equals(
            base[key_columns]
        )
        and base[key_columns].equals(
            high[key_columns]
        ),
        "Identical scenario primary keys"
    )

    validate(
        (
            low["expected_demand_rate"]
            <= base["expected_demand_rate"]
        ).all()
        and (
            base["expected_demand_rate"]
            <= high["expected_demand_rate"]
        ).all(),
        "Ordered scenario expected rates"
    )

    validate(
        (
            low["demand_count"]
            <= base["demand_count"]
        ).all()
        and (
            base["demand_count"]
            <= high["demand_count"]
        ).all(),
        "Nested scenario demand counts"
    )

    validate(
        low["demand_count"].sum()
        < base["demand_count"].sum()
        < high["demand_count"].sum(),
        "Ordered total scenario demand"
    )


# ============================================================
# 13. MODEL LEAKAGE PROTECTION
# ============================================================

def build_feature_policy(
    original_df,
    results,
    groups
):

    original_columns = set(
        original_df.columns
    )

    generated_columns = [
        column
        for column in results["base"].columns
        if column not in original_columns
    ]

    prohibited = [
        column
        for column in generated_columns
        if column != "demand_count"
    ]

    candidates = groups[
        "scenario_model_candidates"
    ]

    validate(
        not (
            set(candidates)
            & set(generated_columns)
        ),
        "Original model candidates exclude generator internals"
    )

    policy = {
        "target_column": "demand_count",

        "scenario_model_candidates":
            candidates,

        "calendar_forecast_candidates":
            groups[
                "calendar_forecast_candidates"
            ],

        "fixed_context_forecast_candidates":
            groups[
                "fixed_context_forecast_candidates"
            ],

        "weather_dependent_features":
            groups[
                "weather_dependent_features"
            ],

        "generator_columns":
            generated_columns,

        "prohibited_model_input_columns":
            prohibited,

        "rules": [
            "Never use expected_demand_rate as a model input.",
            "Never use generator factor scores as model inputs.",
            "Never use random shock variables as model inputs.",
            "Never use current demand_count as a predictor of itself.",
            "Construct target lags using strictly past observations.",
            "Use chronological train-validation-test splits.",
            "Do not split nested scenario copies randomly across train and test.",
            "Fit preprocessing on training data only.",
            "Do not use realised future weather in operational forecasts.",
            "Model performance measures simulator predictability, not real Qatar demand accuracy."
        ]
    }

    path = (
        METADATA_DIR
        / "demand_model_feature_policy.json"
    )

    path.write_text(
        json.dumps(
            policy,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return policy


# ============================================================
# 14. DEMAND SUMMARY STATISTICS
# ============================================================

def summarise_scenario(
    df,
    scenario,
    config
):

    counts = df["demand_count"]

    hourly = (
        df.groupby("timestamp")[
            "demand_count"
        ].sum()
    )

    daily = (
        df.groupby("date")[
            "demand_count"
        ].sum()
    )

    fleet_size = config[
        "fleet_reference_size"
    ]

    mean = float(counts.mean())
    variance = float(counts.var())

    expected_total = float(
        df["expected_demand_rate"].sum()
    )

    actual_total = int(counts.sum())

    return {
        "scenario": scenario,

        "rows": len(df),

        "total_synthetic_trips":
            actual_total,

        "total_expected_trips":
            round(expected_total, 3),

        "mean_trips_per_zone_hour":
            round(mean, 4),

        "median_trips_per_zone_hour":
            float(counts.median()),

        "variance":
            round(variance, 4),

        "variance_to_mean_ratio":
            round(
                variance / mean,
                4
            ) if mean > 0 else None,

        "zero_demand_percentage":
            round(
                counts.eq(0).mean() * 100,
                4
            ),

        "maximum_zone_hour_demand":
            int(counts.max()),

        "p95_zone_hour_demand":
            float(counts.quantile(0.95)),

        "mean_network_hourly_demand":
            round(
                float(hourly.mean()),
                4
            ),

        "maximum_network_hourly_demand":
            int(hourly.max()),

        "p95_network_hourly_demand":
            float(hourly.quantile(0.95)),

        "mean_daily_demand":
            round(
                float(daily.mean()),
                4
            ),

        "mean_hourly_requests_per_reference_vehicle":
            round(
                float(hourly.mean())
                / fleet_size,
                4
            ),

        "expected_vs_sampled_difference_pct":
            round(
                (
                    actual_total
                    - expected_total
                )
                / expected_total * 100,
                4
            ),

        "clipped_expected_rate_records":
            int(
                df[
                    "expected_rate_was_clipped"
                ].sum()
            ),

        "peak_network_hour":
            int(
                df.groupby("hour")[
                    "demand_count"
                ].mean().idxmax()
            )
    }


# ============================================================
# 15. SAVE SCENARIO SUMMARIES
# ============================================================

def save_summaries(results, config):

    summaries = []
    zone_summaries = []
    hourly_summaries = []

    for scenario, df in results.items():

        summary = summarise_scenario(
            df,
            scenario,
            config
        )

        summaries.append(summary)

        zone_summary = (
            df.groupby(
                ["zone_id", "zone_name"],
                as_index=False
            )
            .agg(
                total_trips=(
                    "demand_count",
                    "sum"
                ),
                mean_hourly_demand=(
                    "demand_count",
                    "mean"
                ),
                maximum_hourly_demand=(
                    "demand_count",
                    "max"
                ),
                expected_trips=(
                    "expected_demand_rate",
                    "sum"
                )
            )
        )

        zone_summary.insert(
            0,
            "scenario",
            scenario
        )

        zone_summary["demand_share_pct"] = (
            zone_summary["total_trips"]
            / zone_summary["total_trips"].sum()
            * 100
        )

        zone_summaries.append(
            zone_summary
        )

        hourly_summary = (
            df.groupby(
                ["zone_name", "hour"],
                as_index=False
            )
            .agg(
                total_trips=(
                    "demand_count",
                    "sum"
                ),
                mean_demand=(
                    "demand_count",
                    "mean"
                ),
                mean_expected_demand=(
                    "expected_demand_rate",
                    "mean"
                )
            )
        )

        hourly_summary.insert(
            0,
            "scenario",
            scenario
        )

        hourly_summaries.append(
            hourly_summary
        )

    pd.DataFrame(
        summaries
    ).to_csv(
        SCENARIO_SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        zone_summaries,
        ignore_index=True
    ).to_csv(
        ZONE_SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        hourly_summaries,
        ignore_index=True
    ).to_csv(
        HOURLY_SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    return summaries


# ============================================================
# 16. DATA DICTIONARY
# ============================================================

def save_dictionary(df, policy):

    descriptions = {
        "base_demand_rate":
            "Assumed baseline trips per zone-hour.",

        "zone_scale_factor":
            "Bounded spatial scaling based on relative OSM density.",

        "temporal_factor":
            "Assumed temporal demand multiplier.",

        "cultural_factor":
            "Assumed cultural demand multiplier.",

        "environmental_factor":
            "Assumed environmental demand multiplier.",

        "geographical_factor":
            "Assumed geographical interaction multiplier.",

        "contextual_demand_rate":
            "Expected rate before scenario and stochastic effects.",

        "shared_daily_shock":
            "Random daily effect shared by all zones.",

        "zone_daily_shock":
            "Random daily effect specific to each zone.",

        "hourly_random_shock":
            "Independent zone-hour random multiplier.",

        "stochastic_factor":
            "Combined random contextual multiplier.",

        "expected_demand_rate":
            "Conditional expected demand after scenario and random effects.",

        "expected_rate_was_clipped":
            "Whether the expected rate reached configured bounds.",

        "demand_count":
            "Sampled synthetic requested trips per zone-hour.",

        "scenario":
            "Low, base or high synthetic demand scenario.",

        "scenario_multiplier":
            "Configured scenario demand scale.",

        "negative_binomial_dispersion":
            "Configured Negative Binomial dispersion parameter.",

        "is_synthetic_demand":
            "Identifies generated rather than observed demand.",

        "demand_is_empirically_calibrated":
            "Whether demand parameters were fitted to real observations.",

        "demand_data_type":
            "Synthetic Simulation Data.",

        "demand_generation_seed":
            "Random seed used for reproducibility.",

        "demand_model_version":
            "Demand configuration version."
    }

    records = []

    for column in policy[
        "generator_columns"
    ]:

        records.append({
            "column_name": column,

            "description": descriptions.get(
                column,
                column.replace("_", " ")
            ),

            "dtype": str(
                df[column].dtype
            ),

            "model_role": (
                "Target"
                if column == "demand_count"
                else "Generator audit only"
            ),

            "allowed_as_model_input":
                False,

            "missing_values": int(
                df[column].isna().sum()
            )
        })

    pd.DataFrame(records).to_csv(
        DICTIONARY_PATH,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 17. SAVE OUTPUTS AND REPORT
# ============================================================

def save_outputs(
    results,
    summaries,
    config,
    feature_report,
    policy
):

    output_files = {}

    for scenario, df in results.items():

        path = (
            SYNTHETIC_DIR
            / f"qatar_demand_{scenario}.parquet"
        )

        df.to_parquet(
            path,
            index=False,
            compression="snappy"
        )

        output_files[scenario] = {
            "path": str(
                path.relative_to(
                    PROJECT_ROOT
                )
            ),

            "rows": len(df),

            "columns": len(df.columns),

            "size_mb": round(
                path.stat().st_size
                / 1024**2,
                3
            ),

            "sha256": file_sha256(path)
        }

    save_dictionary(
        results["base"],
        policy
    )

    pd.DataFrame(checks).to_csv(
        VALIDATION_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_status": "PASS",

        "source_audit_status":
            feature_report.get(
                "source_audit_status",
                "PENDING"
            ),

        "model_name":
            config["model_name"],

        "config_version":
            config["config_version"],

        "config_sha256":
            file_sha256(CONFIG_PATH),

        "input_sha256":
            file_sha256(INPUT_PATH),

        "random_seed":
            config["random_seed"],

        "distribution":
            config["distribution"],

        "sampling_method":
            "Shared Gamma-Poisson mixture with nested Poisson increments",

        "scenario_count":
            len(results),

        "records_per_scenario":
            EXPECTED_ROWS,

        "total_scenario_records":
            sum(
                len(df)
                for df in results.values()
            ),

        "zone_count":
            EXPECTED_ZONES,

        "unique_timestamps":
            EXPECTED_HOURS,

        "fleet_reference_size":
            config["fleet_reference_size"],

        "actual_taxi_demand":
            False,

        "synthetic_demand_generated":
            True,

        "empirically_calibrated":
            False,

        "operational_forecast_ready":
            False,

        "scenario_summaries":
            summaries,

        "output_files":
            output_files,

        "prohibited_model_inputs":
            policy[
                "prohibited_model_input_columns"
            ],

        "configuration":
            config,

        "validation_checks":
            checks,

        "limitations": [
            "Demand levels are assumed rather than calibrated to Qatar taxi observations.",
            "All demand coefficients and hourly profiles are scenario assumptions.",
            "OSM density is not a measured taxi demand proxy.",
            "Geography represents a fixed December 2026 snapshot.",
            "Weather is retrospective reanalysis.",
            "Weather effects represent hypothetical requested demand, not operational safety.",
            "Cultural effects are not measured passenger behaviour.",
            "School features represent one institution.",
            "Related contextual factors may have overlapping effects.",
            "Nested scenarios are correlated and are not independent datasets.",
            "Negative Binomial dispersion is assumed, not statistically fitted.",
            "Expected-rate clipping does not impose a hard maximum on sampled trip counts.",
            "Requested trips are not completed trips.",
            "Vehicle capacity and trip durations are not enforced by the demand generator.",
            "Forecast accuracy on synthetic demand does not establish real-world forecasting accuracy.",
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

    print("\n" + "=" * 70)
    print("SYNTHETIC DEMAND GENERATION SUMMARY")
    print("=" * 70)

    display_columns = [
        "scenario",
        "total_synthetic_trips",
        "mean_trips_per_zone_hour",
        "mean_network_hourly_demand",
        "mean_daily_demand",
        "zero_demand_percentage"
    ]

    print(
        pd.DataFrame(summaries)[
            display_columns
        ].to_string(index=False)
    )

    print("\nSCENARIO DETAILS")

    for summary in summaries:

        print(
            "\n",
            summary["scenario"].upper()
        )

        print(
            "Variance-to-mean ratio:",
            summary[
                "variance_to_mean_ratio"
            ]
        )

        print(
            "Peak hour:",
            summary["peak_network_hour"]
        )

        print(
            "Maximum network hourly demand:",
            summary[
                "maximum_network_hourly_demand"
            ]
        )

        print(
            "Expected-rate clipped records:",
            summary[
                "clipped_expected_rate_records"
            ]
        )

    print("\nOUTPUT FILES")

    for item in output_files.values():

        print(
            item["path"],
            "|",
            item["size_mb"],
            "MB"
        )

    print(REPORT_PATH)
    print(VALIDATION_PATH)
    print(SCENARIO_SUMMARY_PATH)
    print(ZONE_SUMMARY_PATH)
    print(HOURLY_SUMMARY_PATH)
    print(DICTIONARY_PATH)

    print("\n" + "=" * 70)
    print("SYNTHETIC DEMAND GENERATION: SUCCESS")
    print("=" * 70)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    checks.clear()

    SYNTHETIC_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("CONTEXT-AWARE SYNTHETIC TAXI DEMAND")
    print("=" * 70)

    try:

        print("\nSTEP 1: CONFIGURATION")

        config = load_config()

        seed_sequence = np.random.SeedSequence(
            config["random_seed"]
        )

        shock_seed, sampling_seed = (
            seed_sequence.spawn(2)
        )

        shock_rng = np.random.default_rng(
            shock_seed
        )

        sampling_rng = np.random.default_rng(
            sampling_seed
        )

        print("\nSTEP 2: LOAD FEATURES")

        df, feature_report, groups = (
            load_features(config)
        )

        print("\nSTEP 3: CONTEXTUAL FACTORS")

        factors = build_contextual_rate(
            df,
            config
        )

        print(
            factors.describe()
            .round(4)
            .to_string()
        )

        print("\nSTEP 4: STOCHASTIC VARIATION")

        stochastic = (
            generate_stochastic_factors(
                df,
                config,
                shock_rng
            )
        )

        print("\nSTEP 5: GENERATE SCENARIOS")

        results = generate_scenarios(
            df,
            factors,
            stochastic,
            config,
            sampling_rng
        )

        print("\nSTEP 6: VALIDATE SCENARIOS")

        validate_scenarios(
            results,
            config
        )

        print("\nSTEP 7: MODEL FEATURE POLICY")

        policy = build_feature_policy(
            df,
            results,
            groups
        )

        print("\nSTEP 8: DEMAND SUMMARIES")

        summaries = save_summaries(
            results,
            config
        )

        print("\nSTEP 9: SAVE OUTPUTS")

        save_outputs(
            results,
            summaries,
            config,
            feature_report,
            policy
        )

    except Exception:

        pd.DataFrame(checks).to_csv(
            VALIDATION_PATH,
            index=False,
            encoding="utf-8-sig"
        )

        REPORT_PATH.write_text(
            json.dumps({
                "validation_status": "FAIL",
                "generated_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "validation_checks": checks,
                "warning":
                    "Do not use existing scenario outputs until a successful run."
            }, indent=4),
            encoding="utf-8"
        )

        raise


if __name__ == "__main__":
    main()
