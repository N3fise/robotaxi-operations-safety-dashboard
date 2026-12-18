
"""Central configuration for the demand forecasting module."""

from pathlib import Path


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEMAND_DATA_DIR = PROJECT_ROOT / "data" / "demand"

RAW_DATA_DIR = DEMAND_DATA_DIR / "raw"
PROCESSED_DATA_DIR = DEMAND_DATA_DIR / "processed"
FEATURE_DATA_DIR = DEMAND_DATA_DIR / "features"
FORECAST_DATA_DIR = DEMAND_DATA_DIR / "forecasts"
METADATA_DIR = DEMAND_DATA_DIR / "metadata"

MODEL_DIR = PROJECT_ROOT / "models" / "demand"


# ==================================================
# DATA SOURCES
# ==================================================

DATA_SOURCE = "NYC Taxi and Limousine Commission"

SOURCE_URL = (
    "https://www.nyc.gov/site/tlc/about/"
    "tlc-trip-record-data.page"
)

DATASET_TYPE = "Real Public Data"
DATASET_CITY = "New York City"
DATASET_TIMEZONE = "America/New_York"

DATA_YEAR = 2025
DATA_MONTHS = (1,)

ZONE_LOOKUP_FILE = RAW_DATA_DIR / "taxi_zone_lookup.csv"

HOURLY_DEMAND_FILE = (
    PROCESSED_DATA_DIR / "nyc_hourly_demand.parquet"
)

DATA_QUALITY_REPORT = (
    METADATA_DIR / "data_quality_report.json"
)


# ==================================================
# DATA SCHEMA
# ==================================================

PICKUP_TIME_COLUMN = "tpep_pickup_datetime"
DROPOFF_TIME_COLUMN = "tpep_dropoff_datetime"

PICKUP_ZONE_COLUMN = "PULocationID"
DROPOFF_ZONE_COLUMN = "DOLocationID"

REQUIRED_COLUMNS = [
    PICKUP_TIME_COLUMN,
    PICKUP_ZONE_COLUMN,
]

LOOKUP_REQUIRED_COLUMNS = [
    "LocationID",
    "Borough",
    "Zone",
    "service_zone",
]

TARGET_COLUMN = "trip_count"

AGGREGATION_FREQUENCY = "h"

EXCLUDED_ZONE_IDS = (264, 265)
EXCLUDED_BOROUGHS = ("Unknown", "EWR")


# ==================================================
# FORECASTING PARAMETERS
# ==================================================

RANDOM_SEED = 42

FORECAST_HORIZONS = (1, 6, 24)

LAG_HOURS = (1, 2, 3, 24, 48, 168)

ROLLING_WINDOWS = (3, 6, 24, 168)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ==================================================
# SYNTHETIC DOHA SIMULATION
# ==================================================

DOHA_ZONES = (
    "West Bay",
    "The Pearl",
    "Lusail",
    "Msheireb",
    "Education City",
)

DOHA_TIMEZONE = "Asia/Qatar"
DOHA_DATASET_TYPE = "Synthetic Simulation Data"


# ==================================================
# UTILITY FUNCTIONS
# ==================================================

def get_trip_file(year: int, month: int) -> Path:
    """Return the expected monthly Parquet file path."""

    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12.")

    return RAW_DATA_DIR / (
        f"yellow_tripdata_{year}-{month:02d}.parquet"
    )


def ensure_directories() -> None:
    """Create required directories if they do not exist."""

    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FEATURE_DATA_DIR,
        FORECAST_DATA_DIR,
        METADATA_DIR,
        MODEL_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
