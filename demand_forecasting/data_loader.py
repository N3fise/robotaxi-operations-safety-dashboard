
"""Memory-efficient data loading and quality analysis."""

import json
from collections import Counter
from datetime import datetime, timezone

import pandas as pd
import pyarrow.parquet as pq

from demand_forecasting.config import (
    DATA_SOURCE,
    SOURCE_URL,
    DATASET_CITY,
    DATASET_TYPE,
    DATASET_TIMEZONE,
    DATA_YEAR,
    DATA_MONTHS,
    ZONE_LOOKUP_FILE,
    DATA_QUALITY_REPORT,
    LOOKUP_REQUIRED_COLUMNS,
    EXCLUDED_ZONE_IDS,
    EXCLUDED_BOROUGHS,
    REQUIRED_COLUMNS,
    get_trip_file,
    ensure_directories,
)


# ==================================================
# CONFIGURATION
# ==================================================

BATCH_SIZE = 250_000

QUALITY_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "passenger_count",
    "trip_distance",
    "total_amount",
]


# ==================================================
# ZONE LOOKUP
# ==================================================


def load_zone_lookup():
    """Load and validate the taxi zone reference table."""

    if not ZONE_LOOKUP_FILE.exists():
        raise FileNotFoundError(ZONE_LOOKUP_FILE)

    zones = pd.read_csv(
        ZONE_LOOKUP_FILE,
        keep_default_na=False,
    )

    missing_columns = set(
        LOOKUP_REQUIRED_COLUMNS
    ) - set(zones.columns)

    if missing_columns:
        raise ValueError(
            f"Missing lookup columns: {missing_columns}"
        )

    # Validate zone identifiers
    zone_ids = pd.to_numeric(
        zones["LocationID"],
        errors="coerce",
    )

    if zone_ids.isna().any():
        raise ValueError("Missing or invalid zone identifiers.")

    if (zone_ids % 1 != 0).any():
        raise ValueError("Non-integer zone identifiers.")

    zones["LocationID"] = zone_ids.astype(int)

    if zones["LocationID"].duplicated().any():
        raise ValueError("Duplicate zone identifiers.")

    # Normalise reference labels
    for column in ["Borough", "Zone", "service_zone"]:
        zones[column] = zones[column].astype(str).str.strip()

    # Validate labels only for eligible zones
    eligible = zones.loc[
        ~zones["LocationID"].isin(EXCLUDED_ZONE_IDS)
        & ~zones["Borough"].isin(EXCLUDED_BOROUGHS)
    ]

    invalid_labels = {"", "n/a", "na", "nan", "null", "unknown"}

    for column in ["Borough", "Zone"]:
        invalid = eligible[column].str.lower().isin(
            invalid_labels
        )

        if invalid.any():
            raise ValueError(
                f"Invalid {column} labels in eligible zones: "
                f"{eligible.loc[invalid, 'LocationID'].tolist()}"
            )

    return zones



def get_eligible_zones(zones):
    """Return zones included in the NYC forecasting scope."""

    eligible = zones.loc[
        ~zones["LocationID"].isin(EXCLUDED_ZONE_IDS)
        & ~zones["Borough"].isin(EXCLUDED_BOROUGHS)
    ].copy()

    return eligible.reset_index(drop=True)


# ==================================================
# PARQUET VALIDATION
# ==================================================

def validate_trip_file(file_path):
    """Validate file existence and required columns."""

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    parquet_file = pq.ParquetFile(file_path)

    columns = parquet_file.schema_arrow.names

    missing_columns = set(
        REQUIRED_COLUMNS + QUALITY_COLUMNS
    ) - set(columns)

    if missing_columns:
        raise ValueError(
            f"Missing trip columns: {missing_columns}"
        )

    return parquet_file


# ==================================================
# BATCH READER
# ==================================================

def iter_trip_batches(
    file_path,
    columns=None,
    batch_size=BATCH_SIZE,
):
    """Read Parquet records in memory-efficient batches."""

    parquet_file = validate_trip_file(file_path)

    selected_columns = (
        QUALITY_COLUMNS if columns is None else columns
    )

    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=selected_columns,
    ):
        yield batch.to_pandas()


# ==================================================
# DATA QUALITY ANALYSIS
# ==================================================

def analyse_month(year, month, zones):
    """Analyse one monthly trip dataset without modifying it."""

    file_path = get_trip_file(year, month)

    parquet_file = validate_trip_file(file_path)

    valid_zone_ids = set(zones["LocationID"])

    eligible_zone_ids = set(
        get_eligible_zones(zones)["LocationID"]
    )

    month_start = pd.Timestamp(
        year=year,
        month=month,
        day=1,
    )

    month_end = month_start + pd.offsets.MonthBegin(1)

    counts = Counter()
    missing_values = Counter()

    earliest_pickup = None
    latest_pickup = None

    print(f"\nAnalysing: {file_path.name}")
    print(f"Expected rows: {parquet_file.metadata.num_rows:,}")

    for batch_number, df in enumerate(
        iter_trip_batches(file_path),
        start=1,
    ):
        counts["total_rows"] += len(df)

        # Missing value analysis
        for column in QUALITY_COLUMNS:
            missing_values[column] += int(
                df[column].isna().sum()
            )

        # Timestamp analysis
        pickup = pd.to_datetime(
            df["tpep_pickup_datetime"],
            errors="coerce",
        )

        dropoff = pd.to_datetime(
            df["tpep_dropoff_datetime"],
            errors="coerce",
        )

        valid_pickup = pickup.notna()

        outside_month = valid_pickup & (
            (pickup < month_start)
            | (pickup >= month_end)
        )

        counts["invalid_pickup_datetime"] += int(
            pickup.isna().sum()
        )

        counts["invalid_dropoff_datetime"] += int(
            dropoff.isna().sum()
        )

        counts["pickup_outside_month"] += int(
            outside_month.sum()
        )

        if valid_pickup.any():
            batch_min = pickup.min()
            batch_max = pickup.max()

            earliest_pickup = (
                batch_min
                if earliest_pickup is None
                else min(earliest_pickup, batch_min)
            )

            latest_pickup = (
                batch_max
                if latest_pickup is None
                else max(latest_pickup, batch_max)
            )

        # Zone analysis
        pickup_zone = df["PULocationID"]
        dropoff_zone = df["DOLocationID"]

        unknown_pickup = (
            pickup_zone.notna()
            & ~pickup_zone.isin(valid_zone_ids)
        )

        unknown_dropoff = (
            dropoff_zone.notna()
            & ~dropoff_zone.isin(valid_zone_ids)
        )

        excluded_pickup = (
            pickup_zone.isin(valid_zone_ids)
            & ~pickup_zone.isin(eligible_zone_ids)
        )

        counts["unknown_pickup_zone"] += int(
            unknown_pickup.sum()
        )

        counts["unknown_dropoff_zone"] += int(
            unknown_dropoff.sum()
        )

        counts["excluded_pickup_zone"] += int(
            excluded_pickup.sum()
        )

        # Trip duration analysis
        duration_minutes = (
            dropoff - pickup
        ).dt.total_seconds() / 60

        counts["non_positive_duration"] += int(
            (duration_minutes <= 0).sum()
        )

        counts["duration_over_180_minutes"] += int(
            (duration_minutes > 180).sum()
        )

        # Distance analysis
        distance = df["trip_distance"]

        counts["negative_distance"] += int(
            (distance < 0).sum()
        )

        counts["zero_distance"] += int(
            (distance == 0).sum()
        )

        counts["distance_over_100_miles"] += int(
            (distance > 100).sum()
        )

        # Passenger analysis
        passengers = df["passenger_count"]

        counts["non_positive_passenger_count"] += int(
            (passengers <= 0).sum()
        )

        counts["passenger_count_over_6"] += int(
            (passengers > 6).sum()
        )

        # Fare analysis
        total_amount = df["total_amount"]

        counts["negative_total_amount"] += int(
            (total_amount < 0).sum()
        )

        counts["zero_total_amount"] += int(
            (total_amount == 0).sum()
        )

        # Core forecasting eligibility
        eligible = (
            valid_pickup
            & ~outside_month
            & pickup_zone.isin(eligible_zone_ids)
        )

        counts["forecast_eligible_rows"] += int(
            eligible.sum()
        )

        counts["forecast_ineligible_rows"] += int(
            (~eligible).sum()
        )

        print(
            f"Batch {batch_number:02d} | "
            f"Rows processed: {counts['total_rows']:,}"
        )

    # Reconcile row counts
    total_rows = counts["total_rows"]

    if total_rows != parquet_file.metadata.num_rows:
        raise ValueError("Parquet row count mismatch.")

    if (
        counts["forecast_eligible_rows"]
        + counts["forecast_ineligible_rows"]
        != total_rows
    ):
        raise ValueError("Eligibility row count mismatch.")

    missing_percentages = {
        column: round(
            value / total_rows * 100, 4
        ) if total_rows else 0.0
        for column, value in missing_values.items()
    }

    return {
        "file_name": file_path.name,
        "year": year,
        "month": month,
        "file_size_bytes": file_path.stat().st_size,
        "row_groups": parquet_file.num_row_groups,
        "schema_columns": parquet_file.schema_arrow.names,
        "total_rows": total_rows,
        "earliest_pickup": (
            str(earliest_pickup)
            if earliest_pickup is not None
            else None
        ),
        "latest_pickup": (
            str(latest_pickup)
            if latest_pickup is not None
            else None
        ),
        "missing_values": dict(missing_values),
        "missing_percentages": missing_percentages,
        "quality_counts": dict(counts),
        "forecast_eligible_percentage": round(
            counts["forecast_eligible_rows"]
            / total_rows * 100, 4
        ) if total_rows else 0.0,
        "row_reconciliation": "PASS",
    }


# ==================================================
# QUALITY REPORT
# ==================================================

def generate_quality_report():
    """Generate a reproducible dataset quality report."""

    ensure_directories()

    zones = load_zone_lookup()
    eligible_zones = get_eligible_zones(zones)

    monthly_reports = [
        analyse_month(DATA_YEAR, month, zones)
        for month in DATA_MONTHS
    ]

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": DATA_SOURCE,
        "source_url": SOURCE_URL,
        "city": DATASET_CITY,
        "data_type": DATASET_TYPE,
        "source_timezone": DATASET_TIMEZONE,
        "year": DATA_YEAR,
        "months": list(DATA_MONTHS),
        "batch_size": BATCH_SIZE,
        "zone_lookup": {
            "total_zones": len(zones),
            "eligible_zones": len(eligible_zones),
            "excluded_zone_ids": list(EXCLUDED_ZONE_IDS),
            "excluded_boroughs": list(EXCLUDED_BOROUGHS),
            "borough_distribution": {
                str(key): int(value)
                for key, value in eligible_zones[
                    "Borough"
                ].value_counts().items()
            },
        },
        "total_rows": sum(
            item["total_rows"]
            for item in monthly_reports
        ),
        "monthly_reports": monthly_reports,
        "methodology": {
            "records_removed": False,
            "quality_flags_may_overlap": True,
            "forecast_eligibility": (
                "Valid pickup timestamp within source month "
                "and eligible pickup zone."
            ),
            "quality_thresholds_are_diagnostic": True,
            "target_definition": (
                "Observed taxi trip records by pickup "
                "hour and zone, not total passenger requests."
            ),
        },
    }

    with DATA_QUALITY_REPORT.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return report


# ==================================================
# COMMAND LINE ENTRY POINT
# ==================================================

def main():
    report = generate_quality_report()

    print("\n" + "=" * 55)
    print("DATA QUALITY ANALYSIS COMPLETE")
    print("=" * 55)

    print(f"Source: {report['source']}")
    print(f"City: {report['city']}")
    print(f"Total records: {report['total_rows']:,}")
    print(
        "Total reference zones:",
        report["zone_lookup"]["total_zones"],
    )
    print(
        "Eligible zones:",
        report["zone_lookup"]["eligible_zones"],
    )

    for month_report in report["monthly_reports"]:
        print("\n===== MONTHLY QUALITY SUMMARY =====")
        print("File:", month_report["file_name"])
        print("Earliest:", month_report["earliest_pickup"])
        print("Latest:", month_report["latest_pickup"])

        for key, value in month_report[
            "quality_counts"
        ].items():
            print(f"{key}: {value:,}")

        print("\n===== MISSING VALUES =====")

        for key, value in month_report[
            "missing_values"
        ].items():
            print(f"{key}: {value:,}")

        print(
            "\nForecast eligibility:",
            f"{month_report['forecast_eligible_percentage']}%",
        )

        print(
            "Row reconciliation:",
            month_report["row_reconciliation"],
        )

    print("\nReport saved to:", DATA_QUALITY_REPORT)


if __name__ == "__main__":
    main()
