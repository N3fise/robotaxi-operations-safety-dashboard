
"""Clean and aggregate NYC taxi records into hourly demand."""

import json
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from demand_forecasting.config import (
    DATA_YEAR,
    DATA_MONTHS,
    DATA_SOURCE,
    DATASET_CITY,
    DATASET_TYPE,
    DATASET_TIMEZONE,
    PICKUP_TIME_COLUMN,
    PICKUP_ZONE_COLUMN,
    TARGET_COLUMN,
    AGGREGATION_FREQUENCY,
    HOURLY_DEMAND_FILE,
    DATA_QUALITY_REPORT,
    METADATA_DIR,
    get_trip_file,
    ensure_directories,
)

from demand_forecasting.data_loader import (
    load_zone_lookup,
    get_eligible_zones,
    iter_trip_batches,
    validate_trip_file,
)


# ==================================================
# OUTPUT CONFIGURATION
# ==================================================

PREPROCESSING_REPORT = (
    METADATA_DIR / "preprocessing_report.json"
)

TIMESTAMP_COLUMN = "timestamp"
ZONE_COLUMN = "zone_id"


# ==================================================
# DATA CLEANING
# ==================================================

def clean_trip_batch(
    df,
    eligible_zone_ids,
    month_start,
    month_end,
):
    """Keep records with valid pickup time and zone."""

    pickup = pd.to_datetime(
        df[PICKUP_TIME_COLUMN],
        errors="coerce",
    )

    pickup_zone = df[PICKUP_ZONE_COLUMN]

    valid_timestamp = pickup.notna()

    within_month = (
        (pickup >= month_start)
        & (pickup < month_end)
    )

    valid_zone = pickup_zone.isin(
        eligible_zone_ids
    )

    # Mutually exclusive rejection reasons
    invalid_timestamp = ~valid_timestamp

    outside_month = (
        valid_timestamp
        & ~within_month
    )

    invalid_zone = (
        valid_timestamp
        & within_month
        & ~valid_zone
    )

    eligible = (
        valid_timestamp
        & within_month
        & valid_zone
    )

    cleaned = pd.DataFrame({
        TIMESTAMP_COLUMN: pickup.loc[
            eligible
        ].dt.floor(AGGREGATION_FREQUENCY),

        ZONE_COLUMN: pickup_zone.loc[
            eligible
        ].astype(int),
    })

    statistics = {
        "raw_rows": len(df),
        "invalid_timestamp": int(
            invalid_timestamp.sum()
        ),
        "outside_month": int(
            outside_month.sum()
        ),
        "invalid_or_excluded_zone": int(
            invalid_zone.sum()
        ),
        "retained_rows": len(cleaned),
        "removed_rows": int(
            (~eligible).sum()
        ),
    }

    rejected_total = (
        statistics["invalid_timestamp"]
        + statistics["outside_month"]
        + statistics["invalid_or_excluded_zone"]
    )

    if rejected_total != statistics["removed_rows"]:
        raise ValueError(
            "Rejection reason reconciliation failed."
        )

    if (
        statistics["retained_rows"]
        + statistics["removed_rows"]
        != statistics["raw_rows"]
    ):
        raise ValueError(
            "Cleaning row reconciliation failed."
        )

    return cleaned, statistics


# ==================================================
# HOURLY AGGREGATION
# ==================================================

def aggregate_month(year, month, eligible_zones):
    """Aggregate one month using memory-efficient batches."""

    file_path = get_trip_file(year, month)

    parquet_file = validate_trip_file(file_path)

    eligible_zone_ids = set(
        eligible_zones["LocationID"]
    )

    month_start = pd.Timestamp(
        year=year,
        month=month,
        day=1,
    )

    month_end = (
        month_start + pd.offsets.MonthBegin(1)
    )

    statistics = Counter()
    aggregated_batches = []

    print(f"\nProcessing: {file_path.name}")

    for batch_number, df in enumerate(
        iter_trip_batches(
            file_path,
            columns=[
                PICKUP_TIME_COLUMN,
                PICKUP_ZONE_COLUMN,
            ],
        ),
        start=1,
    ):
        cleaned, batch_stats = clean_trip_batch(
            df,
            eligible_zone_ids,
            month_start,
            month_end,
        )

        statistics.update(batch_stats)

        aggregated = (
            cleaned
            .groupby([
                TIMESTAMP_COLUMN,
                ZONE_COLUMN,
            ])
            .size()
            .rename(TARGET_COLUMN)
        )

        aggregated_batches.append(aggregated)

        print(
            f"Batch {batch_number:02d} | "
            f"Processed: {statistics['raw_rows']:,} | "
            f"Retained: {statistics['retained_rows']:,}"
        )

    if (
        statistics["raw_rows"]
        != parquet_file.metadata.num_rows
    ):
        raise ValueError(
            "Raw Parquet row count mismatch."
        )

    if not aggregated_batches:
        raise ValueError("No trip batches found.")

    # Combine counts across batch boundaries
    combined = (
        pd.concat(aggregated_batches)
        .groupby(level=[0, 1])
        .sum()
    )

    # Complete local-clock hourly grid
    hours = pd.date_range(
        start=month_start,
        end=month_end,
        freq=AGGREGATION_FREQUENCY,
        inclusive="left",
    )

    full_index = pd.MultiIndex.from_product(
        [
            hours,
            sorted(eligible_zone_ids),
        ],
        names=[
            TIMESTAMP_COLUMN,
            ZONE_COLUMN,
        ],
    )

    hourly = (
        combined
        .reindex(full_index, fill_value=0)
        .rename(TARGET_COLUMN)
        .reset_index()
    )

    hourly[TARGET_COLUMN] = (
        hourly[TARGET_COLUMN].astype("int64")
    )

    # Attach geographic reference information
    zone_reference = eligible_zones[
        ["LocationID", "Borough", "Zone"]
    ].rename(columns={
        "LocationID": ZONE_COLUMN,
        "Borough": "borough",
        "Zone": "zone_name",
    })

    hourly = hourly.merge(
        zone_reference,
        on=ZONE_COLUMN,
        how="left",
        validate="many_to_one",
    )

    hourly = hourly.sort_values(
        [TIMESTAMP_COLUMN, ZONE_COLUMN]
    ).reset_index(drop=True)

    # Validate monthly output
    expected_rows = (
        len(hours) * len(eligible_zone_ids)
    )

    if len(hourly) != expected_rows:
        raise ValueError(
            "Hourly grid row count mismatch."
        )

    if hourly.duplicated(
        [TIMESTAMP_COLUMN, ZONE_COLUMN]
    ).any():
        raise ValueError(
            "Duplicate hour-zone combinations."
        )

    if hourly.isna().any().any():
        raise ValueError(
            "Missing values in hourly dataset."
        )

    if (hourly[TARGET_COLUMN] < 0).any():
        raise ValueError(
            "Negative trip counts detected."
        )

    if (
        int(hourly[TARGET_COLUMN].sum())
        != statistics["retained_rows"]
    ):
        raise ValueError(
            "Aggregated trip count mismatch."
        )

    report = {
        "year": year,
        "month": month,
        **dict(statistics),
        "total_hours": len(hours),
        "total_zones": len(eligible_zone_ids),
        "expected_hourly_rows": expected_rows,
        "actual_hourly_rows": len(hourly),
        "aggregated_trip_count": int(
            hourly[TARGET_COLUMN].sum()
        ),
        "zero_demand_rows": int(
            (hourly[TARGET_COLUMN] == 0).sum()
        ),
        "nonzero_demand_rows": int(
            (hourly[TARGET_COLUMN] > 0).sum()
        ),
        "mean_hourly_zone_demand": round(
            float(hourly[TARGET_COLUMN].mean()), 4
        ),
        "maximum_hourly_zone_demand": int(
            hourly[TARGET_COLUMN].max()
        ),
        "validation": "PASS",
    }

    return hourly, report


# ==================================================
# QUALITY REPORT RECONCILIATION
# ==================================================

def reconcile_quality_report(monthly_reports):
    """Compare preprocessing results with prior quality analysis."""

    if not DATA_QUALITY_REPORT.exists():
        raise FileNotFoundError(
            "Run data_loader before preprocessing."
        )

    with DATA_QUALITY_REPORT.open(
        encoding="utf-8"
    ) as file:
        quality = json.load(file)

    quality_months = {
        (item["year"], item["month"]): item
        for item in quality["monthly_reports"]
    }

    for report in monthly_reports:

        key = (report["year"], report["month"])

        if key not in quality_months:
            raise ValueError(
                f"Missing quality report for {key}."
            )

        counts = quality_months[key][
            "quality_counts"
        ]

        if (
            report["raw_rows"]
            != counts["total_rows"]
        ):
            raise ValueError(
                f"Raw row mismatch for {key}."
            )

        if (
            report["retained_rows"]
            != counts["forecast_eligible_rows"]
        ):
            raise ValueError(
                f"Retained row mismatch for {key}."
            )

        if (
            report["removed_rows"]
            != counts["forecast_ineligible_rows"]
        ):
            raise ValueError(
                f"Removed row mismatch for {key}."
            )

    return "PASS"


# ==================================================
# PREPROCESSING PIPELINE
# ==================================================

def run_preprocessing():
    """Create the complete hourly demand dataset."""

    ensure_directories()

    zones = load_zone_lookup()
    eligible_zones = get_eligible_zones(zones)

    datasets = []
    monthly_reports = []

    for month in DATA_MONTHS:

        hourly, report = aggregate_month(
            DATA_YEAR,
            month,
            eligible_zones,
        )

        datasets.append(hourly)
        monthly_reports.append(report)

    hourly_demand = (
        pd.concat(datasets, ignore_index=True)
        .sort_values([
            TIMESTAMP_COLUMN,
            ZONE_COLUMN,
        ])
        .reset_index(drop=True)
    )

    if hourly_demand.duplicated(
        [TIMESTAMP_COLUMN, ZONE_COLUMN]
    ).any():
        raise ValueError(
            "Duplicate hour-zone rows in final dataset."
        )

    quality_reconciliation = (
        reconcile_quality_report(monthly_reports)
    )

    total_raw = sum(
        item["raw_rows"]
        for item in monthly_reports
    )

    total_retained = sum(
        item["retained_rows"]
        for item in monthly_reports
    )

    total_removed = sum(
        item["removed_rows"]
        for item in monthly_reports
    )

    total_aggregated = int(
        hourly_demand[TARGET_COLUMN].sum()
    )

    if total_raw != total_retained + total_removed:
        raise ValueError(
            "Final cleaning reconciliation failed."
        )

    if total_aggregated != total_retained:
        raise ValueError(
            "Final aggregation reconciliation failed."
        )

    hourly_demand.to_parquet(
        HOURLY_DEMAND_FILE,
        index=False,
        compression="snappy",
    )

    report = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": DATA_SOURCE,
        "city": DATASET_CITY,
        "data_type": DATASET_TYPE,
        "source_timezone": DATASET_TIMEZONE,
        "timestamp_representation": (
            "Naive NYC local-clock timestamps"
        ),
        "year": DATA_YEAR,
        "months": list(DATA_MONTHS),
        "raw_rows": total_raw,
        "retained_rows": total_retained,
        "removed_rows": total_removed,
        "hourly_dataset_rows": len(hourly_demand),
        "aggregated_trip_count": total_aggregated,
        "total_zones": len(eligible_zones),
        "zero_demand_rows": int(
            (hourly_demand[TARGET_COLUMN] == 0).sum()
        ),
        "columns": hourly_demand.columns.tolist(),
        "start_timestamp": str(
            hourly_demand[TIMESTAMP_COLUMN].min()
        ),
        "end_timestamp": str(
            hourly_demand[TIMESTAMP_COLUMN].max()
        ),
        "quality_report_reconciliation": (
            quality_reconciliation
        ),
        "monthly_reports": monthly_reports,
        "methodology": {
            "aggregation": "Hourly pickup counts by zone",
            "zero_filled_hours": True,
            "raw_data_modified": False,
            "target_definition": (
                "Eligible observed taxi trip records, "
                "not total passenger requests."
            ),
            "secondary_quality_flags_removed": False,
            "deduplication_applied": False,
            "dst_handling": (
                "Local-clock aggregation; DST-aware "
                "handling required before full-year use."
            ),
        },
        "validation": "PASS",
    }

    with PREPROCESSING_REPORT.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return hourly_demand, report


# ==================================================
# COMMAND LINE ENTRY POINT
# ==================================================

def main():

    hourly, report = run_preprocessing()

    print("\n" + "=" * 55)
    print("DATA PREPROCESSING COMPLETE")
    print("=" * 55)

    print(f"Raw records: {report['raw_rows']:,}")
    print(f"Retained records: {report['retained_rows']:,}")
    print(f"Removed records: {report['removed_rows']:,}")
    print(f"Hourly dataset rows: {len(hourly):,}")
    print(f"Total zones: {report['total_zones']}")
    print(
        f"Aggregated trip count: "
        f"{report['aggregated_trip_count']:,}"
    )
    print(
        f"Zero demand rows: "
        f"{report['zero_demand_rows']:,}"
    )

    print("\n===== DATASET PREVIEW =====")
    print(hourly.head(10).to_string(index=False))

    print("\n===== VALIDATION =====")
    print(
        "Quality report reconciliation:",
        report["quality_report_reconciliation"],
    )
    print("Final validation:", report["validation"])

    print("\nDataset saved to:", HOURLY_DEMAND_FILE)
    print("Report saved to:", PREPROCESSING_REPORT)


if __name__ == "__main__":
    main()
