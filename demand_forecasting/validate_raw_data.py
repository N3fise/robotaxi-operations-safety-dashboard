
"""Validate all monthly NYC taxi source files."""

import json
from datetime import datetime, timezone

import pyarrow.parquet as pq

from demand_forecasting.config import (
    DATA_YEAR,
    METADATA_DIR,
    REQUIRED_COLUMNS,
    get_trip_file,
    ensure_directories,
)

from demand_forecasting.data_loader import (
    QUALITY_COLUMNS,
)


def validate_raw_data():

    ensure_directories()

    reports = []
    total_rows = 0
    total_bytes = 0

    required = set(
        REQUIRED_COLUMNS + QUALITY_COLUMNS
    )

    print("=" * 65)
    print("FULL-YEAR RAW DATA VALIDATION")
    print("=" * 65)

    for month in range(1, 13):

        path = get_trip_file(DATA_YEAR, month)

        report = {
            "month": month,
            "file_name": path.name,
        }

        try:

            if not path.exists():
                raise FileNotFoundError(path.name)

            parquet = pq.ParquetFile(path)

            schema = parquet.schema_arrow

            missing = required - set(schema.names)

            if missing:
                raise ValueError(
                    f"Missing columns: {sorted(missing)}"
                )

            rows = parquet.metadata.num_rows
            size = path.stat().st_size

            if rows <= 0:
                raise ValueError("Empty dataset.")

            report.update({
                "rows": rows,
                "size_bytes": size,
                "row_groups": parquet.num_row_groups,
                "columns": schema.names,
                "status": "PASS",
            })

            total_rows += rows
            total_bytes += size

            print(
                f"{path.name} | "
                f"{rows:>12,} rows | "
                f"{size / 1024**2:>8.2f} MB | PASS"
            )

        except Exception as error:

            report.update({
                "status": "FAIL",
                "error": str(error),
            })

            print(f"{path.name} | FAIL | {error}")

        reports.append(report)

    passed = sum(
        item["status"] == "PASS"
        for item in reports
    )

    result = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "year": DATA_YEAR,
        "expected_files": 12,
        "passed_files": passed,
        "failed_files": 12 - passed,
        "total_rows": total_rows,
        "total_size_bytes": total_bytes,
        "validation_scope": (
            "File presence, Parquet metadata, "
            "required columns and nonempty datasets"
        ),
        "monthly_files": reports,
        "validation": (
            "PASS" if passed == 12 else "FAIL"
        ),
    }

    report_path = (
        METADATA_DIR / "raw_data_manifest.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Passed files: {passed}/12")
    print(f"Total rows: {total_rows:,}")
    print(
        f"Total size: "
        f"{total_bytes / 1024**2:.2f} MB"
    )
    print(f"Validation: {result['validation']}")
    print(f"Report: {report_path}")

    return result


if __name__ == "__main__":

    result = validate_raw_data()

    if result["validation"] != "PASS":
        raise SystemExit(1)
