import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QATAR_DATA_DIR = PROJECT_ROOT / "data" / "qatar"
CULTURAL_DIR = QATAR_DATA_DIR / "raw" / "cultural"
METADATA_DIR = QATAR_DATA_DIR / "metadata"

SOURCE_REGISTRY = METADATA_DIR / "source_registry.json"

TIMEZONE = "Asia/Qatar"


# ==================================================
# SOURCES
# ==================================================

SOURCES = [
    {
        "source_id": "QAT-C004",
        "title": "Public Holiday Announcements 2025",
        "publisher": "Amiri Diwan",
        "url": "https://www.diwan.gov.qa/",
        "year": 2025,
        "source_type": "Government Announcement",
        "verification_status": "Exact source URL pending"
    },
    {
        "source_id": "QAT-C005",
        "title": "Public Holiday Announcements 2026",
        "publisher": "Amiri Diwan",
        "url": "https://www.diwan.gov.qa/",
        "year": 2026,
        "source_type": "Government Announcement",
        "verification_status": "Exact source URL pending"
    },
    {
        "source_id": "QAT-C006",
        "title": "Ramadan Working Hours 2025",
        "publisher": "Qatar Cabinet",
        "url": "https://www.cm.gov.qa/",
        "year": 2025,
        "source_type": "Government Announcement",
        "verification_status": "Exact source URL pending"
    },
    {
        "source_id": "QAT-C007",
        "title": "Ramadan Working Hours 2026",
        "publisher": "Qatar Cabinet",
        "url": "https://www.cm.gov.qa/",
        "year": 2026,
        "source_type": "Government Announcement",
        "verification_status": "Exact source URL pending"
    },
    {
        "source_id": "QAT-C008",
        "title": "Qatar Labour Law No. 14 of 2004 - Article 73",
        "publisher": "State of Qatar",
        "url": "https://www.almeezan.qa/",
        "source_type": "Legislation",
        "verification_status": "Exact source URL pending"
    }
]


# ==================================================
# DIRECTORY SETUP
# ==================================================

def ensure_directories():

    CULTURAL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True, exist_ok=True
    )


# ==================================================
# PUBLIC HOLIDAYS
# ==================================================

def build_public_holidays():

    records = [
        (
            "PH001", 2025,
            "National Sports Day",
            "2025-02-11", "2025-02-11",
            "National Holiday", "QAT-C004"
        ),
        (
            "PH002", 2025,
            "Eid Al-Fitr",
            "2025-03-30", "2025-04-07",
            "Public Sector", "QAT-C004"
        ),
        (
            "PH003", 2025,
            "Eid Al-Adha",
            "2025-06-05", "2025-06-09",
            "Public Sector", "QAT-C004"
        ),
        (
            "PH004", 2025,
            "National Day",
            "2025-12-18", "2025-12-18",
            "National Holiday", "QAT-C004"
        ),
        (
            "PH005", 2026,
            "National Sports Day",
            "2026-02-10", "2026-02-10",
            "National Holiday", "QAT-C005"
        ),
        (
            "PH006", 2026,
            "Eid Al-Fitr",
            "2026-03-17", "2026-03-23",
            "Public Sector", "QAT-C005"
        ),
        (
            "PH007", 2026,
            "Eid Al-Adha",
            "2026-05-26", "2026-05-30",
            "Public Sector", "QAT-C005"
        ),
        (
            "PH008", 2026,
            "National Day",
            "2026-12-18", "2026-12-18",
            "National Holiday", "QAT-C005"
        )
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "holiday_id",
            "year",
            "holiday_name",
            "start_date",
            "end_date",
            "sector_scope",
            "source_id"
        ]
    )

    start = pd.to_datetime(df["start_date"])
    end = pd.to_datetime(df["end_date"])

    df["duration_days"] = (
        end - start
    ).dt.days + 1

    df["holiday_category"] = df[
        "holiday_name"
    ].map({
        "National Sports Day": "National",
        "National Day": "National",
        "Eid Al-Fitr": "Religious",
        "Eid Al-Adha": "Religious"
    })

    df["schedule_status"] = "Pending Source Review"

    df.loc[
        df["holiday_name"] == "National Day",
        "schedule_status"
    ] = "Fixed Annual Date"

    df["timezone"] = TIMEZONE
    df["data_type"] = "Holiday Schedule"
    df["is_taxi_demand"] = False

    return df


# ==================================================
# RAMADAN WORKING HOURS
# ==================================================

def build_ramadan_working_hours():

    records = [
        (
            "RW001", 2025,
            "Public Sector",
            "09:00", "14:00",
            5, None,
            "10:00", 30,
            "QAT-C006"
        ),
        (
            "RW002", 2025,
            "Labour Law Covered Workers",
            None, None,
            6, 36,
            None, None,
            "QAT-C008"
        ),
        (
            "RW003", 2026,
            "Public Sector",
            "09:00", "14:00",
            5, None,
            "10:00", 30,
            "QAT-C007"
        ),
        (
            "RW004", 2026,
            "Labour Law Covered Workers",
            None, None,
            6, 36,
            None, None,
            "QAT-C008"
        )
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "schedule_id",
            "year",
            "sector",
            "start_time",
            "end_time",
            "daily_working_hours",
            "weekly_max_hours",
            "flexible_start_limit",
            "remote_work_max_percent",
            "source_id"
        ]
    )

    df["period"] = "Ramadan"

    df["schedule_type"] = df["sector"].map({
        "Public Sector": "Announced Schedule",
        "Labour Law Covered Workers": "Legal Maximum"
    })

    df["notes"] = df["sector"].map({
        "Public Sector": (
            "Education and health sector exceptions "
            "may apply. Initial announced policy."
        ),
        "Labour Law Covered Workers": (
            "Actual start and end times depend "
            "on employer arrangements."
        )
    })

    df["verification_status"] = "Pending Source Review"
    df["timezone"] = TIMEZONE
    df["data_type"] = "Working Schedule"
    df["is_taxi_demand"] = False

    return df


# ==================================================
# DATA VALIDATION
# ==================================================

def validate_data(holidays, working_hours):

    source_ids = {
        source["source_id"]
        for source in SOURCES
    }

    # Holiday validation

    assert len(holidays) == 8
    assert holidays["holiday_id"].is_unique
    assert not holidays.isna().any().any()

    assert set(holidays["year"]) == {
        2025, 2026
    }

    assert (
        holidays.groupby("year").size().to_dict()
        == {2025: 4, 2026: 4}
    )

    start = pd.to_datetime(
        holidays["start_date"]
    )

    end = pd.to_datetime(
        holidays["end_date"]
    )

    assert (end >= start).all()

    assert (
        start.dt.year == holidays["year"]
    ).all()

    assert (
        end.dt.year == holidays["year"]
    ).all()

    assert (
        holidays["duration_days"]
        == (end - start).dt.days + 1
    ).all()

    assert (
        holidays["duration_days"] > 0
    ).all()

    assert set(
        holidays["source_id"]
    ).issubset(source_ids)

    assert not holidays["is_taxi_demand"].any()

    print("Holiday record validation: PASS")
    print("Holiday date validation: PASS")
    print("Holiday duration validation: PASS")

    # Working hours validation

    assert len(working_hours) == 4

    assert working_hours[
        "schedule_id"
    ].is_unique

    assert (
        working_hours.groupby("year")
        .size().to_dict()
        == {2025: 2, 2026: 2}
    )

    required_columns = [
        "schedule_id",
        "year",
        "sector",
        "daily_working_hours",
        "source_id",
        "timezone",
        "data_type"
    ]

    assert not working_hours[
        required_columns
    ].isna().any().any()

    public = working_hours[
        working_hours["sector"] == "Public Sector"
    ]

    private = working_hours[
        working_hours["sector"]
        == "Labour Law Covered Workers"
    ]

    assert len(public) == 2
    assert len(private) == 2

    assert (
        public["daily_working_hours"] == 5
    ).all()

    assert (
        private["daily_working_hours"] == 6
    ).all()

    assert (
        private["weekly_max_hours"] == 36
    ).all()

    public_start = pd.to_datetime(
        public["start_time"],
        format="%H:%M"
    )

    public_end = pd.to_datetime(
        public["end_time"],
        format="%H:%M"
    )

    actual_hours = (
        public_end - public_start
    ).dt.total_seconds() / 3600

    assert (
        actual_hours
        == public["daily_working_hours"]
    ).all()

    assert private["start_time"].isna().all()
    assert private["end_time"].isna().all()

    assert set(
        working_hours["source_id"]
    ).issubset(source_ids)

    assert not working_hours[
        "is_taxi_demand"
    ].any()

    print("Working hours validation: PASS")
    print("Legal working limits validation: PASS")
    print("Source ID validation: PASS")
    print("Structural validation: PASS")


# ==================================================
# SOURCE REGISTRY
# ==================================================

def save_source_registry():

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
        source["source_id"]: source
        for source in registry["sources"]
    }

    for source in SOURCES:

        existing_sources[
            source["source_id"]
        ] = source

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
    holidays,
    working_hours,
    source_count
):

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "validation_status": "PASS",

        "source_verification_status": (
            "Pending exact announcement URL review"
        ),

        "public_holiday_records": len(holidays),

        "ramadan_working_hours_records": len(
            working_hours
        ),

        "holiday_days_by_year": {
            str(year): int(days)
            for year, days in holidays.groupby(
                "year"
            )["duration_days"].sum().items()
        },

        "registered_sources": source_count,

        "years": [2025, 2026],

        "timezone": TIMEZONE,

        "actual_taxi_demand": False,

        "limitations": [
            "Public sector holidays are not universal",
            "National Day uses fixed annual dates",
            "Additional holidays are not included",
            "Private sector start and end times vary",
            "Exact government source URLs require review",
            "Structural validation does not verify source facts",
            "No observed taxi demand"
        ]
    }

    with open(
        METADATA_DIR /
        "cultural_schedules_validation_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==================================================
# MAIN
# ==================================================

def main():

    ensure_directories()

    print("=" * 60)
    print("QATAR CULTURAL SCHEDULES BUILDER")
    print("=" * 60)

    holidays = build_public_holidays()

    working_hours = build_ramadan_working_hours()

    validate_data(
        holidays,
        working_hours
    )

    holidays.to_csv(
        CULTURAL_DIR / "public_holidays.csv",
        index=False
    )

    working_hours.to_csv(
        CULTURAL_DIR / "ramadan_working_hours.csv",
        index=False
    )

    source_count = save_source_registry()

    save_validation_report(
        holidays,
        working_hours,
        source_count
    )

    print("\nPUBLIC HOLIDAYS")
    print(holidays.to_string(index=False))

    print("\nRAMADAN WORKING HOURS")
    print(working_hours.to_string(index=False))

    print("\n" + "=" * 60)
    print("CULTURAL SCHEDULES SUMMARY")
    print("=" * 60)

    print(
        f"Public holiday records: {len(holidays)}"
    )

    print(
        f"Ramadan working hours records: "
        f"{len(working_hours)}"
    )

    print(
        f"Registered sources: {source_count}"
    )

    print("Actual taxi demand data: No")
    print("Source review: PENDING")
    print("Dataset generation: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()