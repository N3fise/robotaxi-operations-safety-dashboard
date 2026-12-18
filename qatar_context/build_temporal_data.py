
import json
from pathlib import Path

import pandas as pd


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QATAR_DATA_DIR = PROJECT_ROOT / "data" / "qatar"
TEMPORAL_DIR = QATAR_DATA_DIR / "raw" / "temporal"
METADATA_DIR = QATAR_DATA_DIR / "metadata"

TIMEZONE = "Asia/Qatar"

TEMPORAL_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# SOURCE REGISTRY
# ==================================================

SOURCES = [
    {
        "source_id": "QAT-T001",
        "title": (
            "Area-Specific Traffic Peak Hour Timing "
            "Using Traffic Signal Detectors: "
            "A Case Study of Qatar"
        ),
        "authors": [
            "Almodather Mohammed",
            "Ali Al-Saudi",
            "Mohammed Al-Marri"
        ],
        "publication_year": 2023,
        "observation_year": 2022,
        "url": (
            "https://journals.qu.edu.qa/"
            "index.php/CIC/article/view/3670"
        ),
        "doi": "10.29117/cic.2023.0129",
        "source_type": "Academic Research",
        "geographic_scope": "Qatar, mainly Doha",
        "sample_intersections": 318,
        "data_type": "Published Empirical Summary",
        "license": "CC BY-NC 4.0",
        "verification_status": "Verified",
        "limitations": [
            "Historical traffic observations",
            "Raw detector records not available",
            "Traffic flow is not taxi demand",
            "Not a zone-level hourly demand dataset"
        ]
    },
    {
        "source_id": "QAT-T002",
        "title": "2023 Qatar Traffic Report",
        "publisher": "QMIC",
        "publication_year": 2024,
        "observation_year": 2023,
        "url": (
            "https://qmic.com/2024/02/11/"
            "qmic-announces-key-findings-of-its-"
            "2023-qatar-traffic-report/"
        ),
        "source_type": "Institutional Report",
        "geographic_scope": "Qatar",
        "data_type": "Published Empirical Summary",
        "license": "Not confirmed",
        "verification_status": "Verified",
        "limitations": [
            "Historical congestion statistics",
            "Raw traffic records not available",
            "Congestion is not taxi demand",
            "Not a complete hourly time series"
        ]
    }
]


# ==================================================
# TRAFFIC PEAK HOURS
# ==================================================

def build_traffic_peak_hours():

    records = [
        {
            "period_id": "TP001",
            "period": "Morning",
            "start_time": "06:30",
            "end_time": "08:30",
            "observation_year": 2022,
            "source_id": "QAT-T001"
        },
        {
            "period_id": "TP002",
            "period": "Midday",
            "start_time": "12:30",
            "end_time": "14:30",
            "observation_year": 2022,
            "source_id": "QAT-T001"
        },
        {
            "period_id": "TP003",
            "period": "Evening",
            "start_time": "17:15",
            "end_time": "19:15",
            "observation_year": 2022,
            "source_id": "QAT-T001"
        },
        {
            "period_id": "TP004",
            "period": "Workday Evening Congestion",
            "start_time": "18:00",
            "end_time": "19:00",
            "observation_year": 2023,
            "source_id": "QAT-T002"
        }
    ]

    df = pd.DataFrame(records)

    df["timezone"] = TIMEZONE
    df["data_type"] = "Published Empirical Summary"
    df["is_taxi_demand"] = False

    df.to_csv(
        TEMPORAL_DIR / "traffic_peak_hours.csv",
        index=False
    )

    return df


# ==================================================
# TRAFFIC STATISTICS
# ==================================================

def build_traffic_statistics():

    records = [
        ("TS001", "Annual congestion delay",
         "Annual", 37.0, "hours"),

        ("TS002", "Congestion index",
         "November", 14.4, "percent"),

        ("TS003", "Congestion index",
         "April", 9.4, "percent"),

        ("TS004", "Congestion index",
         "July", 9.4, "percent"),

        ("TS005", "Congestion index",
         "Workday 18:00-19:00", 12.2, "percent"),

        ("TS006", "Weekday congestion change vs 2022",
         "Annual", 23.0, "percent"),

        ("TS007", "Estimated congestion cost",
         "Annual", 0.47, "percent_of_gdp")
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "statistic_id",
            "metric",
            "period",
            "value",
            "unit"
        ]
    )

    df["observation_year"] = 2023
    df["source_id"] = "QAT-T002"
    df["data_type"] = "Published Empirical Summary"
    df["is_taxi_demand"] = False

    df.to_csv(
        TEMPORAL_DIR / "traffic_statistics.csv",
        index=False
    )

    return df


# ==================================================
# SOURCE REGISTRY EXPORT
# ==================================================

# ==================================================
# SCHOOL HOURS
# ==================================================

def build_school_hours():

    records = [
        ("SH001", "Primary", "Gates Open",
         "07:00", "07:00", "Point"),

        ("SH002", "Primary", "Soft Start",
         "07:15", "07:30", "Interval"),

        ("SH003", "Primary", "First Lesson Start",
         "07:30", "07:30", "Point"),

        ("SH004", "Primary", "Last Lesson End",
         "13:55", "13:55", "Point"),

        ("SH005", "Primary", "CCA Start",
         "14:05", "14:05", "Point"),

        ("SH006", "Primary", "CCA End",
         "15:05", "15:05", "Point"),

        ("SH007", "Secondary", "Gates Open",
         "07:00", "07:00", "Point"),

        ("SH008", "Secondary", "Registration",
         "07:20", "07:30", "Interval"),

        ("SH009", "Secondary", "First Lesson Start",
         "07:35", "07:35", "Point"),

        ("SH010", "Secondary", "Last Lesson End",
         "13:55", "13:55", "Point"),

        ("SH011", "Secondary", "CCA Start",
         "14:05", "14:05", "Point"),

        ("SH012", "Secondary", "CCA End",
         "15:05", "15:05", "Point")
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "schedule_id",
            "school_level",
            "activity",
            "start_time",
            "end_time",
            "event_type"
        ]
    )

    df["school_name"] = "Doha College"
    df["campus"] = "Al Wajba"
    df["applicable_days"] = "Sun,Mon,Tue,Wed,Thu"
    df["source_id"] = "QAT-T003"
    df["timezone"] = TIMEZONE
    df["data_type"] = "Published Institutional Schedule"
    df["is_taxi_demand"] = False

    df.to_csv(
        TEMPORAL_DIR / "school_hours.csv",
        index=False
    )

    return df

def save_source_registry():

    output_file = METADATA_DIR / "source_registry.json"

    if output_file.exists():
        with open(output_file, "r", encoding="utf-8") as file:
            existing = json.load(file)

        registry = {
            source["source_id"]: source
            for source in existing["sources"]
        }
    else:
        registry = {}

    for source in SOURCES:
        registry[source["source_id"]] = source

    output = {
        "project": "Qatar Mobility Intelligence",
        "timezone": TIMEZONE,
        "sources": list(registry.values())
    }

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

SOURCES.extend([
    {
        "source_id": "QAT-T003",
        "title": "School Timings and Schedules",
        "publisher": "Doha College",
        "publication_year": None,
        "access_date": "2026-12-14",
        "url": "https://www.dohacollege.com/School-timings",
        "source_type": "Official School Website",
        "geographic_scope": "Al Wajba Campus, Doha",
        "data_type": "Published Institutional Schedule",
        "license": "Not confirmed",
        "verification_status": "Verified",
        "limitations": [
            "Single international school",
            "Not representative of all Qatar schools",
            "Academic year not explicitly stated",
            "School holidays not included",
            "No observed passenger demand"
        ]
    },
    {
        "source_id": "QAT-T004",
        "title": "Discovering Qatar Spring/Summer 2026",
        "publisher": "Marhaba Qatar",
        "publication_year": 2026,
        "access_date": "2026-12-14",
        "url": (
            "https://embed-rech-01.dialog.cm/"
            "marhabaqatar/docs/"
            "discovering_qatar_spring_summer_2026"
        ),
        "source_type": "Local Information Guide",
        "geographic_scope": "Qatar",
        "data_type": "Published Typical Schedule",
        "license": "Not confirmed",
        "verification_status": "Verified",
        "limitations": [
            "Typical rather than mandatory working hours",
            "Private sector schedules vary by employer",
            "Not specific to Mowasalat",
            "No observed passenger demand"
        ]
    },
    {
        "source_id": "QAT-T005",
        "title": "Day-to-Day Qatar",
        "publisher": "Marhaba Qatar",
        "access_date": "2026-12-14",
        "url": "https://marhaba.qa/day-to-day-qatar/",
        "source_type": "Local Information Guide",
        "geographic_scope": "Qatar",
        "data_type": "Published Typical Schedule",
        "license": "Not confirmed",
        "verification_status": "Verified",
        "limitations": [
            "Private sector weekend arrangements vary",
            "Shift workers may follow different schedules",
            "Not a statutory calendar"
        ]
    }
])
        


# ==================================================
# VALIDATION
# ==================================================

def validate_data(peaks, statistics):

    source_ids = {
        source["source_id"] for source in SOURCES
    }

    assert len(peaks) == 4
    assert len(statistics) == 7

    assert peaks["period_id"].is_unique
    assert statistics["statistic_id"].is_unique

    assert not peaks.isna().any().any()
    assert not statistics.isna().any().any()

    assert set(peaks["source_id"]).issubset(source_ids)
    assert set(statistics["source_id"]).issubset(source_ids)

    assert not peaks["is_taxi_demand"].any()
    assert not statistics["is_taxi_demand"].any()

    assert (statistics["value"] >= 0).all()

    start = pd.to_datetime(
        peaks["start_time"], format="%H:%M"
    )

    end = pd.to_datetime(
        peaks["end_time"], format="%H:%M"
    )

    assert (end > start).all()

    print("Data validation: PASS")

# ==================================================
# EXTENDED TEMPORAL VALIDATION
# ==================================================

def validate_extended_data(school, working, calendar):

    source_ids = {
        source["source_id"] for source in SOURCES
    }

    datasets = {
        "School Hours": school,
        "Working Hours": working,
        "Weekly Calendar": calendar
    }

    expected_counts = {
        "School Hours": 12,
        "Working Hours": 4,
        "Weekly Calendar": 7
    }

    for name, df in datasets.items():

        assert len(df) == expected_counts[name]
        assert not df.isna().any().any()
        assert not df.duplicated().any()

        assert set(df["source_id"]).issubset(
            source_ids
        )

        assert not df["is_taxi_demand"].any()
        assert (df["timezone"] == TIMEZONE).all()

        print(f"{name}: Basic validation PASS")

    # School schedule validation

    assert school["schedule_id"].is_unique

    assert set(school["school_level"]) == {
        "Primary", "Secondary"
    }

    start = pd.to_datetime(
        school["start_time"], format="%H:%M"
    )

    end = pd.to_datetime(
        school["end_time"], format="%H:%M"
    )

    points = school["event_type"] == "Point"
    intervals = school["event_type"] == "Interval"

    assert (points | intervals).all()
    assert (end[points] == start[points]).all()
    assert (end[intervals] > start[intervals]).all()

    print("School schedule validation: PASS")

    # Working hours validation

    assert working["schedule_id"].is_unique

    start = pd.to_datetime(
        working["start_time"], format="%H:%M"
    )

    end = pd.to_datetime(
        working["end_time"], format="%H:%M"
    )

    assert (end > start).all()

    print("Working hours validation: PASS")

    # Weekly calendar validation

    assert calendar["day_of_week"].is_unique
    assert set(calendar["day_of_week"]) == set(range(7))

    assert calendar["is_standard_workday"].sum() == 5
    assert calendar["is_standard_weekend"].sum() == 2

    weekend_days = set(
        calendar.loc[
            calendar["is_standard_weekend"],
            "day_name"
        ]
    )

    assert weekend_days == {"Friday", "Saturday"}

    assert (
        calendar["is_standard_workday"]
        == ~calendar["is_standard_weekend"]
    ).all()

    assert set(
        calendar["exception_source_id"]
    ).issubset(source_ids)

    assert set(
        calendar["school_source_id"]
    ).issubset(source_ids)

    print("Weekly calendar validation: PASS")
    print("Extended temporal validation: PASS")


# ==================================================
# WORKING HOURS
# ==================================================

def build_working_hours():

    records = [
        ("WH001", "Public", "Single Shift",
         "07:00", "14:00"),

        ("WH002", "Private", "Single Shift",
         "08:00", "17:00"),

        ("WH003", "Private", "Split Shift Morning",
         "08:00", "13:00"),

        ("WH004", "Private", "Split Shift Evening",
         "16:00", "20:00")
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "schedule_id",
            "sector",
            "shift_type",
            "start_time",
            "end_time"
        ]
    )

    df["period"] = "Normal"
    df["schedule_year"] = 2026
    df["schedule_status"] = "Typical"
    df["source_id"] = "QAT-T004"
    df["timezone"] = TIMEZONE
    df["data_type"] = "Published Typical Schedule"
    df["is_taxi_demand"] = False

    df.to_csv(
        TEMPORAL_DIR / "working_hours.csv",
        index=False
    )

    return df

# ==================================================
# WEEKLY CALENDAR
# ==================================================

def build_weekly_calendar():

    records = [
        (0, "Monday", True, True, False, False),
        (1, "Tuesday", True, True, False, False),
        (2, "Wednesday", True, True, False, False),
        (3, "Thursday", True, True, False, False),
        (4, "Friday", False, False, True, False),
        (5, "Saturday", False, False, True, True),
        (6, "Sunday", True, True, False, False)
    ]

    df = pd.DataFrame(
        records,
        columns=[
            "day_of_week",
            "day_name",
            "is_standard_workday",
            "is_scheduled_school_weekday",
            "is_standard_weekend",
            "private_workday_possible"
        ]
    )

    df["source_id"] = "QAT-T004"
    df["exception_source_id"] = "QAT-T005"
    df["school_source_id"] = "QAT-T003"
    df["timezone"] = TIMEZONE
    df["data_type"] = "Published Typical Schedule"
    df["is_taxi_demand"] = False

    df.to_csv(
        TEMPORAL_DIR / "weekly_calendar.csv",
        index=False
    )

    return df


# ==================================================
# MAIN
# ==================================================


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 60)
    print("QATAR TEMPORAL DATA BUILDER")
    print("=" * 60)

    peaks = build_traffic_peak_hours()
    statistics = build_traffic_statistics()

    school = build_school_hours()
    working = build_working_hours()
    calendar = build_weekly_calendar()

    validate_data(peaks, statistics)

    validate_extended_data(
        school,
        working,
        calendar
    )

    save_source_registry()

    datasets = {
        "TRAFFIC PEAK HOURS": peaks,
        "TRAFFIC STATISTICS": statistics,
        "SCHOOL HOURS": school,
        "WORKING HOURS": working,
        "WEEKLY CALENDAR": calendar
    }

    for name, df in datasets.items():
        print(f"\n{name}")
        print(df.to_string(index=False))

    total_records = sum(
        len(df) for df in datasets.values()
    )

    print("\n" + "=" * 60)
    print("TEMPORAL DATA SUMMARY")
    print("=" * 60)

    for name, df in datasets.items():
        print(f"{name}: {len(df)} records")

    print(f"\nTotal datasets: {len(datasets)}")
    print(f"Total records: {total_records}")
    print(f"Registered temporal sources: {len(SOURCES)}")
    print("Actual taxi demand data: No")
    print("Dataset generation: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
