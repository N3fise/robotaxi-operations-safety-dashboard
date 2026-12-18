
import calendar
import json
import math
import re
import time

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QATAR_DATA_DIR = PROJECT_ROOT / "data" / "qatar"

CULTURAL_DIR = QATAR_DATA_DIR / "raw" / "cultural"
API_RAW_DIR = CULTURAL_DIR / "api_responses"
METADATA_DIR = QATAR_DATA_DIR / "metadata"

SOURCE_REGISTRY = METADATA_DIR / "source_registry.json"

YEARS = (2025, 2026)

LATITUDE = 25.2854473
LONGITUDE = 51.5310398

TIMEZONE = "Asia/Qatar"
METHOD = 10

API_BASE = "https://api.aladhan.com/v1/calendar"

PRAYERS = (
    "Fajr",
    "Sunrise",
    "Dhuhr",
    "Asr",
    "Sunset",
    "Maghrib",
    "Isha",
    "Imsak"
)

RAMADAN_PERIODS = {
    2025: {
        "hijri_year": 1446,
        "start": date(2025, 3, 1),
        "end": date(2025, 3, 29)
    },
    2026: {
        "hijri_year": 1447,
        "start": date(2026, 2, 18),
        "end": date(2026, 3, 19)
    }
}


# ==================================================
# DIRECTORY SETUP
# ==================================================

def ensure_directories():

    for directory in (
        CULTURAL_DIR,
        API_RAW_DIR,
        METADATA_DIR
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ==================================================
# API DOWNLOAD
# ==================================================

def download_month(year, month):

    url = (
        f"{API_BASE}/{year}/{month}"
        f"?latitude={LATITUDE}"
        f"&longitude={LONGITUDE}"
        f"&method={METHOD}"
    )

    file_path = (
        API_RAW_DIR /
        f"prayer_times_{year}_{month:02d}.json"
    )

    if file_path.exists():

        with open(file_path, encoding="utf-8") as file:
            payload = json.load(file)

        validate_month(payload, year, month)

        print(f"{year}-{month:02d}: Cached")

        return payload

    for attempt in range(3):

        try:

            with urlopen(url, timeout=60) as response:
                payload = json.loads(
                    response.read().decode("utf-8")
                )

            validate_month(payload, year, month)

            with open(
                file_path, "w", encoding="utf-8"
            ) as file:
                json.dump(
                    payload,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

            print(f"{year}-{month:02d}: Downloaded")

            time.sleep(0.5)

            return payload

        except Exception as error:

            print(
                f"Attempt {attempt + 1}/3 failed: "
                f"{error}"
            )

            if attempt == 2:
                raise

            time.sleep(2 ** attempt)


# ==================================================
# TIME CLEANING
# ==================================================

def clean_time(value):

    match = re.fullmatch(
        r"([0-2]\d:[0-5]\d)(?:\s+\(\+03\))?",
        value.strip()
    )

    if not match:
        raise ValueError(
            f"Invalid prayer time: {value}"
        )

    result = match.group(1)

    datetime.strptime(result, "%H:%M")

    return result


# ==================================================
# MONTH VALIDATION
# ==================================================

def validate_month(payload, year, month):

    assert payload["code"] == 200

    records = payload["data"]

    expected_days = calendar.monthrange(
        year, month
    )[1]

    assert len(records) == expected_days

    actual_dates = []

    for record in records:

        meta = record["meta"]

        assert math.isclose(
            float(meta["latitude"]),
            LATITUDE,
            abs_tol=0.001
        )

        assert math.isclose(
            float(meta["longitude"]),
            LONGITUDE,
            abs_tol=0.001
        )

        assert meta["timezone"] == TIMEZONE
        assert meta["method"]["id"] == METHOD
        assert meta["method"]["name"] == "Qatar"

        record_date = datetime.strptime(
            record["date"]["gregorian"]["date"],
            "%d-%m-%Y"
        ).date()

        actual_dates.append(record_date)

        for prayer in PRAYERS:
            clean_time(record["timings"][prayer])

    expected_dates = [
        date(year, month, day)
        for day in range(1, expected_days + 1)
    ]

    assert sorted(actual_dates) == expected_dates


# ==================================================
# RAMADAN FEATURES
# ==================================================

def get_ramadan_features(current_date):

    period = RAMADAN_PERIODS[current_date.year]

    is_ramadan = (
        period["start"]
        <= current_date
        <= period["end"]
    )

    ramadan_day = (
        (current_date - period["start"]).days + 1
        if is_ramadan else 0
    )

    return is_ramadan, ramadan_day


# ==================================================
# BUILD PRAYER TIMES
# ==================================================

def build_prayer_times():

    rows = []

    for year in YEARS:

        for month in range(1, 13):

            payload = download_month(year, month)

            for record in payload["data"]:

                current_date = datetime.strptime(
                    record["date"]["gregorian"]["date"],
                    "%d-%m-%Y"
                ).date()

                is_ramadan, ramadan_day = (
                    get_ramadan_features(current_date)
                )

                row = {
                    "date": current_date.isoformat(),
                    "year": current_date.year,
                    "month": current_date.month,
                    "day_of_week": current_date.weekday(),
                    "day_name": current_date.strftime("%A")
                }

                for prayer in PRAYERS:

                    row[prayer.lower()] = clean_time(
                        record["timings"][prayer]
                    )

                row.update({
                    "is_ramadan": is_ramadan,
                    "ramadan_day": ramadan_day,
                    "is_friday": current_date.weekday() == 4,
                    "latitude": LATITUDE,
                    "longitude": LONGITUDE,
                    "timezone": TIMEZONE,
                    "calculation_method": METHOD,
                    "source_id": "QAT-C001",
                    "calendar_source_id": (
                        "QAT-C002"
                        if year == 2025
                        else "QAT-C003"
                    ),
                    "data_type": "Calculated Prayer Times",
                    "is_taxi_demand": False
                })

                rows.append(row)

    df = pd.DataFrame(rows)

    return df.sort_values("date").reset_index(drop=True)


# ==================================================
# BUILD RAMADAN CALENDAR
# ==================================================

def build_ramadan_calendar():

    rows = []

    for year, period in RAMADAN_PERIODS.items():

        duration = (
            period["end"] - period["start"]
        ).days + 1

        rows.append({
            "year": year,
            "hijri_year": period["hijri_year"],
            "start_date": period["start"].isoformat(),
            "end_date": period["end"].isoformat(),
            "duration_days": duration,
            "eid_al_fitr_date": (
                period["end"] + timedelta(days=1)
            ).isoformat(),
            "source_id": (
                "QAT-C002"
                if year == 2025
                else "QAT-C003"
            ),
            "data_type": "Official Announced Calendar",
            "is_taxi_demand": False
        })

    return pd.DataFrame(rows)


# ==================================================
# FINAL DATA VALIDATION
# ==================================================

def validate_data(prayer_times, ramadan_calendar):

    assert len(prayer_times) == 730

    assert prayer_times["date"].is_unique
    assert not prayer_times.isna().any().any()

    expected_dates = pd.date_range(
        "2025-01-01",
        "2026-12-31",
        freq="D"
    ).strftime("%Y-%m-%d").tolist()

    assert prayer_times["date"].tolist() == expected_dates

    assert (
        prayer_times.groupby("year").size().to_dict()
        == {2025: 365, 2026: 365}
    )

    assert (
        prayer_times.groupby("year")["is_ramadan"]
        .sum().to_dict()
        == {2025: 29, 2026: 30}
    )

    assert prayer_times["is_ramadan"].sum() == 59

    assert (
        prayer_times.loc[
            ~prayer_times["is_ramadan"],
            "ramadan_day"
        ] == 0
    ).all()

    for year, duration in [(2025, 29), (2026, 30)]:

        days = prayer_times.loc[
            (prayer_times["year"] == year)
            & prayer_times["is_ramadan"],
            "ramadan_day"
        ].tolist()

        assert days == list(range(1, duration + 1))

    ordered_prayers = [
        "imsak", "fajr", "sunrise", "dhuhr",
        "asr", "maghrib", "isha"
    ]

    for first, second in zip(
        ordered_prayers, ordered_prayers[1:]
    ):
        assert (
            prayer_times[first] < prayer_times[second]
        ).all()

    assert len(ramadan_calendar) == 2
    assert ramadan_calendar["year"].is_unique
    assert not ramadan_calendar.isna().any().any()

    assert not prayer_times["is_taxi_demand"].any()
    assert not ramadan_calendar["is_taxi_demand"].any()

    print("Date coverage validation: PASS")
    print("Missing value validation: PASS")
    print("Duplicate date validation: PASS")
    print("Prayer time order validation: PASS")
    print("Ramadan calendar validation: PASS")
    print("Coordinate and method validation: PASS")


# ==================================================
# SOURCE REGISTRY
# ==================================================

def save_source_registry():

    sources = [
        {
            "source_id": "QAT-C001",
            "title": "AlAdhan Prayer Times API",
            "url": "https://aladhan.com/prayer-times-api",
            "api_endpoint": API_BASE,
            "source_type": "Calculation API",
            "geographic_scope": "Doha, Qatar",
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "timezone": TIMEZONE,
            "calculation_method": 10,
            "method_name": "Qatar",
            "data_type": "Calculated Prayer Times",
            "license": "Not confirmed",
            "limitations": [
                "Calculated rather than observed data",
                "Not independently checked against official prayer timetable",
                "Single reference location for Doha",
                "Not actual taxi demand"
            ]
        },
        {
            "source_id": "QAT-C002",
            "title": "Official Ramadan and Eid Dates 2025",
            "publisher": "Qatar News Agency",
            "urls": [
                "https://qna.org.qa/ar-QA/news/news-details?date=28%2F02%2F2025&id=لجنة-تحري-رؤية-الهلال-غدا-اول-ايام-شهر-رمضان-المبارك",
                "https://qna.org.qa/en/news/news-bulletins-details?date=29%2F03%2F2025&id=0029-crescent-sighting-committee-announces-sunday-first-day-of-eid-al-fitr"
            ],
            "source_type": "Official Announcement",
            "data_type": "Official Announced Calendar",
            "year": 2025,
            "geographic_scope": "Qatar"
        },
        {
            "source_id": "QAT-C003",
            "title": "Official Ramadan and Eid Dates 2026",
            "publisher": "Qatar News Agency",
            "urls": [
                "https://qna.org.qa/en/news/news-details?date=17%2F02%2F2026&id=qatar-announces-start-of-ramadan-on-wednesday",
                "https://qna.org.qa/en/news/news-details?date=18%2F03%2F2026&id=crescent-moon-sighting-committee-eid-al-fitr-starts-on-friday"
            ],
            "source_type": "Official Announcement",
            "data_type": "Official Announced Calendar",
            "year": 2026,
            "geographic_scope": "Qatar"
        }
    ]

    if SOURCE_REGISTRY.exists():

        with open(
            SOURCE_REGISTRY, encoding="utf-8"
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

    for source in sources:
        existing_sources[source["source_id"]] = source

    registry["sources"] = list(
        existing_sources.values()
    )

    with open(
        SOURCE_REGISTRY, "w", encoding="utf-8"
    ) as file:
        json.dump(
            registry,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Registered sources: {len(existing_sources)}")


# ==================================================
# MAIN
# ==================================================

def main():

    ensure_directories()

    print("=" * 60)
    print("QATAR CULTURAL DATA BUILDER")
    print("=" * 60)

    prayer_times = build_prayer_times()
    ramadan_calendar = build_ramadan_calendar()

    validate_data(
        prayer_times,
        ramadan_calendar
    )

    prayer_times.to_csv(
        CULTURAL_DIR / "prayer_times.csv",
        index=False
    )

    ramadan_calendar.to_csv(
        CULTURAL_DIR / "ramadan_calendar.csv",
        index=False
    )

    save_source_registry()

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "validation_status": "PASS",
        "prayer_time_records": len(prayer_times),
        "ramadan_calendar_records": len(ramadan_calendar),
        "ramadan_days": int(
            prayer_times["is_ramadan"].sum()
        ),
        "years": list(YEARS),
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "calculation_method": METHOD,
        "actual_taxi_demand": False
    }

    with open(
        METADATA_DIR / "cultural_validation_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nRAMADAN CALENDAR")
    print(ramadan_calendar.to_string(index=False))

    print("\n" + "=" * 60)
    print("CULTURAL DATA SUMMARY")
    print("=" * 60)

    print(f"Prayer time records: {len(prayer_times)}")
    print(f"Ramadan calendar records: {len(ramadan_calendar)}")
    print(f"Ramadan days: {prayer_times['is_ramadan'].sum()}")
    print("Expected monthly JSON files: 24")
    print("Actual taxi demand data: No")
    print("Dataset generation: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()
