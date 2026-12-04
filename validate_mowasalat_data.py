
import pandas as pd
import json
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = Path(__file__).parent / "data" / "mowasalat"

errors = []
passed = 0


def check(condition, message):
    global passed

    if condition:
        print(f"[PASS] {message}")
        passed += 1
    else:
        print(f"[FAIL] {message}")
        errors.append(message)


# ==========================================
# 1. FILE EXISTENCE
# ==========================================

print("\n===== 1. FILE EXISTENCE =====")

required_files = [
    "pilot_metrics.csv",
    "deployment_timeline.csv",
    "operating_conditions.csv",
    "test_routes.json",
    "sources.json"
]

for filename in required_files:
    check(
        (DATA_DIR / filename).is_file(),
        f"{filename} exists"
    )

if errors:
    raise SystemExit("\nMissing files. Validation stopped.")


# ==========================================
# 2. DATA LOADING
# ==========================================

print("\n===== 2. DATA LOADING =====")

try:
    metrics = pd.read_csv(DATA_DIR / "pilot_metrics.csv")

    timeline = pd.read_csv(
        DATA_DIR / "deployment_timeline.csv"
    )

    conditions = pd.read_csv(
        DATA_DIR / "operating_conditions.csv",
        dtype={"value": str}
    )

    with open(
        DATA_DIR / "test_routes.json",
        encoding="utf-8"
    ) as f:
        routes_data = json.load(f)

    with open(
        DATA_DIR / "sources.json",
        encoding="utf-8"
    ) as f:
        sources_data = json.load(f)

    routes = pd.DataFrame(routes_data["routes"])
    sources = pd.DataFrame(sources_data["sources"])

    check(True, "All CSV and JSON files loaded successfully")

except Exception as e:
    raise SystemExit(f"\nData loading error: {e}")


# ==========================================
# 3. SCHEMA VALIDATION
# ==========================================

print("\n===== 3. SCHEMA VALIDATION =====")

datasets = [
    (
        "Pilot metrics",
        metrics,
        [
            "metric_id", "metric_name", "value",
            "unit", "phase", "qualifier",
            "publication_date", "source_id", "data_type"
        ]
    ),
    (
        "Deployment timeline",
        timeline,
        [
            "event_id", "event_date", "date_precision",
            "event_title", "description", "phase",
            "source_id", "data_type"
        ]
    ),
    (
        "Operating conditions",
        conditions,
        [
            "condition_id", "category", "parameter",
            "value", "unit", "phase", "data_type",
            "verification_status", "source_id"
        ]
    ),
    (
        "Test routes",
        routes,
        [
            "route_id", "route_name", "origin",
            "destination", "approval_status",
            "deployment_status", "phase",
            "geometry", "distance_km", "source_id"
        ]
    ),
    (
        "Sources",
        sources,
        [
            "source_id", "organization", "title",
            "url", "publication_date", "access_date",
            "source_type", "data_type", "limitations"
        ]
    )
]

for name, df, columns in datasets:
    missing = set(columns) - set(df.columns)

    check(
        not missing,
        f"{name}: required columns "
        f"{'valid' if not missing else missing}"
    )

if errors:
    raise SystemExit("\nSchema errors. Validation stopped.")


# ==========================================
# 4. UNIQUE IDENTIFIERS
# ==========================================

print("\n===== 4. UNIQUE IDENTIFIERS =====")

id_checks = [
    (metrics, "metric_id"),
    (timeline, "event_id"),
    (conditions, "condition_id"),
    (routes, "route_id"),
    (sources, "source_id")
]

for df, column in id_checks:
    check(
        df[column].notna().all()
        and df[column].astype(str).str.strip().ne("").all()
        and df[column].is_unique,
        f"{column}: unique and non-empty"
    )


# ==========================================
# 5. MISSING VALUES
# ==========================================

print("\n===== 5. MISSING VALUES =====")

for name, df in [
    ("Pilot metrics", metrics),
    ("Deployment timeline", timeline),
    ("Operating conditions", conditions)
]:
    check(
        not df.isna().any().any(),
        f"{name}: no missing values"
    )

route_required = [
    "route_id", "route_name", "origin",
    "destination", "approval_status",
    "deployment_status", "phase", "source_id"
]

check(
    not routes[route_required].isna().any().any(),
    "Test routes: required fields are complete"
)

source_required = [
    "source_id", "organization", "title",
    "source_type", "data_type", "limitations"
]

check(
    not sources[source_required].isna().any().any(),
    "Sources: required fields are complete"
)

print("[INFO] Null route geometry and distance are allowed.")
print("[INFO] Synthetic sources may have null URLs and dates.")


# ==========================================
# 6. SOURCE INTEGRITY
# ==========================================

print("\n===== 6. SOURCE INTEGRITY =====")

valid_sources = set(sources["source_id"])

for name, df in [
    ("Pilot metrics", metrics),
    ("Deployment timeline", timeline),
    ("Operating conditions", conditions),
    ("Test routes", routes)
]:
    unknown_sources = set(df["source_id"]) - valid_sources

    check(
        not unknown_sources,
        f"{name}: valid source references"
    )

check(
    routes_data.get("source_id") in valid_sources,
    "Route dataset: valid source reference"
)

real_sources = sources[
    sources["data_type"] == "Real Public"
]

check(
    real_sources["url"].fillna("").str.startswith(
        ("https://", "http://")
    ).all(),
    "Real public sources have URLs"
)

check(
    real_sources["publication_date"].notna().all()
    and real_sources["access_date"].notna().all(),
    "Real public sources have publication and access dates"
)


# ==========================================
# 7. DATA TYPE SEPARATION
# ==========================================

print("\n===== 7. DATA TYPE SEPARATION =====")

allowed_types = {"Real Public", "Synthetic"}

source_types = sources.set_index(
    "source_id"
)["data_type"].to_dict()

for name, df in [
    ("Pilot metrics", metrics),
    ("Deployment timeline", timeline),
    ("Operating conditions", conditions),
    ("Sources", sources)
]:
    check(
        df["data_type"].isin(allowed_types).all(),
        f"{name}: valid data type labels"
    )

for name, df in [
    ("Pilot metrics", metrics),
    ("Deployment timeline", timeline),
    ("Operating conditions", conditions)
]:
    expected_types = df["source_id"].map(source_types)

    check(
        df["data_type"].eq(expected_types).all(),
        f"{name}: data type matches source"
    )

check(
    metrics["data_type"].eq("Real Public").all(),
    "Pilot metrics contain only real public data"
)

check(
    timeline["data_type"].eq("Real Public").all(),
    "Deployment timeline contains only real public data"
)

check(
    routes_data.get("data_type") == "Real Public"
    and routes["source_id"].map(source_types)
    .eq("Real Public").all(),
    "Test routes use real public sources"
)

synthetic_conditions = conditions[
    conditions["data_type"] == "Synthetic"
]

check(
    synthetic_conditions["verification_status"]
    .isin(["Assumption", "Unverified"]).all(),
    "Synthetic conditions are not labeled as verified"
)


# ==========================================
# 8. KPI VALIDATION
# ==========================================

print("\n===== 8. KPI VALIDATION =====")

numeric_values = pd.to_numeric(
    metrics["value"],
    errors="coerce"
)

check(
    numeric_values.notna().all()
    and numeric_values.abs().ne(float("inf")).all(),
    "All KPI values are finite numeric values"
)

check(
    numeric_values.ge(0).all(),
    "All KPI values are non-negative"
)

percentage_mask = metrics["unit"].eq("percent")

check(
    percentage_mask.any()
    and numeric_values[percentage_mask]
    .between(0, 100).all(),
    "Percentage KPIs are between 0 and 100"
)

integer_mask = metrics["unit"].isin(
    ["trips", "vehicles", "months", "SAE level"]
)

check(
    numeric_values[integer_mask].mod(1).eq(0).all(),
    "Count-based KPIs contain integer values"
)

level_mask = metrics["unit"].eq("SAE level")

check(
    level_mask.any()
    and numeric_values[level_mask].between(0, 5).all(),
    "SAE automation level is between 0 and 5"
)


# ==========================================
# 9. DATE VALIDATION
# ==========================================

print("\n===== 9. DATE VALIDATION =====")

check(
    pd.to_datetime(
        metrics["publication_date"],
        format="%Y-%m-%d",
        errors="coerce"
    ).notna().all(),
    "KPI publication dates are valid"
)

valid_timeline_dates = True

for _, row in timeline.iterrows():

    precision = row["date_precision"]
    date = str(row["event_date"])

    if precision == "Month":
        date_format = "%Y-%m"
        expected_length = 7
    elif precision == "Day":
        date_format = "%Y-%m-%d"
        expected_length = 10
    else:
        valid_timeline_dates = False
        continue

    parsed = pd.to_datetime(
        date,
        format=date_format,
        errors="coerce"
    )

    if pd.isna(parsed) or len(date) != expected_length:
        valid_timeline_dates = False

check(
    valid_timeline_dates,
    "Timeline dates match their declared precision"
)

publication_dates = pd.to_datetime(
    real_sources["publication_date"],
    format="%Y-%m-%d",
    errors="coerce"
)

access_dates = pd.to_datetime(
    real_sources["access_date"],
    format="%Y-%m-%d",
    errors="coerce"
)

check(
    publication_dates.notna().all()
    and access_dates.notna().all()
    and access_dates.ge(publication_dates).all(),
    "Source access dates are valid and not before publication"
)


# ==========================================
# 10. DATASET SUMMARY
# ==========================================

print("\n===== 10. DATASET SUMMARY =====")

print(f"Pilot metrics          : {len(metrics)}")
print(f"Deployment events      : {len(timeline)}")
print(f"Operating conditions   : {len(conditions)}")
print(f"Test routes            : {len(routes)}")
print(f"Registered sources     : {len(sources)}")

print("\nOperating condition data types:")
print(conditions["data_type"].value_counts())

print("\n===== FINAL VALIDATION RESULT =====")

print(f"Passed checks : {passed}")
print(f"Failed checks : {len(errors)}")

if errors:
    print("\nValidation failed.")

    for error in errors:
        print(f" - {error}")

    raise SystemExit(1)

else:
    print("\nALL VALIDATION CHECKS PASSED")
    print("Mowasalat data is ready for structural integration.")
