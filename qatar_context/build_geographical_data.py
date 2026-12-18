import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from pyproj import Geod
from shapely.geometry import shape, Point


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

QATAR_DIR = ROOT / "data" / "qatar"

GEO_DIR = QATAR_DIR / "raw" / "geographical"
API_DIR = GEO_DIR / "api_responses"
METADATA_DIR = QATAR_DIR / "metadata"

GEOFENCE_FILE = ROOT / "data" / "odd" / "geofences.geojson"

SOURCE_REGISTRY = METADATA_DIR / "source_registry.json"

API_URL = "https://overpass-api.de/api/interpreter"

SOURCE_ID = "QAT-G001"

TIMEZONE = "Asia/Qatar"

MAX_RETRIES = 3
REQUEST_TIMEOUT = 240
REQUEST_DELAY = 10

GEOD = Geod(ellps="WGS84")

EXPECTED_ZONES = {
    "Education City",
    "Lusail",
    "Msheireb",
    "The Pearl",
    "West Bay"
}

HEADERS = {
    "User-Agent": "QatarMobilityResearch/1.0",
    "Accept": "application/json"
}

CATEGORY_GROUPS = {
    "office": "Commercial",
    "commercial_building": "Commercial",
    "residential_building": "Residential",
    "apartment_building": "Residential",
    "restaurant": "Leisure",
    "cafe": "Leisure",
    "hotel": "Tourism",
    "school": "Education",
    "university": "Education",
    "shopping_mall": "Commercial",
    "retail_shop": "Commercial",
    "hospital": "Healthcare",
    "place_of_worship": "Cultural",
    "metro_station": "Transportation",
    "bus_stop": "Transportation",
    "tram_stop": "Transportation",
    "sports_centre": "Leisure",
    "tourist_attraction": "Tourism"
}

OSM_FILTERS = [
    '["office"]',
    '["building"="commercial"]',
    '["building"="residential"]',
    '["building"="apartments"]',
    '["amenity"="restaurant"]',
    '["amenity"="cafe"]',
    '["tourism"="hotel"]',
    '["amenity"="school"]',
    '["amenity"="university"]',
    '["shop"]',
    '["amenity"="hospital"]',
    '["amenity"="place_of_worship"]',
    '["railway"="station"]["station"="subway"]',
    '["highway"="bus_stop"]',
    '["railway"="tram_stop"]',
    '["leisure"="sports_centre"]',
    '["tourism"="attraction"]'
]


# ============================================================
# UTILITIES
# ============================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ensure_directories():

    for directory in [
        GEO_DIR,
        API_DIR,
        METADATA_DIR
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


def zone_slug(zone_name):

    return zone_name.lower().replace(" ", "_")


def save_json(data, path):

    temporary_path = path.with_suffix(
        path.suffix + ".part"
    )

    temporary_path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary_path.replace(path)


def save_csv(df, filename):

    path = GEO_DIR / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved: {filename}")


# ============================================================
# LOAD EXISTING GEOFENCES
# ============================================================

def load_zones():

    if not GEOFENCE_FILE.exists():
        raise FileNotFoundError(GEOFENCE_FILE)

    geojson = json.loads(
        GEOFENCE_FILE.read_text(
            encoding="utf-8-sig"
        )
    )

    assert geojson["type"] == "FeatureCollection"

    zones = []

    for feature in geojson["features"]:

        properties = feature["properties"]
        zone_name = properties["zone"]

        polygon = shape(feature["geometry"])

        assert polygon.geom_type == "Polygon"
        assert polygon.is_valid
        assert not polygon.is_empty

        assert properties["synthetic"] is True
        assert properties["official"] is False

        west, south, east, north = polygon.bounds

        area_m2, perimeter_m = (
            GEOD.geometry_area_perimeter(polygon)
        )

        area_km2 = abs(area_m2) / 1_000_000

        assert area_km2 > 0

        zones.append({
            "zone_id": zone_slug(zone_name),
            "zone_name": zone_name,
            "polygon": polygon,
            "south": south,
            "west": west,
            "north": north,
            "east": east,
            "area_km2": area_km2,
            "perimeter_km": perimeter_m / 1000,
            "center_latitude": polygon.centroid.y,
            "center_longitude": polygon.centroid.x,
            "buffer_m_approx": properties[
                "buffer_m_approx"
            ],
            "boundary_method": properties["method"]
        })

    assert len(zones) == 5

    assert {
        z["zone_name"] for z in zones
    } == EXPECTED_ZONES

    for i, zone_a in enumerate(zones):

        for zone_b in zones[i + 1:]:

            intersection = (
                zone_a["polygon"].intersection(
                    zone_b["polygon"]
                )
            )

            assert intersection.area == 0, (
                f"Overlapping zones: "
                f"{zone_a['zone_name']} and "
                f"{zone_b['zone_name']}"
            )

    save_json(
        geojson,
        GEO_DIR / "zone_boundaries.geojson"
    )

    print("Geofence validation: PASS")

    return zones


# ============================================================
# BUILD ZONE METADATA
# ============================================================

def build_zone_metadata(zones):

    records = []

    for zone in zones:

        records.append({
            "zone_id": zone["zone_id"],
            "zone_name": zone["zone_name"],
            "area_km2": round(zone["area_km2"], 6),
            "perimeter_km": round(
                zone["perimeter_km"], 6
            ),
            "center_latitude": zone["center_latitude"],
            "center_longitude": zone["center_longitude"],
            "south": zone["south"],
            "west": zone["west"],
            "north": zone["north"],
            "east": zone["east"],
            "buffer_m_approx": zone["buffer_m_approx"],
            "boundary_method": zone["boundary_method"],
            "synthetic_boundary": True,
            "official_boundary": False,
            "area_type": "Gross geofence area",
            "timezone": TIMEZONE,
            "data_type": "Synthetic Operational Boundary",
            "is_taxi_demand": False
        })

    return pd.DataFrame(records)


# ============================================================
# BUILD OVERPASS QUERY
# ============================================================

def build_query(zone):

    bbox = (
        f"{zone['south']},"
        f"{zone['west']},"
        f"{zone['north']},"
        f"{zone['east']}"
    )

    statements = [
        f"  nwr{osm_filter}({bbox});"
        for osm_filter in OSM_FILTERS
    ]

    query = (
        "[out:json][timeout:180];\n"
        "(\n"
        + "\n".join(statements)
        + "\n);\n"
        "out center;"
    )

    return query


# ============================================================
# VALIDATE API RESPONSE
# ============================================================

def validate_api_response(payload):

    assert isinstance(payload, dict)

    assert "elements" in payload
    assert isinstance(payload["elements"], list)

    assert "osm3s" in payload

    assert payload["osm3s"].get(
        "timestamp_osm_base"
    )

    assert not payload.get("remark"), (
        f"Overpass warning: {payload.get('remark')}"
    )

    for element in payload["elements"]:

        assert element["type"] in {
            "node", "way", "relation"
        }

        assert isinstance(element["id"], int)
        assert element["id"] > 0

    return True


# ============================================================
# DOWNLOAD ZONE DATA
# ============================================================

def download_zone(zone):

    zone_id = zone["zone_id"]
    zone_name = zone["zone_name"]

    cache_file = API_DIR / f"{zone_id}.json"

    query = build_query(zone)

    if cache_file.exists():

        try:

            cached = json.loads(
                cache_file.read_text(
                    encoding="utf-8"
                )
            )

            assert cached["query"] == query

            validate_api_response(
                cached["response"]
            )

            print(
                f"{zone_name}: Cached "
                f"({len(cached['response']['elements'])} "
                f"objects)"
            )

            return cached

        except Exception as error:

            print(
                f"{zone_name}: Invalid cache: {error}"
            )

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = requests.post(
                API_URL,
                data={"data": query},
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            payload = response.json()

            validate_api_response(payload)

            result = {
                "zone_id": zone_id,
                "zone_name": zone_name,
                "downloaded_at": utc_now(),
                "endpoint": API_URL,
                "query": query,
                "response": payload
            }

            save_json(result, cache_file)

            print(
                f"{zone_name}: Downloaded "
                f"({len(payload['elements'])} objects)"
            )

            time.sleep(REQUEST_DELAY)

            return result

        except Exception as error:

            print(
                f"{zone_name}: Attempt "
                f"{attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Download failed: {zone_name}"
                ) from error

            wait_seconds = 30 * attempt

            print(
                f"Waiting {wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)


# ============================================================
# CLASSIFY OSM OBJECTS
# ============================================================

def classify_object(tags):

    categories = []

    if tags.get("office") not in (
        None, "", "no", "vacant"
    ):
        categories.append("office")

    if tags.get("building") == "commercial":
        categories.append("commercial_building")

    if tags.get("building") == "residential":
        categories.append("residential_building")

    if tags.get("building") == "apartments":
        categories.append("apartment_building")

    if tags.get("amenity") == "restaurant":
        categories.append("restaurant")

    if tags.get("amenity") == "cafe":
        categories.append("cafe")

    if tags.get("tourism") == "hotel":
        categories.append("hotel")

    if tags.get("amenity") == "school":
        categories.append("school")

    if tags.get("amenity") == "university":
        categories.append("university")

    if tags.get("shop") == "mall":
        categories.append("shopping_mall")

    elif tags.get("shop") not in (
        None, "", "no", "vacant", "closed"
    ):
        categories.append("retail_shop")

    if tags.get("amenity") == "hospital":
        categories.append("hospital")

    if tags.get("amenity") == "place_of_worship":
        categories.append("place_of_worship")

    if (
        tags.get("railway") == "station"
        and tags.get("station") == "subway"
    ):
        categories.append("metro_station")

    if tags.get("highway") == "bus_stop":
        categories.append("bus_stop")

    if tags.get("railway") == "tram_stop":
        categories.append("tram_stop")

    if tags.get("leisure") == "sports_centre":
        categories.append("sports_centre")

    if tags.get("tourism") == "attraction":
        categories.append("tourist_attraction")

    return sorted(set(categories))


# ============================================================
# EXTRACT REPRESENTATIVE COORDINATES
# ============================================================

def extract_coordinates(element):

    if element["type"] == "node":

        latitude = element.get("lat")
        longitude = element.get("lon")

        coordinate_method = "Node coordinate"

    else:

        center = element.get("center", {})

        latitude = center.get("lat")
        longitude = center.get("lon")

        coordinate_method = (
            "Overpass bounding box center"
        )

    if latitude is None or longitude is None:
        return None

    latitude = float(latitude)
    longitude = float(longitude)

    if not (
        math.isfinite(latitude)
        and math.isfinite(longitude)
    ):
        return None

    if not (
        -90 <= latitude <= 90
        and -180 <= longitude <= 180
    ):
        return None

    return (
        latitude,
        longitude,
        coordinate_method
    )


# ============================================================
# PROCESS OSM OBJECTS
# ============================================================

def process_zone(zone, result):

    payload = result["response"]

    snapshot = payload["osm3s"][
        "timestamp_osm_base"
    ]

    records = []

    seen = set()

    statistics = {
        "zone_name": zone["zone_name"],
        "raw_objects": len(payload["elements"]),
        "duplicate_objects": 0,
        "missing_coordinates": 0,
        "outside_boundary": 0,
        "unclassified_objects": 0,
        "accepted_objects": 0,
        "osm_snapshot": snapshot
    }

    for element in payload["elements"]:

        osm_type = element["type"]
        osm_id = element["id"]

        object_id = f"{osm_type}/{osm_id}"

        if object_id in seen:

            statistics["duplicate_objects"] += 1

            continue

        seen.add(object_id)

        coordinates = extract_coordinates(element)

        if coordinates is None:

            statistics["missing_coordinates"] += 1

            continue

        latitude, longitude, method = coordinates

        point = Point(longitude, latitude)

        if not zone["polygon"].covers(point):

            statistics["outside_boundary"] += 1

            continue

        tags = element.get("tags", {})

        categories = classify_object(tags)

        if not categories:

            statistics["unclassified_objects"] += 1

            continue

        groups = sorted({
            CATEGORY_GROUPS[category]
            for category in categories
        })

        name = (
            tags.get("name:en")
            or tags.get("name")
            or tags.get("name:ar")
            or ""
        )

        record = {
            "object_id": object_id,
            "osm_type": osm_type,
            "osm_id": osm_id,
            "zone_id": zone["zone_id"],
            "zone_name": zone["zone_name"],
            "name": name,
            "name_en": tags.get("name:en", ""),
            "name_ar": tags.get("name:ar", ""),
            "latitude": latitude,
            "longitude": longitude,
            "coordinate_method": method,
            "categories": "|".join(categories),
            "category_groups": "|".join(groups),
            "category_count": len(categories),
            "has_name": bool(name),
            "osm_snapshot": snapshot,
            "downloaded_at": result["downloaded_at"],
            "source_id": SOURCE_ID,
            "data_type": "Mapped OSM Object",
            "is_taxi_demand": False,
            "osm_url": (
                "https://www.openstreetmap.org/"
                f"{osm_type}/{osm_id}"
            ),
            "tags_json": json.dumps(
                tags,
                ensure_ascii=False,
                sort_keys=True
            )
        }

        for category in CATEGORY_GROUPS:

            record[f"is_{category}"] = (
                category in categories
            )

        records.append(record)

    statistics["accepted_objects"] = len(records)

    accounted_objects = (
        statistics["duplicate_objects"]
        + statistics["missing_coordinates"]
        + statistics["outside_boundary"]
        + statistics["unclassified_objects"]
        + statistics["accepted_objects"]
    )

    assert (
        accounted_objects
        == statistics["raw_objects"]
    )

    print(
        f"{zone['zone_name']}: "
        f"{len(records)} accepted, "
        f"{statistics['outside_boundary']} outside, "
        f"{statistics['duplicate_objects']} duplicates"
    )

    return records, statistics


# ============================================================
# BUILD ALL POI DATA
# ============================================================

def build_poi_data(zones):

    all_records = []
    all_statistics = []

    for zone in zones:

        result = download_zone(zone)

        records, statistics = process_zone(
            zone,
            result
        )

        all_records.extend(records)
        all_statistics.append(statistics)

    if not all_records:
        raise ValueError("No accepted OSM objects")

    poi = pd.DataFrame(all_records)

    poi = poi.sort_values(
        ["zone_name", "osm_type", "osm_id"]
    ).reset_index(drop=True)

    return poi, all_statistics


# ============================================================
# BUILD ZONE POI PROFILES
# ============================================================

def build_zone_profiles(poi, zones):

    records = []

    for zone in zones:

        subset = poi[
            poi["zone_id"] == zone["zone_id"]
        ]

        total_objects = len(subset)

        area = zone["area_km2"]

        record = {
            "zone_id": zone["zone_id"],
            "zone_name": zone["zone_name"],
            "area_km2": round(area, 6),
            "total_unique_osm_objects": total_objects,
            "named_objects": int(
                subset["has_name"].sum()
            ),
            "unnamed_objects": int(
                (~subset["has_name"]).sum()
            ),
            "node_count": int(
                (subset["osm_type"] == "node").sum()
            ),
            "way_count": int(
                (subset["osm_type"] == "way").sum()
            ),
            "relation_count": int(
                (subset["osm_type"] == "relation").sum()
            ),
            "poi_density_per_km2": round(
                total_objects / area, 3
            )
        }

        for category in CATEGORY_GROUPS:

            count = int(
                subset[f"is_{category}"].sum()
            )

            record[f"{category}_count"] = count

            record[
                f"{category}_density_per_km2"
            ] = round(count / area, 3)

        for group in sorted(
            set(CATEGORY_GROUPS.values())
        ):

            group_categories = [
                f"is_{category}"
                for category, category_group
                in CATEGORY_GROUPS.items()
                if category_group == group
            ]

            group_count = int(
                subset[group_categories]
                .any(axis=1)
                .sum()
            )

            group_key = group.lower()

            record[
                f"{group_key}_object_count"
            ] = group_count

            record[
                f"{group_key}_density_per_km2"
            ] = round(group_count / area, 3)

        record["total_category_assignments"] = int(
            subset["category_count"].sum()
        )

        record["source_id"] = SOURCE_ID

        record["data_type"] = (
            "Derived OSM Zone Profile"
        )

        record["synthetic_boundary"] = True

        record["is_taxi_demand"] = False

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_data(
    poi,
    zone_metadata,
    profiles,
    zones,
    statistics
):

    assert len(zone_metadata) == 5
    assert len(profiles) == 5
    assert len(statistics) == 5

    assert zone_metadata["zone_id"].is_unique
    assert profiles["zone_id"].is_unique

    assert set(
        zone_metadata["zone_name"]
    ) == EXPECTED_ZONES

    assert set(
        profiles["zone_name"]
    ) == EXPECTED_ZONES

    print("Zone coverage: PASS")

    assert poi["object_id"].is_unique

    print("Unique OSM object IDs: PASS")

    assert not poi.isna().any().any()
    assert not profiles.isna().any().any()
    assert not zone_metadata.isna().any().any()

    print("Missing values: PASS")

    assert poi["latitude"].between(
        -90, 90
    ).all()

    assert poi["longitude"].between(
        -180, 180
    ).all()

    zone_lookup = {
        zone["zone_id"]: zone["polygon"]
        for zone in zones
    }

    for row in poi.itertuples(index=False):

        point = Point(
            row.longitude,
            row.latitude
        )

        assert zone_lookup[
            row.zone_id
        ].covers(point)

    print("Geographic containment: PASS")

    category_columns = [
        f"is_{category}"
        for category in CATEGORY_GROUPS
    ]

    assert (
        poi[category_columns].sum(axis=1)
        == poi["category_count"]
    ).all()

    assert (
        poi["category_count"] >= 1
    ).all()

    print("Category classification: PASS")

    assert (
        profiles["total_unique_osm_objects"].sum()
        == len(poi)
    )

    assert (
        profiles["total_category_assignments"].sum()
        == poi["category_count"].sum()
    )

    for category in CATEGORY_GROUPS:

        assert (
            profiles[f"{category}_count"].sum()
            == poi[f"is_{category}"].sum()
        )

    print("Profile reconciliation: PASS")

    assert (
        profiles["area_km2"] > 0
    ).all()

    assert (
        profiles["poi_density_per_km2"] >= 0
    ).all()

    print("Area and density validation: PASS")

    assert (
        profiles["named_objects"]
        + profiles["unnamed_objects"]
        == profiles["total_unique_osm_objects"]
    ).all()

    assert (
        profiles["node_count"]
        + profiles["way_count"]
        + profiles["relation_count"]
        == profiles["total_unique_osm_objects"]
    ).all()

    print("Object count reconciliation: PASS")

    assert set(poi["source_id"]) == {SOURCE_ID}

    assert set(
        profiles["source_id"]
    ) == {SOURCE_ID}

    assert not poi["is_taxi_demand"].any()
    assert not profiles["is_taxi_demand"].any()
    assert not zone_metadata["is_taxi_demand"].any()

    assert zone_metadata[
        "synthetic_boundary"
    ].all()

    assert not zone_metadata[
        "official_boundary"
    ].any()

    print("Source and data type validation: PASS")


# ============================================================
# SOURCE REGISTRY
# ============================================================

def update_source_registry(poi):

    if SOURCE_REGISTRY.exists():

        registry = json.loads(
            SOURCE_REGISTRY.read_text(
                encoding="utf-8-sig"
            )
        )

    else:

        registry = {
            "project": "Qatar Mobility Intelligence",
            "timezone": TIMEZONE,
            "sources": []
        }

    source = {
        "source_id": SOURCE_ID,
        "title": "OpenStreetMap Geographic Objects",
        "publisher": "OpenStreetMap contributors",
        "access_service": "Overpass API",
        "url": "https://www.openstreetmap.org/",
        "api_endpoint": API_URL,
        "documentation_url": (
            "https://wiki.openstreetmap.org/"
            "wiki/Overpass_API"
        ),
        "license": "Open Database License (ODbL)",
        "license_url": (
            "https://www.openstreetmap.org/copyright"
        ),
        "attribution": (
            "© OpenStreetMap contributors"
        ),
        "accessed_at": utc_now(),
        "osm_snapshots": sorted(
            poi["osm_snapshot"].unique().tolist()
        ),
        "source_type": "Public Geographic Database",
        "data_type": "Mapped OSM Objects",
        "geographic_scope": (
            "Five synthetic operational geofences "
            "in Greater Doha, Qatar"
        ),
        "categories": list(CATEGORY_GROUPS.keys()),
        "verification_status": (
            "API response and structural validation"
        ),
        "limitations": [
            "Not official administrative boundaries.",
            "OSM coverage may be incomplete.",
            "Objects may be outdated.",
            "Distinct OSM objects may represent "
            "the same real-world entity.",
            "Way and relation coordinates use "
            "Overpass bounding box centers.",
            "Center-based inclusion does not measure "
            "full geometry intersection.",
            "Gross geofence area may include water.",
            "Current snapshot is not historical "
            "2025 geographic data.",
            "Object counts do not represent "
            "observed taxi demand.",
            "ODbL redistribution obligations "
            "require review before publication."
        ],
        "is_taxi_demand": False
    }

    sources = [
        item
        for item in registry["sources"]
        if item["source_id"] != SOURCE_ID
    ]

    sources.append(source)

    registry["sources"] = sources

    save_json(registry, SOURCE_REGISTRY)

    return len(sources)


# ============================================================
# VALIDATION REPORT
# ============================================================

def save_validation_report(
    poi,
    zone_metadata,
    profiles,
    statistics,
    source_count
):

    report = {
        "generated_at": utc_now(),
        "validation_status": "PASS",
        "zone_count": len(zone_metadata),
        "category_count": len(CATEGORY_GROUPS),
        "raw_osm_objects": sum(
            item["raw_objects"]
            for item in statistics
        ),
        "accepted_unique_objects": len(poi),
        "duplicate_objects_removed": sum(
            item["duplicate_objects"]
            for item in statistics
        ),
        "missing_coordinate_objects": sum(
            item["missing_coordinates"]
            for item in statistics
        ),
        "outside_boundary_objects": sum(
            item["outside_boundary"]
            for item in statistics
        ),
        "unclassified_objects": sum(
            item["unclassified_objects"]
            for item in statistics
        ),
        "total_category_assignments": int(
            poi["category_count"].sum()
        ),
        "total_area_km2": round(
            float(zone_metadata["area_km2"].sum()),
            3
        ),
        "named_objects": int(
            poi["has_name"].sum()
        ),
        "unnamed_objects": int(
            (~poi["has_name"]).sum()
        ),
        "objects_by_type": {
            str(key): int(value)
            for key, value
            in poi["osm_type"].value_counts().items()
        },
        "objects_by_zone": {
            str(key): int(value)
            for key, value
            in poi["zone_name"].value_counts().items()
        },
        "objects_by_category": {
            category: int(
                poi[f"is_{category}"].sum()
            )
            for category in CATEGORY_GROUPS
        },
        "zone_processing_statistics": statistics,
        "osm_snapshots": sorted(
            poi["osm_snapshot"].unique().tolist()
        ),
        "duplicate_ids_remaining": int(
            poi["object_id"].duplicated().sum()
        ),
        "missing_values": int(
            poi.isna().sum().sum()
        ),
        "zone_profile_records": len(profiles),
        "registered_sources": source_count,
        "synthetic_boundaries": True,
        "official_boundaries": False,
        "historical_geography": False,
        "actual_taxi_demand": False,
        "source_id": SOURCE_ID,
        "license": "ODbL"
    }

    save_json(
        report,
        METADATA_DIR
        / "geographical_validation_report.json"
    )

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    ensure_directories()

    print("=" * 65)
    print("QATAR GEOGRAPHICAL DATA BUILDER")
    print("=" * 65)

    zones = load_zones()

    zone_metadata = build_zone_metadata(zones)

    print("\nZONE AREAS")

    print(
        zone_metadata[
            ["zone_name", "area_km2"]
        ].to_string(index=False)
    )

    print("\nDOWNLOADING OSM DATA")

    poi, statistics = build_poi_data(zones)

    profiles = build_zone_profiles(
        poi,
        zones
    )

    print("\nDATA VALIDATION")

    validate_data(
        poi,
        zone_metadata,
        profiles,
        zones,
        statistics
    )

    save_csv(
        zone_metadata,
        "zone_metadata.csv"
    )

    save_csv(
        poi,
        "points_of_interest.csv"
    )

    save_csv(
        profiles,
        "zone_poi_profiles.csv"
    )

    source_count = update_source_registry(poi)

    report = save_validation_report(
        poi,
        zone_metadata,
        profiles,
        statistics,
        source_count
    )

    print("\nZONE POI PROFILES")

    display_columns = [
        "zone_name",
        "area_km2",
        "total_unique_osm_objects",
        "poi_density_per_km2",
        "office_count",
        "restaurant_count",
        "hotel_count",
        "school_count",
        "university_count",
        "metro_station_count",
        "bus_stop_count"
    ]

    print(
        profiles[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("GEOGRAPHICAL DATA SUMMARY")
    print("=" * 65)

    print(f"Zones: {len(zones)}")

    print(
        f"OSM categories: {len(CATEGORY_GROUPS)}"
    )

    print(
        f"Raw objects: "
        f"{report['raw_osm_objects']}"
    )

    print(
        f"Accepted unique objects: {len(poi)}"
    )

    print(
        f"Total area: "
        f"{report['total_area_km2']} km2"
    )

    print(
        f"Duplicate IDs remaining: "
        f"{report['duplicate_ids_remaining']}"
    )

    print(
        f"Missing values: "
        f"{report['missing_values']}"
    )

    print(
        f"Registered sources: {source_count}"
    )

    print("Actual taxi demand data: No")
    print("Dataset generation: SUCCESS")
    print("=" * 65)


if __name__ == "__main__":
    main()