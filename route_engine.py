
import json
import time
import math
import requests
from pathlib import Path
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parent
ROUTES_DIR = BASE_DIR / "data" / "routes"

ROUTES_DIR.mkdir(parents=True, exist_ok=True)

OSRM_URL = "https://router.project-osrm.org"

# Hypothetical route waypoints: latitude, longitude
WEST_BAY_ROUTES = {
    "WB-001": [
        (25.3250, 51.5300),
        (25.3290, 51.5340)
    ],
    "WB-002": [
        (25.3260, 51.5320),
        (25.3310, 51.5290)
    ],
    "WB-003": [
        (25.3230, 51.5300),
        (25.3280, 51.5350)
    ],
    "WB-004": [
        (25.3270, 51.5350),
        (25.3220, 51.5290)
    ]
}

ADDITIONAL_ROUTES = {

    "The Pearl": {

        "TP-001": [
            (25.3690, 51.5510),
            (25.3730, 51.5470)
        ],

        "TP-002": [
            (25.3660, 51.5480),
            (25.3700, 51.5540)
        ],

        "TP-003": [
            (25.3710, 51.5490),
            (25.3670, 51.5530)
        ],

        "TP-004": [
            (25.3680, 51.5520),
            (25.3740, 51.5500)
        ]
    },

    "Lusail": {

        "LU-001": [
            (25.4190, 51.4900),
            (25.4230, 51.4950)
        ],

        "LU-002": [
            (25.4160, 51.4880),
            (25.4210, 51.4920)
        ],

        "LU-003": [
            (25.4220, 51.4870),
            (25.4170, 51.4950)
        ],

        "LU-004": [
            (25.4180, 51.4930),
            (25.4240, 51.4900)
        ]
    },

    "Msheireb": {

        "MS-001": [
            (25.2850, 51.5260),
            (25.2890, 51.5300)
        ],

        "MS-002": [
            (25.2820, 51.5240),
            (25.2870, 51.5280)
        ],

        "MS-003": [
            (25.2880, 51.5250),
            (25.2830, 51.5300)
        ],

        "MS-004": [
            (25.2840, 51.5290),
            (25.2900, 51.5260)
        ]
    },

    "Education City": {

        "EC-001": [
            (25.3130, 51.4380),
            (25.3180, 51.4420)
        ],

        "EC-002": [
            (25.3100, 51.4350),
            (25.3150, 51.4400)
        ],

        "EC-003": [
            (25.3170, 51.4360),
            (25.3120, 51.4430)
        ],

        "EC-004": [
            (25.3140, 51.4410),
            (25.3190, 51.4380)
        ]
    }
}


def haversine_distance(point1, point2):

    lat1, lon1 = map(math.radians, point1)
    lat2, lon2 = map(math.radians, point2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 6371000 * 2 * math.asin(
        math.sqrt(min(1, a))
    )


def get_route(route_id, waypoints):

    coordinates = ";".join(
        f"{lon},{lat}"
        for lat, lon in waypoints
    )

    response = requests.get(
        f"{OSRM_URL}/route/v1/driving/{coordinates}",
        params={
            "overview": "full",
            "geometries": "geojson",
            "steps": "false",
            "alternatives": "false"
        },
        headers={
            "User-Agent": "RobotaxiDashboardDemo/1.0"
        },
        timeout=30
    )

    response.raise_for_status()
    result = response.json()

    if result.get("code") != "Ok":
        raise RuntimeError(
            f"Route generation failed: {route_id}"
        )

    route = result["routes"][0]

    # Convert GeoJSON longitude/latitude
    # to Leaflet latitude/longitude
    points = [
        [lat, lon]
        for lon, lat in route["geometry"]["coordinates"]
    ]

    if len(points) < 2:
        raise ValueError("Invalid route geometry")

    cumulative_distances = [0.0]

    for i in range(1, len(points)):

        segment_distance = haversine_distance(
            points[i - 1],
            points[i]
        )

        cumulative_distances.append(
            cumulative_distances[-1]
            + segment_distance
        )

    if cumulative_distances[-1] <= 0:
        raise ValueError("Route has zero length")

    return {
        "route_id": route_id,
        "zone": "West Bay",
        "distance_m": route["distance"],
        "duration_s": route["duration"],
        "geometry_distance_m": cumulative_distances[-1],
        "coordinates": points,
        "cumulative_distances": cumulative_distances,
        "start": points[0],
        "destination": points[-1],
        "data_type": "Synthetic route on real road geometry",
        "source": "OpenStreetMap / OSRM"
    }


def generate_routes():

    routes = []

    print("=" * 60)
    print("ROBOTAXI ROAD ROUTE GENERATOR")
    print("=" * 60)

    for route_id, waypoints in WEST_BAY_ROUTES.items():

        print(f"\nGenerating {route_id}...")

        route = get_route(route_id, waypoints)
        routes.append(route)

        print("Status: SUCCESS")
        print(
            "Distance:",
            round(route["distance_m"] / 1000, 2),
            "km"
        )
        print(
            "Route points:",
            len(route["coordinates"])
        )

        time.sleep(1.2)

    output = {
        "dataset_name": "West Bay Robotaxi Demo Routes",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_url": OSRM_URL,
        "map_source": "https://www.openstreetmap.org/",
        "data_type": "Synthetic routes on real road geometry",
        "official_mowasalat_routes": False,
        "route_count": len(routes),
        "routes": routes
    }

    output_path = ROUTES_DIR / "west_bay_routes.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("ROUTE GENERATION COMPLETED")
    print("Total routes:", len(routes))
    print("Saved to:", output_path)
    print("=" * 60)

    return routes


def load_routes():

    path = ROUTES_DIR / "all_zone_routes.json"

    if not path.exists():

        path = ROUTES_DIR / "west_bay_routes.json"

    with open(path, "r", encoding="utf-8") as file:

        data = json.load(file)

    return data["routes"]



def position_on_route(route, distance_m):

    from bisect import bisect_right

    points = route["coordinates"]
    distances = route["cumulative_distances"]

    total_distance = distances[-1]

    distance_m = max(
        0.0,
        min(float(distance_m), total_distance)
    )

    index = bisect_right(
        distances,
        distance_m
    ) - 1

    index = max(
        0,
        min(index, len(points) - 2)
    )

    start = points[index]
    end = points[index + 1]

    segment_length = (
        distances[index + 1]
        - distances[index]
    )

    fraction = (
        (distance_m - distances[index])
        / segment_length
        if segment_length > 0
        else 0
    )

    fraction = max(0, min(1, fraction))

    latitude = (
        start[0]
        + (end[0] - start[0]) * fraction
    )

    longitude = (
        start[1]
        + (end[1] - start[1]) * fraction
    )

    dy = end[0] - start[0]

    dx = (
        (end[1] - start[1])
        * math.cos(math.radians(latitude))
    )

    heading = (
        math.degrees(math.atan2(dx, dy))
        + 360
    ) % 360

    return {
        "latitude": latitude,
        "longitude": longitude,
        "heading": heading,
        "distance_m": distance_m,
        "progress_pct": (
            distance_m / total_distance * 100
        ),
        "arrived": distance_m >= total_distance
    }

def generate_all_routes():

    # Preserve previously generated West Bay routes
    routes = load_routes()

    output_path = ROUTES_DIR / "all_zone_routes.json"

    # Reuse cached routes if available
    if output_path.exists():

        with open(output_path, "r", encoding="utf-8") as file:
            routes = json.load(file)["routes"]

    existing_ids = {
        route["route_id"]
        for route in routes
    }

    def save_routes():

        output = {
            "dataset_name": "Doha Robotaxi Demo Routes",
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "source_url": OSRM_URL,
            "map_source": "https://www.openstreetmap.org/",
            "data_type": "Synthetic routes on real road geometry",
            "official_mowasalat_routes": False,
            "route_count": len(routes),
            "routes": routes
        }

        temporary_path = output_path.with_suffix(".tmp")

        with open(temporary_path, "w", encoding="utf-8") as file:

            json.dump(
                output,
                file,
                indent=2,
                ensure_ascii=False
            )

        temporary_path.replace(output_path)

    print("=" * 60)
    print("DOHA MULTI-ZONE ROUTE GENERATOR")
    print("=" * 60)

    for zone, zone_routes in ADDITIONAL_ROUTES.items():

        print(f"\nZONE: {zone}")
        print("-" * 50)

        for route_id, waypoints in zone_routes.items():

            if route_id in existing_ids:

                print(f"{route_id}: CACHED")
                continue

            try:

                route = get_route(
                    route_id,
                    waypoints
                )

                route["zone"] = zone

                routes.append(route)
                existing_ids.add(route_id)

                save_routes()

                print(f"{route_id}: SUCCESS")

                print(
                    "Distance:",
                    round(route["distance_m"] / 1000, 2),
                    "km"
                )

                print(
                    "Route points:",
                    len(route["coordinates"])
                )

            except Exception as error:

                print(f"{route_id}: FAILED")
                print("Reason:", error)

            finally:

                time.sleep(2)

    save_routes()

    print("\n" + "=" * 60)
    print("MULTI-ZONE ROUTE GENERATION COMPLETED")
    print("=" * 60)

    for zone in ["West Bay", *ADDITIONAL_ROUTES.keys()]:

        count = sum(
            route["zone"] == zone
            for route in routes
        )

        print(f"{zone}: {count} routes")

    print("\nTotal routes:", len(routes))
    print("Saved to:", output_path)

    if len(routes) != 20:

        print("WARNING: Some routes are missing.")

    return routes


if __name__ == "__main__":

    generate_all_routes()
