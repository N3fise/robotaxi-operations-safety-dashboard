
import json
import time
from datetime import datetime, timezone

from route_engine import (
    ROUTES_DIR,
    OSRM_URL,
    load_routes,
    get_route,
    haversine_distance
)

OUTPUT_PATH = ROUTES_DIR / "pickup_routes.json"

# Maximum permitted endpoint mismatch in meters
MAX_ENDPOINT_GAP = 2.0


def validate_connection(connection, previous, following):

    start_gap = haversine_distance(
        previous["destination"],
        connection["start"]
    )

    end_gap = haversine_distance(
        connection["destination"],
        following["start"]
    )

    if start_gap > MAX_ENDPOINT_GAP:
        raise ValueError(
            f"Start mismatch: {start_gap:.2f} m"
        )

    if end_gap > MAX_ENDPOINT_GAP:
        raise ValueError(
            f"Destination mismatch: {end_gap:.2f} m"
        )

    if connection["geometry_distance_m"] <= 0:
        raise ValueError("Invalid connection length")

    return start_gap, end_gap


def generate_pickup_routes():

    service_routes = load_routes()

    if len(service_routes) != 20:
        raise ValueError(
            "Expected 20 service routes."
        )

    routes_by_zone = {}

    for route in service_routes:

        routes_by_zone.setdefault(
            route["zone"], []
        ).append(route)

    cached = {}

    if OUTPUT_PATH.exists():

        with open(
            OUTPUT_PATH, "r", encoding="utf-8"
        ) as file:

            cached = {
                route["route_id"]: route
                for route in json.load(file)["routes"]
            }

    connections = {}

    def save():

        output = {
            "dataset_name": "Robotaxi Pickup Routes",
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "source_url": OSRM_URL,
            "map_source": "https://www.openstreetmap.org/",
            "data_type": "Synthetic pickup routes",
            "official_mowasalat_routes": False,
            "route_count": len(connections),
            "routes": list(connections.values())
        }

        temporary = OUTPUT_PATH.with_suffix(".tmp")

        with open(
            temporary, "w", encoding="utf-8"
        ) as file:

            json.dump(
                output,
                file,
                indent=2,
                ensure_ascii=False
            )

        temporary.replace(OUTPUT_PATH)

    print("=" * 60)
    print("ROBOTAXI PICKUP ROUTE GENERATOR")
    print("=" * 60)

    for zone, routes in routes_by_zone.items():

        routes = sorted(
            routes,
            key=lambda route: route["route_id"]
        )

        print(f"\nZONE: {zone}")
        print("-" * 50)

        for i, previous in enumerate(routes):

            following = routes[
                (i + 1) % len(routes)
            ]

            route_id = (
                f"PU-{previous['route_id']}"
                f"-{following['route_id']}"
            )

            connection = cached.get(route_id)

            if connection is not None:

                try:

                    validate_connection(
                        connection,
                        previous,
                        following
                    )

                    connections[route_id] = connection

                    print(f"{route_id}: CACHED")

                    continue

                except ValueError:

                    connection = None

            try:

                connection = get_route(
                    route_id,
                    [
                        previous["destination"],
                        following["start"]
                    ]
                )

                connection["zone"] = zone
                connection["route_type"] = "Pickup"

                connection["from_route_id"] = (
                    previous["route_id"]
                )

                connection["to_route_id"] = (
                    following["route_id"]
                )

                start_gap, end_gap = validate_connection(
                    connection,
                    previous,
                    following
                )

                connection["start_gap_m"] = start_gap
                connection["end_gap_m"] = end_gap

                connections[route_id] = connection

                save()

                print(f"{route_id}: SUCCESS")

                print(
                    "Distance:",
                    round(
                        connection["distance_m"] / 1000,
                        2
                    ),
                    "km"
                )

                print(
                    f"Endpoint gaps: "
                    f"{start_gap:.3f} m / "
                    f"{end_gap:.3f} m"
                )

            except Exception as error:

                print(f"{route_id}: FAILED")
                print("Reason:", error)

            finally:

                time.sleep(2)

    save()

    print("\n" + "=" * 60)
    print("PICKUP ROUTE GENERATION COMPLETED")
    print("=" * 60)

    for zone in routes_by_zone:

        count = sum(
            route["zone"] == zone
            for route in connections.values()
        )

        print(f"{zone}: {count} pickup routes")

    print("\nTotal pickup routes:", len(connections))
    print("Saved to:", OUTPUT_PATH)

    if len(connections) != 20:

        print("WARNING: Some connections are missing.")

    return list(connections.values())


def load_pickup_routes():

    with open(
        OUTPUT_PATH, "r", encoding="utf-8"
    ) as file:

        return json.load(file)["routes"]


if __name__ == "__main__":

    generate_pickup_routes()
