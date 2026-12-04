
import pandas as pd
import numpy as np
from pathlib import Path

from risk_engine import evaluate_fleet
from route_engine import position_on_route
from dispatch_engine import (
    DispatchEngine,
    PICKUP_SPEED_KMH,
    SERVICE_SPEED_KMH
)
from geofence_engine import (
    load_geofences,
    geographic_assessment
)


BASE_DIR = Path(__file__).resolve().parent
FLEET_PATH = BASE_DIR / "data" / "synthetic" / "robotaxi_fleet.csv"

SCENARIOS = [
    "Normal Operation",
    "Low Battery",
    "Speed Violation",
    "Adverse Weather",
    "Technical Fault",
    "Road Type Violation",
    "Geographic ODD Violation"
]

UPDATE_INTERVAL = 5

RISK_COLUMNS = [
    "risk_level",
    "risk_count",
    "risk_reasons",
    "odd_assessment",
    "odd_violation_count",
    "odd_violations",
    "missing_checks"
]


# --------------------------------------------------
# 1. LOAD INITIAL FLEET
# --------------------------------------------------

def load_initial_fleet():

    fleet = pd.read_csv(
        FLEET_PATH,
        keep_default_na=False
    )

    for column in [
        "battery_level",
        "speed_kmh",
        "latitude",
        "longitude",
        "distance_km"
    ]:
        fleet[column] = fleet[column].astype(float)

    return assess_fleet(fleet)


# --------------------------------------------------
# 2. REUSE EXISTING RISK ENGINE
# --------------------------------------------------

def assess_fleet(fleet):

    clean_fleet = fleet.drop(
        columns=RISK_COLUMNS,
        errors="ignore"
    ).copy()

    evaluated = evaluate_fleet(clean_fleet)

    evaluated["odd_compliance"] = (
        evaluated["odd_assessment"]
    )

    return evaluated


# --------------------------------------------------
# 3. SIMULATION ENGINE
# --------------------------------------------------

class SimulationEngine:

    def __init__(self, seed=42):

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.initial_fleet = load_initial_fleet()
        self.fleet = self.initial_fleet.copy(deep=True)
        self.dispatch = DispatchEngine()
        self.initialize_routes()
        self.fleet = assess_fleet(self.fleet)

        self.tick = 0
        self.elapsed_seconds = 0
        self.running = False

        self.events = []

    # ----------------------------------------------
    # START / PAUSE / RESET
    # ----------------------------------------------
    
    
    
    
    def initialize_routes(self):

        self.routes = {
            **self.dispatch.service_routes,
            **self.dispatch.pickup_routes
        }

        self.routes_by_zone = {}

        for route in self.dispatch.service_routes.values():

            zone = route["zone"]

            self.routes_by_zone.setdefault(
                zone, []
            ).append(route["route_id"])

        self.fleet["route_id"] = ""
        self.fleet["route_distance_m"] = 0.0
        self.fleet["route_progress_pct"] = 0.0
        self.fleet["heading"] = 0.0

        self.fleet["pickup_distance_km"] = 0.0
        self.fleet["service_distance_km"] = 0.0

        self.fleet["revenue_qar"] = (
            self.fleet["revenue_qar"].astype(float)
        )

        for zone, route_ids in self.routes_by_zone.items():

            candidates = self.fleet[
                self.fleet["zone"] == zone
            ]

            for number, (idx, vehicle) in enumerate(
                candidates.iterrows()
            ):

                route_id = route_ids[
                    number % len(route_ids)
                ]

                route = self.routes[route_id]

                start_distance = (
                    route["geometry_distance_m"]
                    * (0.10 + 0.07 * (number % 10))
                )

                position = position_on_route(
                    route,
                    start_distance
                )

                self.fleet.at[idx, "latitude"] = (
                    position["latitude"]
                )

                self.fleet.at[idx, "longitude"] = (
                    position["longitude"]
                )

                self.fleet.at[idx, "heading"] = (
                    position["heading"]
                )

                if vehicle["status"] == "In Service":

                    self.fleet.at[idx, "route_id"] = (
                        route_id
                    )

                    self.fleet.at[idx, "route_distance_m"] = (
                        position["distance_m"]
                    )

                    self.fleet.at[idx, "route_progress_pct"] = (
                        position["progress_pct"]
                    )

    def start(self):

        self.running = True

    def pause(self):

        self.running = False

    def reset(self):
        
        self.dispatch.reset()

        self.fleet = self.initial_fleet.copy(deep=True)
        self.initialize_routes()
        self.fleet = assess_fleet(self.fleet)

        self.rng = np.random.default_rng(self.seed)

        self.tick = 0
        self.elapsed_seconds = 0
        self.running = False

        self.events = []

        return self.get_snapshot()

    # ----------------------------------------------
    # NORMAL VEHICLE MOVEMENT
    # ----------------------------------------------
    
    
    def assign_route(
        self, idx, route_id, status, speed, passengers
    ):

        route = self.routes[route_id]

        position = position_on_route(route, 0)

        values = {
            "route_id": route_id,
            "route_distance_m": 0.0,
            "route_progress_pct": 0.0,
            "latitude": position["latitude"],
            "longitude": position["longitude"],
            "heading": position["heading"],
            "status": status,
            "speed_kmh": min(
                speed,
                float(self.fleet.at[idx, "max_speed_kmh"])
            ),
            "passenger_count": passengers
        }

        for column, value in values.items():

            self.fleet.at[idx, column] = value


    def dispatch_available_vehicles(self):

        for idx, vehicle in self.fleet.iterrows():

            job = self.dispatch.create_assignment(
                vehicle,
                self.elapsed_seconds
            )

            if job is None:
                continue

            self.assign_route(
                idx,
                job["pickup_route_id"],
                "Heading to Pickup",
                PICKUP_SPEED_KMH,
                0
            )


    def handle_route_arrival(self, idx):

        vehicle = self.fleet.loc[idx]

        vehicle_id = vehicle["vehicle_id"]

        if vehicle["status"] == "Heading to Pickup":

            passengers = int(
                self.rng.integers(1, 5)
            )

            job = self.dispatch.start_service(
                vehicle_id,
                self.elapsed_seconds,
                passengers
            )

            if job is not None:

                self.assign_route(
                    idx,
                    job["service_route_id"],
                    "In Service",
                    SERVICE_SPEED_KMH,
                    passengers
                )

                return

            self.fleet.at[idx, "status"] = "Out of Service"
            self.fleet.at[idx, "speed_kmh"] = 0
            return

        job = self.dispatch.complete_trip(
            vehicle_id,
            self.elapsed_seconds
        )

        if job is not None:

            self.fleet.at[idx, "revenue_qar"] += (
                job["fare_qar"]
            )

        self.fleet.at[idx, "completed_trips"] += 1
        self.fleet.at[idx, "status"] = "Available"
        self.fleet.at[idx, "speed_kmh"] = 0
        self.fleet.at[idx, "passenger_count"] = 0

        self.dispatch.register_arrival(
            vehicle_id,
            self.elapsed_seconds
        )


    
    def update_normal_operations(self):

        for idx, vehicle in self.fleet.iterrows():

            status = vehicle["status"]
            vehicle_id = vehicle["vehicle_id"]

            if status in (
                "In Service",
                "Heading to Pickup"
            ):

                battery = float(vehicle["battery_level"])

                # Cancel unsafe dispatched jobs
                if vehicle_id in self.dispatch.active_jobs:

                    if (
                        vehicle["risk_level"] != "Low"
                        or vehicle["odd_assessment"] != "Compliant"
                        or battery < 20
                    ):

                        self.dispatch.cancel_job(
                            vehicle_id,
                            self.elapsed_seconds,
                            "Safety restriction"
                        )

                        self.fleet.at[idx, "status"] = (
                            "Out of Service"
                        )

                        self.fleet.at[idx, "speed_kmh"] = 0
                        self.fleet.at[idx, "passenger_count"] = 0

                        continue

                if battery <= 0:

                    self.dispatch.cancel_job(
                        vehicle_id,
                        self.elapsed_seconds,
                        "Battery depleted"
                    )

                    self.fleet.at[idx, "status"] = (
                        "Out of Service"
                    )

                    self.fleet.at[idx, "speed_kmh"] = 0
                    self.fleet.at[idx, "passenger_count"] = 0

                    continue

                max_speed = float(
                    vehicle["max_speed_kmh"]
                )

                speed = float(vehicle["speed_kmh"])

                if speed <= max_speed:

                    speed = float(np.clip(
                        speed + self.rng.uniform(-3, 3),
                        0,
                        max_speed
                    ))

                planned_distance = min(
                    speed * UPDATE_INTERVAL / 3600,
                    battery / 0.30
                )

                route_id = vehicle["route_id"]

                if route_id not in self.routes:

                    self.dispatch.cancel_job(
                        vehicle_id,
                        self.elapsed_seconds,
                        "Missing route"
                    )

                    self.fleet.at[idx, "status"] = (
                        "Out of Service"
                    )

                    self.fleet.at[idx, "speed_kmh"] = 0
                    self.fleet.at[idx, "passenger_count"] = 0

                    continue

                route = self.routes[route_id]

                previous_distance = float(
                    vehicle["route_distance_m"]
                )

                position = position_on_route(
                    route,
                    previous_distance
                    + planned_distance * 1000
                )

                actual_distance = max(
                    0,
                    (
                        position["distance_m"]
                        - previous_distance
                    ) / 1000
                )

                battery = max(
                    0,
                    battery - actual_distance * 0.30
                )

                self.fleet.at[idx, "battery_level"] = (
                    round(battery, 4)
                )

                self.fleet.at[idx, "speed_kmh"] = (
                    round(speed, 2)
                )

                self.fleet.at[idx, "distance_km"] += (
                    actual_distance
                )

                distance_column = (
                    "pickup_distance_km"
                    if status == "Heading to Pickup"
                    else "service_distance_km"
                )

                self.fleet.at[idx, distance_column] += (
                    actual_distance
                )

                for column in [
                    "latitude",
                    "longitude",
                    "heading"
                ]:

                    self.fleet.at[idx, column] = (
                        position[column]
                    )

                self.fleet.at[idx, "route_distance_m"] = (
                    position["distance_m"]
                )

                self.fleet.at[idx, "route_progress_pct"] = (
                    position["progress_pct"]
                )

                if battery <= 0:

                    self.dispatch.cancel_job(
                        vehicle_id,
                        self.elapsed_seconds,
                        "Battery depleted"
                    )

                    self.fleet.at[idx, "status"] = (
                        "Out of Service"
                    )

                    self.fleet.at[idx, "speed_kmh"] = 0
                    self.fleet.at[idx, "passenger_count"] = 0

                elif position["arrived"]:

                    self.handle_route_arrival(idx)

            elif status == "Charging":

                battery = min(
                    100,
                    float(vehicle["battery_level"])
                    + 0.02 * UPDATE_INTERVAL
                )

                self.fleet.at[idx, "battery_level"] = (
                    round(battery, 4)
                )

                self.fleet.at[idx, "speed_kmh"] = 0

                if battery >= 100:

                    self.fleet.at[idx, "status"] = (
                        "Available"
                    )

            else:

                self.fleet.at[idx, "speed_kmh"] = 0


    # ----------------------------------------------
    # APPLY SCENARIO
    # ----------------------------------------------

    def apply_scenario(self, scenario, vehicle_id=None):

        if scenario not in SCENARIOS:

            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        if scenario == "Normal Operation":

            return self.get_snapshot()

        candidates = self.fleet[
            self.fleet["status"] == "In Service"
        ]

        if candidates.empty:

            raise ValueError(
                "No in-service vehicles available."
            )

        if vehicle_id is None:

            idx = self.rng.choice(
                candidates.index.to_numpy()
            )

        else:

            selected = candidates[
                candidates["vehicle_id"] == vehicle_id
            ]

            if selected.empty:

                raise ValueError(
                    "Select an existing in-service vehicle."
                )

            idx = selected.index[0]

        selected_id = self.fleet.at[idx, "vehicle_id"]

        # Scenario 1: Low battery
        if scenario == "Low Battery":

            self.fleet.at[idx, "battery_level"] = 15.0

        # Scenario 2: Speed violation
        elif scenario == "Speed Violation":

            max_speed = self.fleet.at[idx, "max_speed_kmh"]

            self.fleet.at[idx, "speed_kmh"] = float(
                max_speed + 15
            )

        # Scenario 3: Adverse weather
        elif scenario == "Adverse Weather":

            self.fleet.at[idx, "weather_condition"] = (
                "Heavy Rain"
            )

        # Scenario 4: Technical fault
        elif scenario == "Technical Fault":

            self.fleet.at[idx, "incident_status"] = (
                "Technical Fault"
            )

            self.fleet.at[idx, "status"] = "Out of Service"

            self.fleet.at[idx, "speed_kmh"] = 0
            self.dispatch.cancel_job(
                selected_id,
                self.elapsed_seconds,
                "Technical Fault"
            )
            self.fleet.at[idx, "passenger_count"] = 0

        # Scenario 5: Road type violation
        elif scenario == "Road Type Violation":

            self.fleet.at[idx, "road_type"] = "Highway"
                # Scenario 6: Geographic ODD violation
        elif scenario == "Geographic ODD Violation":

            zone = self.fleet.at[idx, "zone"]

            features = load_geofences()["features"]

            feature = next(
                (
                    f for f in features
                    if f["properties"]["zone"] == zone
                ),
                None
            )

            if feature is None:
                raise ValueError(
                    f"No geofence found for {zone}"
                )

            ring = feature["geometry"]["coordinates"][0]

            longitudes, latitudes = zip(*ring)

            # Generate a synthetic position outside the ODD
            new_latitude = (
                min(latitudes) + max(latitudes)
            ) / 2

            new_longitude = min(longitudes) - 0.002

            # Verify that the new position is outside
            geo_status = geographic_assessment(
                zone,
                new_latitude,
                new_longitude
            )

            if geo_status != "Outside":
                raise ValueError(
                    "Could not generate an outside ODD position."
                )

            self.fleet.at[idx, "latitude"] = new_latitude
            self.fleet.at[idx, "longitude"] = new_longitude

            # Cancel active dispatch job
            self.dispatch.cancel_job(
                selected_id,
                self.elapsed_seconds,
                "Geographic ODD Violation"
            )

            # Simulated safety stop
            self.fleet.at[idx, "status"] = "Out of Service"
            self.fleet.at[idx, "speed_kmh"] = 0
            self.fleet.at[idx, "passenger_count"] = 0

            # Remove the assigned route
            self.fleet.at[idx, "route_id"] = ""
            self.fleet.at[idx, "route_distance_m"] = 0.0
            self.fleet.at[idx, "route_progress_pct"] = 0.0

        # Recalculate risk immediately
        self.fleet = assess_fleet(self.fleet)

        vehicle = self.fleet[
            self.fleet["vehicle_id"] == selected_id
        ].iloc[0]

        # Record scenario event
               # Record scenario event
        self.events.append({

            "tick": self.tick,
            "elapsed_seconds": self.elapsed_seconds,
            "vehicle_id": selected_id,
            "zone": vehicle["zone"],
            "scenario": scenario,
            "latitude": float(vehicle["latitude"]),
            "longitude": float(vehicle["longitude"]),

            "geographic_odd": geographic_assessment(
                vehicle["zone"],
                vehicle["latitude"],
                vehicle["longitude"]
            ),

            "risk_level": vehicle["risk_level"],
            "risk_reasons": vehicle["risk_reasons"],
            "odd_assessment": vehicle["odd_assessment"]

        })

        return self.get_snapshot()

    # ----------------------------------------------
    # ADVANCE SIMULATION
    # ----------------------------------------------

    
    def step(self):

        if not self.running:

            return self.get_snapshot()

        self.tick += 1
        self.elapsed_seconds += UPDATE_INTERVAL

        self.fleet = assess_fleet(self.fleet)

        self.update_normal_operations()

        self.fleet = assess_fleet(self.fleet)

        self.dispatch_available_vehicles()

        self.fleet = assess_fleet(self.fleet)

        return self.get_snapshot()

    # ----------------------------------------------
    # CURRENT FLEET SNAPSHOT
    # ----------------------------------------------

    def get_snapshot(self):

        return self.fleet.copy(deep=True)

    # ----------------------------------------------
    # CURRENT ALERTS
    # ----------------------------------------------

    def get_alerts(self):

        alerts = self.fleet[
            (self.fleet["risk_count"] > 0)
            | (self.fleet["odd_assessment"] == "Unknown")
        ]

        return alerts.copy()

    # ----------------------------------------------
    # EVENT HISTORY
    # ----------------------------------------------

    def get_event_history(self):

        return pd.DataFrame(
            self.events,
            columns=[
                "tick",
                "elapsed_seconds",
                "vehicle_id",
                "zone",
                "scenario",
                "latitude",
                "longitude",
                "geographic_odd",
                "risk_level",
                "risk_reasons",
                "odd_assessment"
            ]
        )

    # ----------------------------------------------
    # LIVE KPI SUMMARY
    # ----------------------------------------------


    def get_dispatch_summary(self):

        summary = self.dispatch.get_summary()

        summary["pickup_distance_km"] = round(
            float(
                self.fleet["pickup_distance_km"].sum()
            ),
            2
        )

        summary["service_distance_km"] = round(
            float(
                self.fleet["service_distance_km"].sum()
            ),
            2
        )

        return summary

    def get_summary(self):

        fleet = self.fleet

        return {

            "total_vehicles": len(fleet),

            "in_service": int(
                (fleet["status"] == "In Service").sum()
            ),

            "available": int(
                (fleet["status"] == "Available").sum()
            ),

            "charging": int(
                (fleet["status"] == "Charging").sum()
            ),

            "out_of_service": int(
                (fleet["status"] == "Out of Service").sum()
            ),

            "average_battery": round(
                float(fleet["battery_level"].mean()), 2
            ),

            "low_risk": int(
                (fleet["risk_level"] == "Low").sum()
            ),

            "medium_risk": int(
                (fleet["risk_level"] == "Medium").sum()
            ),

            "high_risk": int(
                (fleet["risk_level"] == "High").sum()
            ),

            "critical_risk": int(
                (fleet["risk_level"] == "Critical").sum()
            ),

            "odd_violations": int(
                (fleet["odd_assessment"] == "Violation").sum()
            ),

            "odd_unknown": int(
                (fleet["odd_assessment"] == "Unknown").sum()
            ),

            "tick": self.tick,

            "elapsed_seconds": self.elapsed_seconds,

            "running": self.running

        }


# --------------------------------------------------
# 4. STANDALONE DEMONSTRATION
# --------------------------------------------------

if __name__ == "__main__":

    engine = SimulationEngine()

    print("=" * 60)
    print("ROBOTAXI LIVE SIMULATION ENGINE")
    print("SYNTHETIC DATA - DEMONSTRATION ONLY")
    print("=" * 60)

    print("\nINITIAL FLEET SUMMARY")

    for key, value in engine.get_summary().items():

        print(f"{key}: {value}")

    print("\nSCENARIO DEMONSTRATION")

    for scenario in SCENARIOS:

        engine.reset()
        engine.start()

        engine.apply_scenario(
            scenario,
            vehicle_id="KARWA-001"
        )

        engine.step()

        vehicle = engine.get_snapshot()

        vehicle = vehicle[
            vehicle["vehicle_id"] == "KARWA-001"
        ].iloc[0]

        print("\n" + "-" * 50)

        print("Scenario:", scenario)
        print("Vehicle:", vehicle["vehicle_id"])
        print("Status:", vehicle["status"])
        print("Battery:", vehicle["battery_level"])
        print("Speed:", vehicle["speed_kmh"])
        print("Risk:", vehicle["risk_level"])
        print("Risk reasons:", vehicle["risk_reasons"])
        print("ODD:", vehicle["odd_assessment"])

    engine.reset()

    print("\n" + "=" * 60)
    print("SIMULATION DEMONSTRATION COMPLETED")
    print("=" * 60)
