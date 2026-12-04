
from route_engine import (
    load_routes,
    haversine_distance
)

from generate_pickup_routes import load_pickup_routes


MIN_DISPATCH_BATTERY = 25.0
DISPATCH_WAIT_SECONDS = 15
PICKUP_SPEED_KMH = 25.0
SERVICE_SPEED_KMH = 35.0

# Illustrative fare assumptions, not official Karwa fares
BASE_FARE_QAR = 10.0
FARE_PER_KM_QAR = 2.0

MAX_POSITION_GAP_M = 2.0


class DispatchEngine:

    def __init__(self):

        self.service_routes = {
            route["route_id"]: route
            for route in load_routes()
        }

        self.pickup_routes = {
            route["route_id"]: route
            for route in load_pickup_routes()
        }

        self.connections = {}

        for route in self.pickup_routes.values():

            self.connections[
                route["from_route_id"]
            ] = route

        self.reset()

    def reset(self):

        self.waiting_since = {}
        self.active_jobs = {}
        self.history = []
        self.job_counter = 0

    def is_eligible(self, vehicle):

        return (
            vehicle["status"] == "Available"
            and float(vehicle["battery_level"])
                >= MIN_DISPATCH_BATTERY
            and vehicle["risk_level"] == "Low"
            and vehicle["odd_assessment"] == "Compliant"
            and str(vehicle["incident_status"])
                .strip().lower() in ("none", "")
        )

    def register_arrival(self, vehicle_id, elapsed_seconds):

        self.waiting_since[vehicle_id] = elapsed_seconds

    def calculate_fare(self, distance_km):

        return round(
            BASE_FARE_QAR
            + max(0, distance_km) * FARE_PER_KM_QAR,
            2
        )

    def create_assignment(self, vehicle, elapsed_seconds):

        vehicle_id = vehicle["vehicle_id"]

        if not self.is_eligible(vehicle):
            return None

        if vehicle_id in self.active_jobs:
            return None

        if vehicle_id not in self.waiting_since:
            return None

        waiting_time = (
            elapsed_seconds
            - self.waiting_since[vehicle_id]
        )

        if waiting_time < DISPATCH_WAIT_SECONDS:
            return None

        previous_route_id = vehicle["route_id"]

        connection = self.connections.get(
            previous_route_id
        )

        if connection is None:
            return None

        if float(vehicle["route_progress_pct"]) < 100:
            return None

        next_route = self.service_routes.get(
            connection["to_route_id"]
        )

        if next_route is None:
            return None

        if (
            connection["zone"] != vehicle["zone"]
            or next_route["zone"] != vehicle["zone"]
        ):
            return None

        current_position = (
            float(vehicle["latitude"]),
            float(vehicle["longitude"])
        )

        gap = haversine_distance(
            current_position,
            connection["start"]
        )

        if gap > MAX_POSITION_GAP_M:
            return None

        destination_gap = haversine_distance(
            connection["destination"],
            next_route["start"]
        )

        if destination_gap > MAX_POSITION_GAP_M:
            return None

        self.job_counter += 1

        job = {
            "job_id": f"TRIP-{self.job_counter:06d}",
            "vehicle_id": vehicle_id,
            "zone": vehicle["zone"],
            "status": "Heading to Pickup",
            "pickup_route_id": connection["route_id"],
            "service_route_id": next_route["route_id"],
            "assigned_at": elapsed_seconds,
            "picked_up_at": None,
            "completed_at": None,
            "passengers": 0,
            "pickup_time_seconds": None,
            "service_distance_km": (
                next_route["geometry_distance_m"] / 1000
            ),
            "fare_qar": 0.0
        }

        self.active_jobs[vehicle_id] = job
        self.waiting_since.pop(vehicle_id, None)

        return job.copy()

    def start_service(
        self,
        vehicle_id,
        elapsed_seconds,
        passengers=1
    ):

        job = self.active_jobs.get(vehicle_id)

        if job is None:
            return None

        if job["status"] != "Heading to Pickup":
            return None

        if elapsed_seconds < job["assigned_at"]:
            raise ValueError("Invalid pickup time")

        if not 1 <= passengers <= 4:
            raise ValueError("Invalid passenger count")

        job["status"] = "In Service"
        job["picked_up_at"] = elapsed_seconds
        job["passengers"] = passengers

        job["pickup_time_seconds"] = (
            elapsed_seconds - job["assigned_at"]
        )

        return job.copy()

    def complete_trip(self, vehicle_id, elapsed_seconds):

        job = self.active_jobs.get(vehicle_id)

        if job is None:
            return None

        if job["status"] != "In Service":
            return None

        if elapsed_seconds < job["picked_up_at"]:
            raise ValueError("Invalid completion time")

        job["status"] = "Completed"
        job["completed_at"] = elapsed_seconds

        job["fare_qar"] = self.calculate_fare(
            job["service_distance_km"]
        )

        self.history.append(job.copy())

        del self.active_jobs[vehicle_id]

        self.register_arrival(
            vehicle_id,
            elapsed_seconds
        )

        return job.copy()

    def cancel_job(
        self,
        vehicle_id,
        elapsed_seconds,
        reason
    ):

        self.waiting_since.pop(vehicle_id, None)

        job = self.active_jobs.pop(
            vehicle_id, None
        )

        if job is None:
            return None

        job["status"] = "Cancelled"
        job["cancelled_at"] = elapsed_seconds
        job["cancellation_reason"] = reason

        self.history.append(job.copy())

        return job.copy()

    def get_summary(self):

        completed = [
            job for job in self.history
            if job["status"] == "Completed"
        ]

        cancelled = [
            job for job in self.history
            if job["status"] == "Cancelled"
        ]

        pickup_times = [
            job["pickup_time_seconds"]
            for job in completed
            if job["pickup_time_seconds"] is not None
        ]

        return {
            "assigned_trips": self.job_counter,

            "active_jobs": len(self.active_jobs),

            "heading_to_pickup": sum(
                job["status"] == "Heading to Pickup"
                for job in self.active_jobs.values()
            ),

            "waiting_vehicles": len(self.waiting_since),

            "completed_trips": len(completed),

            "cancelled_trips": len(cancelled),

            "passengers_transported": sum(
                job["passengers"] for job in completed
            ),

            "revenue_qar": round(
                sum(job["fare_qar"] for job in completed),
                2
            ),

            "average_pickup_time_seconds": (
                round(
                    sum(pickup_times) / len(pickup_times),
                    2
                )
                if pickup_times else None
            )
        }
