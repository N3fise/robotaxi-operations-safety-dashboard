
import unittest

from dispatch_engine import (
    DispatchEngine,
    MIN_DISPATCH_BATTERY,
    DISPATCH_WAIT_SECONDS
)

from route_engine import haversine_distance


class TestDispatchEngine(unittest.TestCase):

    def setUp(self):

        self.engine = DispatchEngine()

        route = self.engine.service_routes["WB-001"]

        self.vehicle = {
            "vehicle_id": "KARWA-001",
            "zone": "West Bay",
            "status": "Available",
            "battery_level": 80.0,
            "risk_level": "Low",
            "odd_assessment": "Compliant",
            "incident_status": "None",
            "route_id": "WB-001",
            "route_progress_pct": 100.0,
            "latitude": route["destination"][0],
            "longitude": route["destination"][1]
        }

    def assign_vehicle(self):

        self.engine.register_arrival(
            "KARWA-001", 0
        )

        return self.engine.create_assignment(
            self.vehicle,
            DISPATCH_WAIT_SECONDS
        )

    def test_01_route_counts(self):

        self.assertEqual(
            len(self.engine.service_routes), 20
        )

        self.assertEqual(
            len(self.engine.pickup_routes), 20
        )

        self.assertEqual(
            len(self.engine.connections), 20
        )

    def test_02_eligible_vehicle(self):

        self.assertTrue(
            self.engine.is_eligible(self.vehicle)
        )

    def test_03_low_battery_rejection(self):

        self.vehicle["battery_level"] = (
            MIN_DISPATCH_BATTERY - 1
        )

        self.assertFalse(
            self.engine.is_eligible(self.vehicle)
        )

    def test_04_battery_boundary(self):

        self.vehicle["battery_level"] = (
            MIN_DISPATCH_BATTERY
        )

        self.assertTrue(
            self.engine.is_eligible(self.vehicle)
        )

    def test_05_high_risk_rejection(self):

        self.vehicle["risk_level"] = "High"

        self.assertFalse(
            self.engine.is_eligible(self.vehicle)
        )

    def test_06_odd_violation_rejection(self):

        self.vehicle["odd_assessment"] = "Violation"

        self.assertFalse(
            self.engine.is_eligible(self.vehicle)
        )

    def test_07_unknown_odd_rejection(self):

        self.vehicle["odd_assessment"] = "Unknown"

        self.assertFalse(
            self.engine.is_eligible(self.vehicle)
        )

    def test_08_technical_fault_rejection(self):

        self.vehicle["incident_status"] = (
            "Technical Fault"
        )

        self.assertFalse(
            self.engine.is_eligible(self.vehicle)
        )

    def test_09_unavailable_vehicle(self):

        for status in [
            "In Service",
            "Charging",
            "Maintenance",
            "Out of Service"
        ]:

            with self.subTest(status=status):

                self.vehicle["status"] = status

                self.assertFalse(
                    self.engine.is_eligible(self.vehicle)
                )

    def test_10_waiting_period(self):

        self.engine.register_arrival(
            "KARWA-001", 0
        )

        job = self.engine.create_assignment(
            self.vehicle,
            DISPATCH_WAIT_SECONDS - 1
        )

        self.assertIsNone(job)

    def test_11_successful_assignment(self):

        job = self.assign_vehicle()

        self.assertIsNotNone(job)

        self.assertEqual(
            job["status"], "Heading to Pickup"
        )

        self.assertEqual(
            job["pickup_route_id"],
            "PU-WB-001-WB-002"
        )

        self.assertEqual(
            job["service_route_id"], "WB-002"
        )

    def test_12_duplicate_assignment(self):

        self.assign_vehicle()

        duplicate = self.engine.create_assignment(
            self.vehicle, 30
        )

        self.assertIsNone(duplicate)

        self.assertEqual(
            len(self.engine.active_jobs), 1
        )

    def test_13_wrong_position_rejection(self):

        self.vehicle["latitude"] += 0.01

        job = self.assign_vehicle()

        self.assertIsNone(job)

    def test_14_incomplete_route_rejection(self):

        self.vehicle["route_progress_pct"] = 90.0

        job = self.assign_vehicle()

        self.assertIsNone(job)

    def test_15_zone_consistency(self):

        self.vehicle["zone"] = "Lusail"

        job = self.assign_vehicle()

        self.assertIsNone(job)

    def test_16_route_continuity(self):

        for connection in (
            self.engine.pickup_routes.values()
        ):

            previous = self.engine.service_routes[
                connection["from_route_id"]
            ]

            following = self.engine.service_routes[
                connection["to_route_id"]
            ]

            start_gap = haversine_distance(
                previous["destination"],
                connection["start"]
            )

            end_gap = haversine_distance(
                connection["destination"],
                following["start"]
            )

            self.assertLessEqual(start_gap, 2.0)
            self.assertLessEqual(end_gap, 2.0)

    def test_17_pickup_completion(self):

        self.assign_vehicle()

        job = self.engine.start_service(
            "KARWA-001",
            DISPATCH_WAIT_SECONDS + 60,
            passengers=2
        )

        self.assertEqual(
            job["status"], "In Service"
        )

        self.assertEqual(
            job["passengers"], 2
        )

        self.assertEqual(
            job["pickup_time_seconds"], 60
        )

    def test_18_trip_completion(self):

        self.assign_vehicle()

        self.engine.start_service(
            "KARWA-001", 75, passengers=3
        )

        job = self.engine.complete_trip(
            "KARWA-001", 180
        )

        self.assertEqual(
            job["status"], "Completed"
        )

        self.assertGreater(
            job["fare_qar"], 0
        )

        self.assertEqual(
            len(self.engine.active_jobs), 0
        )

        self.assertEqual(
            len(self.engine.history), 1
        )

    def test_19_fare_calculation(self):

        self.assertEqual(
            self.engine.calculate_fare(2.5),
            15.0
        )

        self.assertEqual(
            self.engine.calculate_fare(0),
            10.0
        )

    def test_20_trip_cancellation(self):

        self.assign_vehicle()

        job = self.engine.cancel_job(
            "KARWA-001",
            30,
            "Technical Fault"
        )

        self.assertEqual(
            job["status"], "Cancelled"
        )

        self.assertEqual(
            len(self.engine.active_jobs), 0
        )

        self.assertEqual(
            self.engine.get_summary()[
                "cancelled_trips"
            ],
            1
        )

    def test_21_kpi_calculation(self):

        self.assign_vehicle()

        self.engine.start_service(
            "KARWA-001", 75, passengers=3
        )

        job = self.engine.complete_trip(
            "KARWA-001", 180
        )

        summary = self.engine.get_summary()

        self.assertEqual(
            summary["assigned_trips"], 1
        )

        self.assertEqual(
            summary["completed_trips"], 1
        )

        self.assertEqual(
            summary["passengers_transported"], 3
        )

        self.assertEqual(
            summary["revenue_qar"],
            job["fare_qar"]
        )

        self.assertEqual(
            summary["average_pickup_time_seconds"],
            60
        )

    def test_22_reset(self):

        self.assign_vehicle()

        self.engine.reset()

        self.assertEqual(
            len(self.engine.active_jobs), 0
        )

        self.assertEqual(
            len(self.engine.history), 0
        )

        self.assertEqual(
            len(self.engine.waiting_since), 0
        )

        self.assertEqual(
            self.engine.job_counter, 0
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
