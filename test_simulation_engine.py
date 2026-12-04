
import unittest
import hashlib

import pandas as pd

from simulation_engine import (
    SimulationEngine,
    FLEET_PATH,
    UPDATE_INTERVAL
)


class TestSimulationEngine(unittest.TestCase):

    def setUp(self):

        self.engine = SimulationEngine(seed=42)
        self.vehicle_id = "KARWA-001"

    def get_vehicle(self, vehicle_id=None):

        vehicle_id = vehicle_id or self.vehicle_id

        fleet = self.engine.get_snapshot()

        return fleet[
            fleet["vehicle_id"] == vehicle_id
        ].iloc[0]

    # 1. Initial fleet

    def test_01_initial_fleet(self):

        summary = self.engine.get_summary()

        self.assertEqual(summary["total_vehicles"], 50)
        self.assertEqual(summary["in_service"], 26)
        self.assertEqual(summary["available"], 12)
        self.assertEqual(summary["charging"], 6)
        self.assertEqual(summary["high_risk"], 2)
        self.assertEqual(summary["odd_violations"], 0)

    # 2. Normal operation

    def test_02_normal_operation(self):

        self.engine.start()
        self.engine.step()

        vehicle = self.get_vehicle()

        self.assertEqual(vehicle["risk_level"], "Low")
        self.assertEqual(vehicle["odd_assessment"], "Compliant")

    # 3. Low battery

    def test_03_low_battery(self):

        self.engine.apply_scenario(
            "Low Battery",
            self.vehicle_id
        )

        vehicle = self.get_vehicle()

        self.assertEqual(vehicle["battery_level"], 15)
        self.assertEqual(vehicle["risk_level"], "Medium")
        self.assertIn("Low Battery", vehicle["risk_reasons"])

    # 4. Speed violation

    def test_04_speed_violation(self):

        self.engine.apply_scenario(
            "Speed Violation",
            self.vehicle_id
        )

        vehicle = self.get_vehicle()

        self.assertGreater(
            vehicle["speed_kmh"],
            vehicle["max_speed_kmh"]
        )

        self.assertEqual(vehicle["risk_level"], "High")
        self.assertEqual(vehicle["odd_assessment"], "Violation")

    # 5. Adverse weather

    def test_05_adverse_weather(self):

        self.engine.apply_scenario(
            "Adverse Weather",
            self.vehicle_id
        )

        vehicle = self.get_vehicle()

        self.assertEqual(vehicle["weather_condition"], "Heavy Rain")
        self.assertEqual(vehicle["risk_level"], "High")
        self.assertEqual(vehicle["odd_assessment"], "Violation")

    # 6. Technical fault

    def test_06_technical_fault(self):

        self.engine.apply_scenario(
            "Technical Fault",
            self.vehicle_id
        )

        vehicle = self.get_vehicle()

        self.assertEqual(vehicle["status"], "Out of Service")
        self.assertEqual(vehicle["speed_kmh"], 0)
        self.assertEqual(vehicle["risk_level"], "High")
        self.assertEqual(vehicle["odd_assessment"], "Compliant")

    # 7. Road type violation

    def test_07_road_type_violation(self):

        self.engine.apply_scenario(
            "Road Type Violation",
            self.vehicle_id
        )

        vehicle = self.get_vehicle()

        self.assertEqual(vehicle["road_type"], "Highway")
        self.assertEqual(vehicle["risk_level"], "High")
        self.assertEqual(vehicle["odd_assessment"], "Violation")

    # 8. Start simulation

    def test_08_start(self):

        self.engine.start()

        self.assertTrue(self.engine.running)

    # 9. Pause simulation

    def test_09_pause(self):

        self.engine.start()
        self.engine.step()
        self.engine.pause()

        before = self.engine.get_snapshot()
        tick_before = self.engine.tick

        self.engine.step()

        after = self.engine.get_snapshot()

        self.assertFalse(self.engine.running)
        self.assertEqual(self.engine.tick, tick_before)

        pd.testing.assert_frame_equal(before, after)

    # 10. Simulation clock

    def test_10_simulation_clock(self):

        self.engine.start()

        for _ in range(3):
            self.engine.step()

        self.assertEqual(self.engine.tick, 3)

        self.assertEqual(
            self.engine.elapsed_seconds,
            3 * UPDATE_INTERVAL
        )

    # 11. Reset simulation

    def test_11_reset(self):

        initial = self.engine.get_snapshot()

        self.engine.start()

        self.engine.apply_scenario(
            "Speed Violation",
            self.vehicle_id
        )

        self.engine.step()
        self.engine.reset()

        pd.testing.assert_frame_equal(
            initial,
            self.engine.get_snapshot()
        )

        self.assertEqual(self.engine.tick, 0)
        self.assertEqual(self.engine.elapsed_seconds, 0)
        self.assertFalse(self.engine.running)
        self.assertTrue(self.engine.get_event_history().empty)

    # 12. Battery consumption

    def test_12_battery_consumption(self):

        before = self.get_vehicle()["battery_level"]

        self.engine.start()
        self.engine.step()

        after = self.get_vehicle()["battery_level"]

        self.assertLess(after, before)

    # 13. Charging behavior

    def test_13_charging_behavior(self):

        fleet = self.engine.get_snapshot()

        charging_id = fleet[
            fleet["status"] == "Charging"
        ].iloc[0]["vehicle_id"]

        before = self.get_vehicle(
            charging_id
        )["battery_level"]

        self.engine.start()
        self.engine.step()

        after = self.get_vehicle(
            charging_id
        )["battery_level"]

        self.assertGreater(after, before)

    # 14. Battery boundaries

    def test_14_battery_boundaries(self):

        self.engine.start()

        for _ in range(10):
            self.engine.step()

        battery = self.engine.get_snapshot()["battery_level"]

        self.assertTrue(battery.between(0, 100).all())

    # 15. Vehicle movement

    def test_15_vehicle_movement(self):

        before = self.get_vehicle()

        self.engine.start()
        self.engine.step()

        after = self.get_vehicle()

        self.assertNotEqual(
            (before["latitude"], before["longitude"]),
            (after["latitude"], after["longitude"])
        )

        self.assertGreater(
            after["distance_km"],
            before["distance_km"]
        )

    # 16. Alert generation

    def test_16_alert_generation(self):

        self.engine.apply_scenario(
            "Speed Violation",
            self.vehicle_id
        )

        alerts = self.engine.get_alerts()

        self.assertIn(
            self.vehicle_id,
            alerts["vehicle_id"].tolist()
        )

    # 17. Event history

    def test_17_event_history(self):

        self.engine.apply_scenario(
            "Adverse Weather",
            self.vehicle_id
        )

        events = self.engine.get_event_history()

        self.assertEqual(len(events), 1)

        self.assertEqual(
            events.iloc[0]["scenario"],
            "Adverse Weather"
        )

        self.assertEqual(
            events.iloc[0]["vehicle_id"],
            self.vehicle_id
        )

    # 18. Invalid scenario

    def test_18_invalid_scenario(self):

        with self.assertRaises(ValueError):

            self.engine.apply_scenario(
                "Invalid Scenario",
                self.vehicle_id
            )

    # 19. Invalid vehicle

    def test_19_invalid_vehicle(self):

        with self.assertRaises(ValueError):

            self.engine.apply_scenario(
                "Low Battery",
                "INVALID-VEHICLE"
            )

    # 20. Reproducibility

    def test_20_reproducibility(self):

        second_engine = SimulationEngine(seed=42)

        self.engine.start()
        second_engine.start()

        for _ in range(5):

            self.engine.step()
            second_engine.step()

        pd.testing.assert_frame_equal(
            self.engine.get_snapshot(),
            second_engine.get_snapshot()
        )

    # 21. Original CSV integrity

    def test_21_original_csv_integrity(self):

        before = hashlib.sha256(
            FLEET_PATH.read_bytes()
        ).hexdigest()

        self.engine.start()

        self.engine.apply_scenario(
            "Speed Violation",
            self.vehicle_id
        )

        self.engine.step()
        self.engine.reset()

        after = hashlib.sha256(
            FLEET_PATH.read_bytes()
        ).hexdigest()

        self.assertEqual(before, after)

    # 22. Snapshot isolation

    def test_22_snapshot_isolation(self):

        snapshot = self.engine.get_snapshot()

        snapshot.loc[
            snapshot["vehicle_id"] == self.vehicle_id,
            "battery_level"
        ] = 0

        vehicle = self.get_vehicle()

        self.assertGreater(vehicle["battery_level"], 0)


if __name__ == "__main__":

    unittest.main(verbosity=2)
