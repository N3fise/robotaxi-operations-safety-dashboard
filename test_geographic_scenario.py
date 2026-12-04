import unittest

from simulation_engine import SimulationEngine
from geofence_engine import geographic_assessment


class GeographicScenarioTests(unittest.TestCase):

    def setUp(self):

        self.engine = SimulationEngine()

        fleet = self.engine.get_snapshot()

        self.vehicle_id = fleet.loc[
            fleet["status"] == "In Service",
            "vehicle_id"
        ].iloc[0]

    def get_vehicle(self):

        fleet = self.engine.get_snapshot()

        return fleet.loc[
            fleet["vehicle_id"] == self.vehicle_id
        ].iloc[0]

    def apply_violation(self):

        self.engine.apply_scenario(
            "Geographic ODD Violation",
            self.vehicle_id
        )

    def test_initial_position(self):

        v = self.get_vehicle()

        self.assertEqual(
            geographic_assessment(
                v["zone"],
                v["latitude"],
                v["longitude"]
            ),
            "Inside"
        )

    def test_geographic_violation(self):

        self.apply_violation()

        v = self.get_vehicle()

        self.assertEqual(
            geographic_assessment(
                v["zone"],
                v["latitude"],
                v["longitude"]
            ),
            "Outside"
        )

        self.assertEqual(
            v["odd_assessment"],
            "Violation"
        )

        self.assertEqual(v["risk_level"], "High")

        self.assertIn(
            "Geographic ODD Violation",
            v["risk_reasons"]
        )

    def test_safety_stop(self):

        self.apply_violation()

        v = self.get_vehicle()

        self.assertEqual(
            v["status"],
            "Out of Service"
        )

        self.assertEqual(v["speed_kmh"], 0)
        self.assertEqual(v["route_id"], "")
        self.assertEqual(v["passenger_count"], 0)

    def test_violation_persists(self):

        self.apply_violation()

        before = self.get_vehicle()

        self.engine.start()

        for _ in range(10):
            self.engine.step()

        after = self.get_vehicle()

        self.assertEqual(
            before["latitude"],
            after["latitude"]
        )

        self.assertEqual(
            before["longitude"],
            after["longitude"]
        )

        self.assertEqual(
            after["odd_assessment"],
            "Violation"
        )

    def test_event_history(self):

        self.apply_violation()

        history = self.engine.get_event_history()

        event = history.iloc[-1]

        self.assertEqual(
            event["vehicle_id"],
            self.vehicle_id
        )

        self.assertEqual(
            event["geographic_odd"],
            "Outside"
        )

        self.assertEqual(
            event["scenario"],
            "Geographic ODD Violation"
        )

    def test_reset_restores_compliance(self):

        self.apply_violation()

        self.engine.reset()

        v = self.get_vehicle()

        self.assertEqual(
            geographic_assessment(
                v["zone"],
                v["latitude"],
                v["longitude"]
            ),
            "Inside"
        )

        self.assertEqual(
            v["odd_assessment"],
            "Compliant"
        )

        self.assertTrue(
            self.engine.get_event_history().empty
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)