import unittest
import pandas as pd

from simulation_engine import SimulationEngine

from geographic_metrics import (
    calculate_geographic_metrics,
    calculate_zone_metrics
)


class TestGeographicMetrics(unittest.TestCase):

    def setUp(self):

        self.engine = SimulationEngine()
        self.fleet = self.engine.get_snapshot()

        self.vehicle_id = self.fleet.loc[
            self.fleet["status"] == "In Service",
            "vehicle_id"
        ].iloc[0]

    def apply_violation(self):

        self.engine.apply_scenario(
            "Geographic ODD Violation",
            self.vehicle_id
        )

        return self.engine.get_snapshot()

    def test_01_initial_fleet_count(self):

        metrics = calculate_geographic_metrics(
            self.fleet
        )

        self.assertEqual(
            metrics["total_vehicles"], 50
        )

    def test_02_initial_compliance(self):

        metrics = calculate_geographic_metrics(
            self.fleet
        )

        self.assertEqual(metrics["inside"], 50)
        self.assertEqual(metrics["outside"], 0)
        self.assertEqual(metrics["unknown"], 0)
        self.assertAlmostEqual(
            metrics["compliance_rate"], 100.0
        )

    def test_03_geographic_violation(self):

        fleet = self.apply_violation()

        metrics = calculate_geographic_metrics(
            fleet
        )

        self.assertEqual(metrics["inside"], 49)
        self.assertEqual(metrics["outside"], 1)
        self.assertAlmostEqual(
            metrics["compliance_rate"], 98.0
        )

    def test_04_assessment_coverage(self):

        fleet = self.apply_violation()

        metrics = calculate_geographic_metrics(
            fleet
        )

        self.assertAlmostEqual(
            metrics["coverage_rate"], 100.0
        )

    def test_05_unknown_location(self):

        fleet = self.fleet.copy(deep=True)

        idx = fleet.index[0]

        fleet.at[idx, "latitude"] = float("nan")
        fleet.at[idx, "longitude"] = float("nan")

        metrics = calculate_geographic_metrics(
            fleet
        )

        self.assertEqual(metrics["inside"], 49)
        self.assertEqual(metrics["outside"], 0)
        self.assertEqual(metrics["unknown"], 1)

        self.assertAlmostEqual(
            metrics["coverage_rate"], 98.0
        )

        self.assertAlmostEqual(
            metrics["compliance_rate"], 98.0
        )

    def test_06_zone_count(self):

        zones = calculate_zone_metrics(
            self.fleet
        )

        self.assertEqual(len(zones), 5)

        self.assertEqual(
            zones["Total Vehicles"].sum(), 50
        )

    def test_07_zone_violation(self):

        fleet = self.apply_violation()

        zones = calculate_zone_metrics(fleet)

        self.assertEqual(
            zones["Outside ODD"].sum(), 1
        )

        self.assertEqual(
            zones["Inside ODD"].sum(), 49
        )

        affected_zone = fleet.loc[
            fleet["vehicle_id"] == self.vehicle_id,
            "zone"
        ].iloc[0]

        zone = zones.loc[
            zones["Operating Zone"] == affected_zone
        ].iloc[0]

        self.assertEqual(zone["Outside ODD"], 1)

        expected = (
            zone["Inside ODD"]
            / zone["Total Vehicles"]
            * 100
        )

        self.assertAlmostEqual(
            zone["Compliance (%)"],
            round(expected, 2)
        )

    def test_08_count_consistency(self):

        fleet = self.apply_violation()

        metrics = calculate_geographic_metrics(
            fleet
        )

        total = (
            metrics["inside"]
            + metrics["outside"]
            + metrics["unknown"]
        )

        self.assertEqual(
            total,
            metrics["total_vehicles"]
        )

    def test_09_original_fleet_integrity(self):

        original = self.fleet.copy(deep=True)

        calculate_geographic_metrics(self.fleet)

        pd.testing.assert_frame_equal(
            original,
            self.fleet
        )

    def test_10_reset_compliance(self):

        self.apply_violation()
        self.engine.reset()

        metrics = calculate_geographic_metrics(
            self.engine.get_snapshot()
        )

        self.assertEqual(metrics["outside"], 0)
        self.assertEqual(metrics["unknown"], 0)

        self.assertAlmostEqual(
            metrics["compliance_rate"], 100.0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)