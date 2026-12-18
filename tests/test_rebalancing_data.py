import unittest

import numpy as np
import pandas as pd

from dashboard_modules.research_data import (
    ResearchDataError,
    REBALANCING_STRATEGIES,
    EXPECTED_ZONES,
    load_rebalancing_report,
    load_eligible_fleet_snapshot,
    load_fleet_zone_inventory,
    load_rebalancing_summary,
    load_rebalancing_hourly,
    load_rebalancing_zone_hour,
    load_rebalancing_zone_summary,
    _validate_coverage_balance,
    _validate_integer_counts,
    _validate_synthetic_flag,
)


class TestRebalancingData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.report = load_rebalancing_report()

        cls.snapshot = load_eligible_fleet_snapshot()

        cls.inventory = load_fleet_zone_inventory()

        cls.summary = load_rebalancing_summary()

        cls.hourly = load_rebalancing_hourly()

        cls.zone_hour = load_rebalancing_zone_hour()

        cls.zone_summary = load_rebalancing_zone_summary()

        cls.metrics = cls.summary.set_index("strategy")

    # ========================================================
    # REPORT VALIDATION
    # ========================================================

    def test_01_report_validation(self):

        self.assertEqual(
            self.report["validation_status"],
            "PASS"
        )

    def test_02_artifact_integrity(self):

        self.assertEqual(
            self.report["verified_artifact_count"],
            11
        )

    def test_03_research_flags(self):

        self.assertIs(
            self.report["synthetic_only"],
            True
        )

        for flag in (
            "actual_dispatch_performed",
            "operational_forecast_ready",
            "route_feasibility_validated",
            "test_models_refitted",
            "policies_tuned_on_test",
        ):

            self.assertIs(
                self.report[flag],
                False
            )

    # ========================================================
    # FLEET VALIDATION
    # ========================================================

    def test_04_fleet_size(self):

        self.assertEqual(
            len(self.snapshot),
            50
        )

    def test_05_unique_vehicle_ids(self):

        self.assertTrue(
            self.snapshot["vehicle_id"].is_unique
        )

    def test_06_eligible_vehicle_count(self):

        self.assertEqual(
            self.snapshot["eligible_for_planning"].sum(),
            12
        )

    def test_07_eligibility_rules(self):

        eligible = self.snapshot[
            self.snapshot["eligible_for_planning"]
        ]

        self.assertTrue(
            eligible["status"].eq("Available").all()
        )

        self.assertTrue(
            eligible["risk_level"].eq("Low").all()
        )

        self.assertTrue(
            eligible["odd_compliance"].eq("Compliant").all()
        )

    def test_08_zone_inventory(self):

        self.assertEqual(
            set(self.inventory["zone_name"]),
            EXPECTED_ZONES
        )

        self.assertEqual(
            self.inventory["total_vehicles"].sum(),
            50
        )

        self.assertEqual(
            self.inventory["eligible_vehicles"].sum(),
            12
        )

    # ========================================================
    # STRATEGY VALIDATION
    # ========================================================

    def test_09_strategy_count(self):

        self.assertEqual(
            set(self.summary["strategy"]),
            set(REBALANCING_STRATEGIES)
        )

        self.assertEqual(
            len(self.summary),
            4
        )

    def test_10_replay_duration(self):

        self.assertTrue(
            self.summary["hours"].eq(2516).all()
        )

    def test_11_common_synthetic_demand(self):

        self.assertTrue(
            self.summary["total_synthetic_demand"]
            .eq(89143).all()
        )

    def test_12_common_capacity(self):

        self.assertTrue(
            self.summary["total_potential_capacity"]
            .eq(60384).all()
        )

    def test_13_baseline_coverage(self):

        expected = {
            "static": 52.109532,
            "historical": 53.438857,
            "predictive": 53.460171,
            "constrained_predictive": 53.460171,
        }

        for strategy, coverage in expected.items():

            with self.subTest(strategy=strategy):

                self.assertAlmostEqual(
                    self.metrics.loc[
                        strategy,
                        "potential_coverage_pct"
                    ],
                    coverage,
                    places=5
                )

    def test_14_additional_potential_coverage(self):

        gain = (
            self.metrics.loc[
                "constrained_predictive",
                "total_potential_covered"
            ]
            - self.metrics.loc[
                "static",
                "total_potential_covered"
            ]
        )

        self.assertEqual(gain, 1204)

    def test_15_virtual_move_reduction(self):

        historical = self.metrics.loc[
            "historical",
            "total_virtual_reassignments"
        ]

        constrained = self.metrics.loc[
            "constrained_predictive",
            "total_virtual_reassignments"
        ]

        self.assertEqual(historical, 62)
        self.assertEqual(constrained, 14)

        reduction = (
            (historical - constrained)
            / historical * 100
        )

        self.assertAlmostEqual(
            reduction,
            77.4193548387,
            places=6
        )

    # ========================================================
    # HOURLY VALIDATION
    # ========================================================

    def test_16_hourly_shape(self):

        self.assertEqual(
            self.hourly.shape,
            (10064, 11)
        )

    def test_17_hourly_fleet_conservation(self):

        self.assertTrue(
            self.hourly["allocated_vehicles"]
            .eq(12).all()
        )

    def test_18_hourly_capacity_balance(self):

        self.assertTrue(
            (
                self.hourly["potential_covered"]
                + self.hourly["unused_capacity"]
                == self.hourly["potential_capacity"]
            ).all()
        )

    def test_19_hourly_demand_balance(self):

        self.assertTrue(
            (
                self.hourly["potential_covered"]
                + self.hourly["uncovered_requests"]
                == self.hourly["synthetic_demand"]
            ).all()
        )

    def test_20_constrained_move_limit(self):

        constrained = self.hourly[
            self.hourly["strategy"].eq(
                "constrained_predictive"
            )
        ]

        self.assertTrue(
            constrained["virtual_reassignments"]
            .le(2).all()
        )

    # ========================================================
    # ZONE-HOUR VALIDATION
    # ========================================================

    def test_21_zone_hour_shape(self):

        self.assertEqual(
            self.zone_hour.shape,
            (50320, 19)
        )

    def test_22_expected_missing_predictions(self):

        missing = self.zone_hour[
            "prediction_used"
        ].isna()

        static = self.zone_hour[
            "strategy"
        ].eq("static")

        self.assertEqual(
            missing.sum(),
            12580
        )

        self.assertTrue(
            missing.eq(static).all()
        )

    def test_23_zone_allocation_floor(self):

        self.assertTrue(
            (
                self.zone_hour["allocated_vehicles"]
                >= self.zone_hour["min_allocated_vehicles"]
            ).all()
        )

    def test_24_virtual_transfer_balance(self):

        grouped = self.zone_hour.groupby(
            ["strategy", "target_timestamp"]
        )[
            ["virtual_in", "virtual_out"]
        ].sum()

        self.assertTrue(
            grouped["virtual_in"]
            .eq(grouped["virtual_out"]).all()
        )

    def test_25_zone_hour_coverage(self):

        expected = np.minimum(
            self.zone_hour["synthetic_demand"],
            self.zone_hour["potential_capacity"]
        )

        np.testing.assert_array_equal(
            self.zone_hour["potential_covered"],
            expected
        )

    def test_26_zone_summary_shape(self):

        self.assertEqual(
            self.zone_summary.shape,
            (20, 10)
        )

    def test_27_zone_summary_consistency(self):

        totals = (
            self.zone_summary.groupby("strategy")[
                "total_potential_covered"
            ].sum()
            .sort_index()
        )

        expected = (
            self.metrics["total_potential_covered"]
            .sort_index()
        )

        np.testing.assert_array_equal(
            totals.to_numpy(),
            expected.to_numpy()
        )

    # ========================================================
    # NEGATIVE VALIDATION TESTS
    # ========================================================

    def test_28_reject_invalid_demand_balance(self):

        corrupted = self.hourly.head(1).copy()

        corrupted["uncovered_requests"] += 1

        with self.assertRaises(ResearchDataError):

            _validate_coverage_balance(corrupted)

    def test_29_reject_negative_counts(self):

        corrupted = pd.DataFrame({
            "allocated_vehicles": [-1]
        })

        with self.assertRaises(ResearchDataError):

            _validate_integer_counts(
                corrupted,
                ["allocated_vehicles"],
                "Test"
            )

    def test_30_reject_fractional_vehicle_counts(self):

        corrupted = pd.DataFrame({
            "allocated_vehicles": [2.5]
        })

        with self.assertRaises(ResearchDataError):

            _validate_integer_counts(
                corrupted,
                ["allocated_vehicles"],
                "Test"
            )

    def test_31_reject_invalid_synthetic_flag(self):

        corrupted = pd.DataFrame({
            "synthetic_only": [True, False]
        })

        with self.assertRaises(ResearchDataError):

            _validate_synthetic_flag(corrupted)

    def test_32_reject_nonfinite_counts(self):

        corrupted = pd.DataFrame({
            "allocated_vehicles": [np.inf]
        })

        with self.assertRaises(ResearchDataError):

            _validate_integer_counts(
                corrupted,
                ["allocated_vehicles"],
                "Test"
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)