"""Unit tests for synthetic fleet sensitivity analysis."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from qatar_forecasting.sensitivity_scenarios import (
    Scenario,
    generate_scenarios,
    validate_scenarios,
)

from qatar_forecasting.sensitivity_analysis import (
    scale_fleet,
    scale_demand,
    apply_forecast_noise,
    prepare_scenario,
    run_scenario,
)


class TestSensitivityAnalysis(unittest.TestCase):

    def setUp(self):

        self.initial = np.array(
            [2, 3, 2, 2, 3],
            dtype=int,
        )

        self.zones = [
            "Education City",
            "Lusail",
            "Msheireb",
            "The Pearl",
            "West Bay",
        ]

        rows = []

        for hour in pd.date_range(
            "2025-01-01",
            periods=3,
            freq="h",
        ):

            for index, zone in enumerate(self.zones):

                rows.append({
                    "origin_timestamp": (
                        hour - pd.Timedelta(hours=1)
                    ),
                    "target_timestamp": hour,
                    "zone_id": index + 1,
                    "zone_name": zone,
                    "target_demand": 10 + index,
                    "catboost_forecast": 9.0 + index,
                    "historical_forecast": 8.0 + index,
                })

        self.replay = pd.DataFrame(rows)

        self.baseline = Scenario(
            scenario_id="baseline",
            experiment="baseline",
        )

    def test_scenario_count(self):

        scenarios = generate_scenarios()

        self.assertEqual(len(scenarios), 93)

    def test_unique_scenario_ids(self):

        scenarios = generate_scenarios()

        ids = [s.scenario_id for s in scenarios]

        self.assertEqual(len(ids), len(set(ids)))

    def test_invalid_scenario(self):

        invalid = replace(
            self.baseline,
            fleet_size=0,
        )

        with self.assertRaises(ValueError):
            validate_scenarios([invalid])

    def test_baseline_fleet_unchanged(self):

        result = scale_fleet(self.initial, 12)

        np.testing.assert_array_equal(
            result,
            self.initial,
        )

    def test_fleet_conservation(self):

        for size in (6, 9, 12, 15, 18, 24):

            with self.subTest(size=size):

                result = scale_fleet(
                    self.initial,
                    size,
                )

                self.assertEqual(result.sum(), size)

                self.assertTrue(
                    np.all(result >= 0)
                )

    def test_zero_supply_zone(self):

        initial = np.array([0, 3, 2, 2, 3])

        result = scale_fleet(initial, 24)

        self.assertEqual(result[0], 0)

    def test_invalid_fleet_size(self):

        with self.assertRaises(ValueError):

            scale_fleet(self.initial, 0)

    def test_demand_baseline(self):

        result = scale_demand(self.replay, 1.0)

        pd.testing.assert_frame_equal(
            result,
            self.replay,
            check_dtype=False,
        )

    def test_demand_scaling(self):

        result = scale_demand(self.replay, 2.0)

        np.testing.assert_array_equal(
            result["target_demand"],
            self.replay["target_demand"] * 2,
        )

        np.testing.assert_allclose(
            result["catboost_forecast"],
            self.replay["catboost_forecast"] * 2,
        )

        np.testing.assert_allclose(
            result["historical_forecast"],
            self.replay["historical_forecast"] * 2,
        )

    def test_zero_noise(self):

        result = apply_forecast_noise(
            self.replay,
            0.0,
            42,
        )

        pd.testing.assert_frame_equal(
            result,
            self.replay,
        )

    def test_noise_reproducibility(self):

        first = apply_forecast_noise(
            self.replay,
            0.2,
            42,
        )

        second = apply_forecast_noise(
            self.replay,
            0.2,
            42,
        )

        pd.testing.assert_frame_equal(
            first,
            second,
        )

    def test_noise_different_seeds(self):

        first = apply_forecast_noise(
            self.replay,
            0.2,
            42,
        )

        second = apply_forecast_noise(
            self.replay,
            0.2,
            43,
        )

        self.assertFalse(
            first["catboost_forecast"].equals(
                second["catboost_forecast"]
            )
        )

    def test_noise_preserves_actual_demand(self):

        result = apply_forecast_noise(
            self.replay,
            0.3,
            42,
        )

        pd.testing.assert_series_equal(
            result["target_demand"],
            self.replay["target_demand"],
        )

    def test_noise_preserves_historical_forecast(self):

        result = apply_forecast_noise(
            self.replay,
            0.3,
            42,
        )

        pd.testing.assert_series_equal(
            result["historical_forecast"],
            self.replay["historical_forecast"],
        )

    def test_noise_non_negative(self):

        result = apply_forecast_noise(
            self.replay,
            0.3,
            42,
        )

        self.assertTrue(
            result["catboost_forecast"].ge(0).all()
        )

    def test_original_data_unchanged(self):

        original_replay = self.replay.copy(deep=True)

        original_initial = self.initial.copy()

        scenario = replace(
            self.baseline,
            fleet_size=24,
            demand_multiplier=1.5,
            forecast_noise=0.2,
        )

        prepare_scenario(
            self.replay,
            self.initial,
            scenario,
        )

        pd.testing.assert_frame_equal(
            self.replay,
            original_replay,
        )

        np.testing.assert_array_equal(
            self.initial,
            original_initial,
        )

    def test_four_strategies(self):

        result = run_scenario(
            self.replay,
            self.zones,
            self.initial,
            self.baseline,
        )

        self.assertEqual(len(result), 4)

        self.assertEqual(
            set(result["strategy"]),
            {
                "static",
                "historical",
                "predictive",
                "constrained_predictive",
            },
        )

    def test_zero_move_limit(self):

        scenario = replace(
            self.baseline,
            max_moves=0,
        )

        result = run_scenario(
            self.replay,
            self.zones,
            self.initial,
            scenario,
        )

        constrained = result.loc[
            result["strategy"].eq(
                "constrained_predictive"
            )
        ].iloc[0]

        static = result.loc[
            result["strategy"].eq("static")
        ].iloc[0]

        self.assertEqual(
            constrained["total_virtual_reassignments"],
            0,
        )

        self.assertEqual(
            constrained["total_potential_covered"],
            static["total_potential_covered"],
        )

    def test_demand_conservation(self):

        result = run_scenario(
            self.replay,
            self.zones,
            self.initial,
            self.baseline,
        )

        self.assertTrue(
            (
                result["total_potential_covered"]
                + result["total_uncovered_requests"]
                == result["total_synthetic_demand"]
            ).all()
        )

    def test_coverage_bounds(self):

        result = run_scenario(
            self.replay,
            self.zones,
            self.initial,
            self.baseline,
        )

        self.assertTrue(
            result["potential_coverage_pct"]
            .between(0, 100)
            .all()
        )

    def test_synthetic_only_flags(self):

        result = run_scenario(
            self.replay,
            self.zones,
            self.initial,
            self.baseline,
        )

        self.assertTrue(
            result["synthetic_only"].all()
        )

        self.assertFalse(
            result["actual_dispatch_performed"].any()
        )

        self.assertFalse(
            result["operational_forecast_ready"].any()
        )


if __name__ == "__main__":
    unittest.main()