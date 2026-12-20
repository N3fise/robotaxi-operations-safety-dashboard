# Robotaxi Fleet Sensitivity Analysis

## Mowasalat — Research Demonstration

> Synthetic research simulation only. Not validated for operational deployment.

## 1. Executive Summary

- Scenarios: 93
- Strategy evaluations: 372
- Hours per scenario: 2516
- Baseline eligible vehicles: 12

## 2. Experimental Methodology

Frozen CatBoost and Historical Mean forecasts were evaluated using four fleet allocation strategies.

Fleet size, demand pressure, vehicle capacity, virtual move constraints and forecast noise were varied under hypothetical conditions.

No models were refitted and no policies were tuned using held-out results.

## 3. Baseline Performance

| strategy | potential_coverage_pct |
| --- | --- |
| static | 52.1095 |
| historical | 53.4389 |
| predictive | 53.4602 |
| constrained_predictive | 53.4602 |

- Constrained Predictive gain versus Static: 1.3506 pp

- Additional potentially covered requests: 1204

- Historical virtual moves: 62

- Constrained Predictive virtual moves: 14

## 4. Fleet Size Sensitivity

| fleet_size | constrained_predictive | historical | predictive | static | gain_vs_static_pp |
| --- | --- | --- | --- | --- | --- |
| 6 | 30.0742 | 30.1067 | 30.0742 | 29.4762 | 0.5979 |
| 9 | 42.3858 | 42.3241 | 42.3813 | 41.8586 | 0.5272 |
| 12 | 53.4602 | 53.4389 | 53.4602 | 52.1095 | 1.3506 |
| 15 | 62.3459 | 62.2606 | 62.3515 | 59.0770 | 3.2689 |
| 18 | 70.1424 | 70.1008 | 70.1435 | 67.5308 | 2.6115 |
| 24 | 81.4455 | 81.3457 | 81.4298 | 78.5244 | 2.9211 |

## 5. Demand Pressure Analysis

| demand_multiplier | constrained_predictive | historical | predictive | static | gain_vs_static_pp |
| --- | --- | --- | --- | --- | --- |
| 0.8000 | 62.5892 | 62.5458 | 62.5906 | 60.8251 | 1.7641 |
| 1.0000 | 53.4602 | 53.4389 | 53.4602 | 52.1095 | 1.3506 |
| 1.2000 | 46.3147 | 46.3016 | 46.3147 | 45.3756 | 0.9391 |
| 1.5000 | 38.2639 | 38.2902 | 38.2639 | 37.6894 | 0.5745 |
| 2.0000 | 30.2492 | 30.2054 | 30.2492 | 29.8375 | 0.4117 |

## 6. Vehicle Capacity Sensitivity

| capacity | constrained_predictive | historical | predictive | static | gain_vs_static_pp |
| --- | --- | --- | --- | --- | --- |
| 1 | 30.2492 | 30.2054 | 30.2492 | 29.8375 | 0.4117 |
| 2 | 53.4602 | 53.4389 | 53.4602 | 52.1095 | 1.3506 |
| 3 | 70.0997 | 70.0728 | 70.0997 | 67.8763 | 2.2234 |
| 4 | 81.3928 | 81.3749 | 81.3928 | 78.5244 | 2.8684 |

## 7. Rebalancing Constraints

| max_moves | potential_coverage_pct | total_virtual_reassignments |
| --- | --- | --- |
| 0 | 52.1095 | 0 |
| 1 | 53.4602 | 14 |
| 2 | 53.4602 | 14 |
| 3 | 53.4602 | 14 |
| 4 | 53.4602 | 14 |
| 6 | 53.4602 | 14 |

Minimum tested move limit matching maximum observed coverage: 1

Descriptive held-out sensitivity finding. Not an operational parameter recommendation.

## 8. Forecast Robustness

| forecast_noise | strategy | count | mean | std | min | max |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | constrained_predictive | 1 | 53.4602 | N/A | 53.4602 | 53.4602 |
| 0.0000 | historical | 1 | 53.4389 | N/A | 53.4389 | 53.4389 |
| 0.0000 | predictive | 1 | 53.4602 | N/A | 53.4602 | 53.4602 |
| 0.0000 | static | 1 | 52.1095 | N/A | 52.1095 | 52.1095 |
| 0.0500 | constrained_predictive | 10 | 53.4403 | 0.0110 | 53.4220 | 53.4579 |
| 0.0500 | historical | 10 | 53.4389 | 0.0000 | 53.4389 | 53.4389 |
| 0.0500 | predictive | 10 | 53.4473 | 0.0071 | 53.4344 | 53.4579 |
| 0.0500 | static | 10 | 52.1095 | 0.0000 | 52.1095 | 52.1095 |
| 0.1000 | constrained_predictive | 10 | 53.3397 | 0.0221 | 53.2953 | 53.3693 |
| 0.1000 | historical | 10 | 53.4389 | 0.0000 | 53.4389 | 53.4389 |
| 0.1000 | predictive | 10 | 53.3829 | 0.0253 | 53.3345 | 53.4265 |
| 0.1000 | static | 10 | 52.1095 | 0.0000 | 52.1095 | 52.1095 |
| 0.2000 | constrained_predictive | 10 | 52.8725 | 0.0316 | 52.7994 | 52.9150 |
| 0.2000 | historical | 10 | 53.4389 | 0.0000 | 53.4389 | 53.4389 |
| 0.2000 | predictive | 10 | 52.9903 | 0.0386 | 52.9318 | 53.0619 |
| 0.2000 | static | 10 | 52.1095 | 0.0000 | 52.1095 | 52.1095 |
| 0.3000 | constrained_predictive | 10 | 52.2675 | 0.0833 | 52.1432 | 52.3653 |
| 0.3000 | historical | 10 | 53.4389 | 0.0000 | 53.4389 | 53.4389 |
| 0.3000 | predictive | 10 | 52.4036 | 0.0594 | 52.2565 | 52.4685 |
| 0.3000 | static | 10 | 52.1095 | 0.0000 | 52.1095 | 52.1095 |

First tested noise level where Historical exceeds both predictive strategies: 0.1

Observed crossover under synthetic noise. Not a validated forecast confidence threshold.

## 9. Fleet and Demand Interaction

- Interaction scenarios: 30

- Positive gain scenarios: 30

- Negative gain scenarios: 0

- Equal coverage scenarios: 0

| fleet_size | demand_multiplier | constrained_predictive | historical | predictive | static | gain_vs_static_pp |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 0.8000 | 36.9855 | 37.0611 | 36.9855 | 36.0496 | 0.9359 |
| 6 | 1.0000 | 30.0742 | 30.1067 | 30.0742 | 29.4762 | 0.5979 |
| 6 | 1.2000 | 25.2771 | 25.2771 | 25.2771 | 24.8390 | 0.4382 |
| 6 | 1.5000 | 20.5894 | 20.5785 | 20.5894 | 20.3182 | 0.2712 |
| 6 | 2.0000 | 15.9003 | 15.8924 | 15.9003 | 15.7477 | 0.1526 |
| 9 | 0.8000 | 50.3959 | 50.4575 | 50.4379 | 49.6475 | 0.7484 |
| 9 | 1.0000 | 42.3858 | 42.3241 | 42.3813 | 41.8586 | 0.5272 |
| 9 | 1.2000 | 36.1981 | 36.1784 | 36.1943 | 35.8011 | 0.3970 |
| 9 | 1.5000 | 29.6609 | 29.6331 | 29.6609 | 29.3729 | 0.2880 |
| 9 | 2.0000 | 23.2783 | 23.2234 | 23.2783 | 23.0775 | 0.2008 |
| 12 | 0.8000 | 62.5892 | 62.5458 | 62.5906 | 60.8251 | 1.7641 |
| 12 | 1.0000 | 53.4602 | 53.4389 | 53.4602 | 52.1095 | 1.3506 |
| 12 | 1.2000 | 46.3147 | 46.3016 | 46.3147 | 45.3756 | 0.9391 |
| 12 | 1.5000 | 38.2639 | 38.2902 | 38.2639 | 37.6894 | 0.5745 |
| 12 | 2.0000 | 30.2492 | 30.2054 | 30.2492 | 29.8375 | 0.4117 |
| 15 | 0.8000 | 71.6516 | 71.5789 | 71.6446 | 67.0938 | 4.5578 |
| 15 | 1.0000 | 62.3459 | 62.2606 | 62.3515 | 59.0770 | 3.2689 |
| 15 | 1.2000 | 54.7320 | 54.8126 | 54.7433 | 52.3108 | 2.4213 |
| 15 | 1.5000 | 45.9123 | 45.9247 | 45.9284 | 44.3130 | 1.5993 |
| 15 | 2.0000 | 36.5906 | 36.5951 | 36.5918 | 35.6046 | 0.9861 |
| 18 | 0.8000 | 79.1528 | 79.0577 | 79.1654 | 76.1534 | 2.9994 |
| 18 | 1.0000 | 70.1424 | 70.1008 | 70.1435 | 67.5308 | 2.6115 |
| 18 | 1.2000 | 62.5248 | 62.4696 | 62.5239 | 60.4500 | 2.0748 |
| 18 | 1.5000 | 53.0593 | 53.0432 | 53.0717 | 51.6150 | 1.4443 |
| 18 | 2.0000 | 42.6753 | 42.6551 | 42.6741 | 41.7621 | 0.9131 |
| 24 | 0.8000 | 88.7034 | 88.5789 | 88.7062 | 85.5334 | 3.1700 |
| 24 | 1.0000 | 81.4455 | 81.3457 | 81.4298 | 78.5244 | 2.9211 |
| 24 | 1.2000 | 74.3933 | 74.3605 | 74.3830 | 71.8213 | 2.5720 |
| 24 | 1.5000 | 64.8849 | 64.8922 | 64.8798 | 63.0364 | 1.8485 |
| 24 | 2.0000 | 53.4377 | 53.4837 | 53.4377 | 52.1095 | 1.3282 |

## 10. Business Implications

- Fleet capacity planning should be evaluated alongside allocation intelligence.
- Constrained predictive allocation may reduce virtual reassignment activity under some synthetic conditions.
- Forecast confidence monitoring and fallback policies warrant further research.
- Operational parameter selection requires independent validation and cost analysis.

## 11. Research Limitations

- Synthetic demand and hypothetical fleet sizes.
- Potential coverage is not completed trip count.
- Virtual moves do not represent actual vehicle journeys.
- No travel time, traffic or route feasibility constraints are modeled.
- No passenger waiting time or queue dynamics.
- No operational cost or profitability model.
- Forecast noise is simulated and not empirically calibrated.
- Held-out sensitivity findings are descriptive and must not be used for test-set policy tuning.
- No claims about actual Mowasalat operational performance.

## 12. Data Provenance and Artifact Integrity

All demand and fleet experiments are synthetic.

Source and output fingerprints are recorded in sensitivity_report.json.

### Interactive Visualizations

- [01_fleet_size_sensitivity.html](visualizations/01_fleet_size_sensitivity.html)
- [02_demand_pressure.html](visualizations/02_demand_pressure.html)
- [03_vehicle_capacity.html](visualizations/03_vehicle_capacity.html)
- [04_move_constraints.html](visualizations/04_move_constraints.html)
- [05_forecast_robustness.html](visualizations/05_forecast_robustness.html)
- [06_interaction_constrained_predictive.html](visualizations/06_interaction_constrained_predictive.html)
- [06_interaction_historical.html](visualizations/06_interaction_historical.html)
- [06_interaction_predictive.html](visualizations/06_interaction_predictive.html)
- [06_interaction_static.html](visualizations/06_interaction_static.html)
- [07_interaction_coverage_gain.html](visualizations/07_interaction_coverage_gain.html)
