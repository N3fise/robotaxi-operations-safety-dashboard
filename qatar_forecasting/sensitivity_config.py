"""Configuration for offline synthetic fleet sensitivity analysis.

All scenarios are illustrative research assumptions.
They do not represent validated Mowasalat operating conditions.
"""

from .select_models import EVAL


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUT = EVAL / "sensitivity_analysis"


# ============================================================
# BASELINE SCENARIO
# ============================================================

BASELINE_ELIGIBLE_VEHICLES = 12
BASELINE_CAPACITY = 2
BASELINE_MAX_MOVES = 2
BASELINE_DEMAND_MULTIPLIER = 1.0
BASELINE_FORECAST_NOISE = 0.0


# ============================================================
# EXPERIMENT 01 - FLEET SIZE
# ============================================================

FLEET_SIZES = (
    6,
    9,
    12,
    15,
    18,
    24,
)


# ============================================================
# EXPERIMENT 02 - DEMAND PRESSURE
# ============================================================

DEMAND_MULTIPLIERS = (
    0.8,
    1.0,
    1.2,
    1.5,
    2.0,
)


# ============================================================
# EXPERIMENT 03 - VEHICLE CAPACITY
# ============================================================

VEHICLE_CAPACITIES = (
    1,
    2,
    3,
    4,
)


# ============================================================
# EXPERIMENT 04 - REBALANCING CONSTRAINTS
# ============================================================

MOVE_LIMITS = (
    0,
    1,
    2,
    3,
    4,
    6,
)


# ============================================================
# EXPERIMENT 05 - FORECAST ROBUSTNESS
# ============================================================

FORECAST_NOISE_LEVELS = (
    0.0,
    0.05,
    0.10,
    0.20,
    0.30,
)


# ============================================================
# EXPERIMENT 06 - INTERACTION ANALYSIS
# ============================================================

INTERACTION_FLEET_SIZES = FLEET_SIZES
INTERACTION_DEMAND_MULTIPLIERS = DEMAND_MULTIPLIERS


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 42

NOISE_REPETITIONS = 10


# ============================================================
# VALIDATION
# ============================================================

EXPECTED_ZONE_COUNT = 5

SYNTHETIC_ONLY = True

OPERATIONAL_FORECAST_READY = False

ACTUAL_DISPATCH_PERFORMED = False

POLICIES_TUNED_ON_TEST = False

TEST_MODELS_REFITTED = False

