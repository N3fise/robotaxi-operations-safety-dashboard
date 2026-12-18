from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
QATAR = ROOT / 'data' / 'qatar'
INPUT = QATAR / 'synthetic' / 'qatar_demand_base.parquet'
POLICY = QATAR / 'metadata' / 'demand_model_feature_policy.json'
REPORT = QATAR / 'metadata' / 'synthetic_demand_report.json'
OUTPUT = QATAR / 'forecasting' / 'features'
HORIZONS = (1, 6, 24)
LAGS = (1, 2, 3, 24, 48, 168)
WINDOWS = (3, 6, 24, 168)
TRAIN_RATIO = .70
VALIDATION_RATIO = .15
SEED = 42
TARGET = 'demand_count'