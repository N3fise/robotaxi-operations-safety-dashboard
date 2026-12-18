from . import config as c
ALGORITHMS = ('catboost', 'lightgbm', 'xgboost')
N_TRIALS = 15
N_FOLDS = 3
THREADS = 4
OUT = c.OUTPUT.parent / 'evaluation' / 'optimization'
MODELS = c.ROOT / 'models' / 'qatar_demand' / 'optimized'
# Keep SQLite on a local, non-synchronized disk if possible.
import os
from pathlib import Path
DB = Path(os.environ.get('QATAR_OPTUNA_DB', str(OUT / 'optuna.sqlite3'))).resolve()
