"""Initial reproducible CPU model configurations."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from .config import SEED

MODEL_NAMES = ('poisson', 'random_forest', 'xgboost', 'lightgbm', 'catboost')

def make_model(name):
    if name == 'poisson':
        return make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.1, max_iter=1000))
    if name == 'random_forest':
        return RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5, max_features=0.7, random_state=SEED, n_jobs=4)
    if name == 'xgboost':
        return XGBRegressor(objective='count:poisson', n_estimators=300, max_depth=6, learning_rate=.05, random_state=SEED, n_jobs=4, tree_method='hist')
    if name == 'lightgbm':
        return LGBMRegressor(objective='poisson', n_estimators=300, max_depth=6, num_leaves=31, learning_rate=.05, random_state=SEED, n_jobs=4, verbosity=-1)
    if name == 'catboost':
        return CatBoostRegressor(loss_function='Poisson', iterations=300, depth=6, learning_rate=.05, random_seed=SEED, thread_count=4, verbose=False, allow_writing_files=False)
    raise ValueError(f'Unknown model: {name}')
