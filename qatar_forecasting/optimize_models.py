"""Sequential resumable optimization. Run only one process per database."""
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import optuna
from optuna.trial import TrialState
from sklearn.model_selection import TimeSeriesSplit
from . import config as c
from . import optimization_config as o
from .train_models import KEYS, read_json, require, OUT as INITIAL
from .model_factory import make_model
from .evaluate_baselines import metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def suggest(t, name):
    depth = t.suggest_int('tree_depth', 4, 8)
    rounds = t.suggest_int('rounds', 150, 500, step=50)
    lr = t.suggest_float('learning_rate', .02, .15, log=True)
    p = dict(learning_rate=lr)
    if name == 'catboost':
        p.update(depth=depth, iterations=rounds, l2_leaf_reg=t.suggest_float('l2_leaf_reg', .1, 20, log=True))
    elif name == 'lightgbm':
        p.update(max_depth=depth, n_estimators=rounds, num_leaves=min(2**depth, t.suggest_int('leaf_budget', 8, 64)), min_child_samples=t.suggest_int('min_child_samples', 10, 80), reg_lambda=t.suggest_float('reg_lambda', .01, 10, log=True))
    else:
        p.update(max_depth=depth, n_estimators=rounds, min_child_weight=t.suggest_float('min_child_weight', 1, 20, log=True), reg_lambda=t.suggest_float('reg_lambda', .01, 10, log=True), subsample=t.suggest_float('subsample', .7, 1), colsample_bytree=t.suggest_float('colsample_bytree', .7, 1))
    return p


def folds(train, h):
    times = pd.Index(train.origin_timestamp.unique()).sort_values()
    result = []
    for a, b in TimeSeriesSplit(n_splits=o.N_FOLDS, gap=h).split(times):
        ti = np.flatnonzero(train.origin_timestamp.isin(times[a]))
        vi = np.flatnonzero(train.origin_timestamp.isin(times[b]))
        require(train.iloc[ti].target_timestamp.max() < train.iloc[vi].origin_timestamp.min(), 'CV leakage')
        result.append((ti, vi))
    return result


def run():
    prep = read_json(c.OUTPUT/'forecast_preparation_report.json')
    initial = read_json(INITIAL/'training_report.json')
    require(prep['validation_status']==initial['validation_status']=='PASS' and not initial['test_evaluated'], 'Previous stages must pass')
    initial_scores = pd.read_csv(INITIAL/'model_metrics.csv')
    policy = read_json(c.POLICY)
    forbidden = set(policy['prohibited_model_input_columns']) | {'demand_count','target_demand','split'}
    allowed = set(policy['fixed_context_forecast_candidates']) | set(policy['weather_dependent_features'])
    history = {f'origin_lag_{n}' for n in c.LAGS} | {f'origin_rolling_mean_{n}' for n in c.WINDOWS} | {'origin_rolling_std_24','origin_rolling_std_168','zone_code'}
    storage = optuna.storages.RDBStorage(url='sqlite:///'+o.DB.as_posix())
    scores, predictions, zones, networks, artifacts, trials = [], [], [], [], [], []
    for d in sorted(prep['datasets'], key=lambda d:(d['horizon'],d['mode'])):
        h, mode, features = d['horizon'], d['mode'], d['feature_columns']
        require(len(features)==len(set(features))==d['feature_count'], 'Feature count mismatch')
        for f in features:
            raw = f.removeprefix('target_')
            require(f not in KEYS and (f in history or (f.startswith('target_') and raw in allowed and raw not in forbidden)), f'Forbidden feature: {f}')
            require(mode!='calendar_static' or raw not in policy['weather_dependent_features'], 'Weather leakage')
        path = c.OUTPUT/d['file']
        require(digest(path)==d['sha256'], 'Dataset checksum mismatch')
        df = pd.read_parquet(path, columns=KEYS+features, filters=[('split','in',['train','validation'])]).sort_values(['origin_timestamp','zone_id']).reset_index(drop=True)
        require(set(df.split)=={'train','validation'} and not df.duplicated(['origin_timestamp','zone_id']).any(), 'Invalid split or keys')
        require(np.isfinite(df[features+['target_demand']].to_numpy(float)).all() and (df.target_demand>=0).all(), 'Invalid data')
        require((df.target_timestamp-df.origin_timestamp==pd.Timedelta(hours=h)).all(), 'Horizon mismatch')
        train = df[df.split.eq('train')].reset_index(drop=True)
        val = df[df.split.eq('validation')].reset_index(drop=True)
        require(len(train)==d['split_counts']['train'] and len(val)==d['split_counts']['validation'], 'Split counts mismatch')
        require(train.target_timestamp.max()<val.origin_timestamp.min(), 'Validation leakage')
        X, V = train[features].astype(float), val[features].astype(float)
        y = train.target_demand.to_numpy(float)
        cv = folds(train,h)
        for name in o.ALGORITHMS:
            key = f'{mode}_h{h}_{name}'
            signature = hashlib.sha256(json.dumps([d['sha256'],features,o.N_FOLDS,c.SEED,digest(Path(o.__file__)),digest(Path(__file__)),digest(Path(__file__).with_name('model_factory.py'))],sort_keys=True).encode()).hexdigest()[:16]
            study = optuna.create_study(study_name=f'{key}_{signature}', storage=storage, direction='minimize', load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=c.SEED))
            # Single process only: stale RUNNING trials from a killed process are failed.
            for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
                study.tell(t.number, state=TrialState.FAIL)
            def objective(t):
                params = suggest(t,name)
                t.set_user_attr('model_params',params)
                errors = []
                for a,b in cv:
                    model = make_model(name).set_params(**params)
                    model.fit(X.iloc[a],y[a])
                    p = np.maximum(model.predict(X.iloc[b]),0)
                    require(np.isfinite(p).all(),'Nonfinite CV predictions')
                    errors.append(float(np.mean(abs(p-y[b]))))
                t.set_user_attr('fold_mae',errors)
                return float(np.mean(errors))
            done = len(study.get_trials(states=(TrialState.COMPLETE,)))
            print(f'{key}: {done}/{o.N_TRIALS} completed',flush=True)
            if done < o.N_TRIALS:
                study.optimize(objective,n_trials=o.N_TRIALS-done,n_jobs=1,gc_after_trial=True)
            require(len(study.get_trials(states=(TrialState.COMPLETE,)))>=o.N_TRIALS,'Incomplete study')
            best = study.best_trial
            params = best.user_attrs['model_params']
            dest = o.MODELS/f'{key}.joblib'
            checkpoint = o.OUT/f'{key}.json'
            start = time.perf_counter()
            if checkpoint.exists() and dest.exists():
                saved = read_json(checkpoint)
            else:
                saved = {}
            if saved.get('signature')==signature and saved.get('trial')==best.number and saved.get('sha256')==digest(dest):
                model = joblib.load(dest)['model']
            else:
                model = make_model(name).set_params(**params)
                model.fit(X,y)
                tmp = dest.with_suffix('.tmp')
                joblib.dump(dict(model=model,feature_columns=features,mode=mode,horizon=h,model_name=name,synthetic_only=True,training_data_sha256=d['sha256'],optimized=True,params=params),tmp,compress=3)
                tmp.replace(dest)
                save_json(checkpoint,dict(signature=signature,trial=best.number,sha256=digest(dest)))
            p = np.maximum(model.predict(V),0)
            require(len(p)==len(val) and np.isfinite(p).all(),'Invalid validation predictions')
            common = dict(mode=mode,horizon=h,model=name,split='validation')
            m = metrics(val.target_demand,p,train.target_demand.quantile(.95))
            ref = initial_scores[(initial_scores['mode']==mode)&(initial_scores.horizon==h)&(initial_scores.model==name)].iloc[0]
            scores.append(dict(**common,**m,cv_mae=best.value,initial_mae=float(ref.mae),improvement_vs_initial_pct=100*(ref.mae-m['mae'])/ref.mae,weekly_reference_mae=float(ref.weekly_reference_mae),improvement_pct=100*(ref.weekly_reference_mae-m['mae'])/ref.weekly_reference_mae,training_seconds=time.perf_counter()-start))
            pred = val[KEYS].assign(prediction=p,model=name,mode=mode,horizon=h)
            predictions.append(pred)
            for z,g in pred.groupby('zone_name'):
                zones.append(dict(**common,zone_name=z,**metrics(g.target_demand,g.prediction,train.loc[train.zone_name.eq(z),'target_demand'].quantile(.95))))
            net = pred.groupby('target_timestamp')[['target_demand','prediction']].sum()
            networks.append(dict(**common,**metrics(net.target_demand,net.prediction,train.groupby('target_timestamp').target_demand.sum().quantile(.95))))
            artifacts.append(dict(file=dest.name,sha256=digest(dest),params=params,study=study.study_name))
            for t in study.trials:
                trials.append(dict(mode=mode,horizon=h,model=name,trial=t.number,state=t.state.name,cv_mae=t.value,params=json.dumps(t.params),fold_mae=json.dumps(t.user_attrs.get('fold_mae'))))
            print(f'[PASS] {key}: CV MAE={best.value:.4f}, validation MAE={m["mae"]:.4f}',flush=True)
    result = pd.DataFrame(scores)
    require(len(result)==18,'Incomplete comparison')
    result.to_csv(o.OUT/'optimized_metrics.csv',index=False)
    pd.DataFrame(zones).to_csv(o.OUT/'optimized_zone_metrics.csv',index=False)
    pd.DataFrame(networks).to_csv(o.OUT/'optimized_network_metrics.csv',index=False)
    pd.DataFrame(trials).to_csv(o.OUT/'optuna_trials.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(o.OUT/'validation_predictions.parquet',index=False)
    winners = result.sort_values(['mae','rmse','model']).groupby(['mode','horizon']).head(1)
    winners.to_csv(o.OUT/'best_optimized_models.csv',index=False)
    save_json(o.OUT/'optimization_report.json',dict(validation_status='PASS',source_audit_status=prep['source_audit_status'],synthetic_only=True,test_evaluated=False,optimized_models=len(artifacts),completed_trials=sum(t['state']=='COMPLETE' for t in trials),artifacts=artifacts,limitations=['Weather scenario uses realized target weather.','Synthetic demand only.','Optimized models may not outperform initial models.','Resumed TPE sampling may differ from uninterrupted runs.']))
    print('HYPERPARAMETER OPTIMIZATION: SUCCESS',flush=True)


def main():
    o.OUT.mkdir(parents=True,exist_ok=True)
    o.MODELS.mkdir(parents=True,exist_ok=True)
    o.DB.parent.mkdir(parents=True,exist_ok=True)
    report=o.OUT/'optimization_report.json'
    save_json(report,dict(validation_status='RUNNING'))
    try:
        run()
    except KeyboardInterrupt:
        save_json(report,dict(validation_status='INTERRUPTED',test_evaluated=False))
        print('Interrupted. Run the same command to resume.',flush=True)
    except Exception as exc:
        save_json(report,dict(validation_status='FAIL',error=str(exc)))
        raise

if __name__=='__main__':
    main()
