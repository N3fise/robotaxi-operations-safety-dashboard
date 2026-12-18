"""Initial model comparison, validation only. Run from repository root."""
import hashlib
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from . import config as c
from .model_factory import MODEL_NAMES, make_model
from .evaluate_baselines import metrics

KEYS = ['origin_timestamp','target_timestamp','zone_id','zone_name','split','target_demand']
OUT = c.OUTPUT.parent / 'evaluation' / 'initial_models'
MODELS = c.ROOT / 'models' / 'qatar_demand' / 'initial'

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def historical_mean(train, val):
    def keys(df):
        return pd.DataFrame({'zone_id':df.zone_id, 'weekday':df.target_timestamp.dt.day_of_week, 'hour':df.target_timestamp.dt.hour})
    t = keys(train).assign(y=train.target_demand)
    lookup = t.groupby(['zone_id','weekday','hour']).y.mean()
    v = keys(val)
    p = lookup.reindex(pd.MultiIndex.from_frame(v)).to_numpy()
    fallback = val.zone_id.map(train.groupby('zone_id').target_demand.mean()).to_numpy()
    return np.where(np.isfinite(p), p, np.where(np.isfinite(fallback), fallback, train.target_demand.mean()))
def run():
    prep = read_json(c.OUTPUT/'forecast_preparation_report.json')
    base_dir = c.OUTPUT.parent/'evaluation'/'baselines'
    baseline = read_json(base_dir/'baseline_report.json')
    require(prep['validation_status']==baseline['validation_status']=='PASS', 'Previous stages must pass')
    require(not baseline['test_evaluated'], 'Unexpected test evaluation')
    base_scores = pd.read_csv(base_dir/'baseline_metrics.csv')
    policy = read_json(c.POLICY)
    prohibited = set(policy['prohibited_model_input_columns']) | {'demand_count','target_demand','split'}
    allowed = set(policy['fixed_context_forecast_candidates']) | set(policy['weather_dependent_features'])
    history = {f'origin_lag_{n}' for n in c.LAGS} | {f'origin_rolling_mean_{n}' for n in c.WINDOWS} | {'origin_rolling_std_24','origin_rolling_std_168','zone_code'}
    scores, zones, networks, predictions, artifacts = [], [], [], [], []
    paired = {}
    for d in sorted(prep['datasets'], key=lambda d:(d['horizon'],d['mode'])):
        h, mode = d['horizon'], d['mode']
        features = d['feature_columns']
        require(len(features)==len(set(features))==d['feature_count'], 'Invalid feature list')
        for f in features:
            raw = f.removeprefix('target_')
            require(f in history or (f.startswith('target_') and raw in allowed and raw not in prohibited), f'Unexpected feature {f}')
            require(f not in KEYS, f'Metadata leakage {f}')
            if mode=='calendar_static':
                require(raw not in policy['weather_dependent_features'], f'Weather leakage {f}')
        path = c.OUTPUT/d['file']
        require(hashlib.sha256(path.read_bytes()).hexdigest()==d['sha256'], f'Checksum mismatch {path}')
        df = pd.read_parquet(path, columns=KEYS+features, filters=[('split','in',['train','validation'])]).sort_values(['origin_timestamp','zone_id']).reset_index(drop=True)
        require(set(df.split)=={'train','validation'}, 'Unexpected split')
        require(not df.duplicated(['origin_timestamp','zone_id']).any(), 'Duplicate keys')
        require(np.isfinite(df[features+['target_demand']].to_numpy(float)).all(), 'Nonfinite values')
        require((df.target_demand>=0).all(), 'Negative target')
        require((df.target_timestamp-df.origin_timestamp==pd.Timedelta(hours=h)).all(), 'Horizon mismatch')
        if h in paired:
            pd.testing.assert_frame_equal(paired[h],df[KEYS])
        else:
            paired[h]=df[KEYS].copy()
        train=df.loc[df.split.eq('train')].copy(); val=df.loc[df.split.eq('validation')].copy()
        require(len(train)==d['split_counts']['train'] and len(val)==d['split_counts']['validation'], 'Split count mismatch')
        require(train.target_timestamp.max()<val.origin_timestamp.min(), 'Split overlap')
        X=train[features].astype(float); V=val[features].astype(float)
        y=train.target_demand.to_numpy(float)
        threshold=float(train.target_demand.quantile(.95))
        net_threshold=train.groupby('target_timestamp').target_demand.sum().quantile(.95)
        ref=float(base_scores.loc[base_scores.horizon.eq(h),'mae'].min())
        def record(name,p,elapsed):
            p=np.asarray(p,float).reshape(-1)
            require(len(p)==len(val) and np.isfinite(p).all() and (p>=0).all(), f'Invalid predictions {name}')
            common=dict(mode=mode,horizon=h,model=name,split='validation')
            m=metrics(val.target_demand,p,threshold)
            scores.append(dict(**common,**m,training_seconds=elapsed,weekly_reference_mae=ref,improvement_pct=100*(ref-m['mae'])/ref))
            pred=val[KEYS].copy(); pred['prediction']=p; pred['model']=name; pred['mode']=mode; pred['horizon']=h
            predictions.append(pred)
            for zone,g in pred.groupby('zone_name'):
                zthreshold=train.loc[train.zone_name.eq(zone),'target_demand'].quantile(.95)
                zones.append(dict(**common,zone_name=zone,**metrics(g.target_demand,g.prediction,zthreshold)))
            net=pred.groupby('target_timestamp')[['target_demand','prediction']].sum()
            networks.append(dict(**common,**metrics(net.target_demand,net.prediction,net_threshold)))
            print(f'[PASS] {mode} h{h} {name}: MAE={m["mae"]:.4f}, WAPE={m["wape_pct"]:.2f}%, {elapsed:.1f}s',flush=True)
        record('historical_mean',historical_mean(train,val),0.)
        for name in MODEL_NAMES:
            model=make_model(name)
            start=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model.fit(X,y)
                p=model.predict(V)
            elapsed=time.perf_counter()-start
            for w in caught:
                print(f'[WARNING] {name}: {w.message}',flush=True)
            record(name,np.maximum(p,0),elapsed)
            dest=MODELS/f'{mode}_h{h}_{name}.joblib'
            joblib.dump({'model':model,'feature_columns':features,'mode':mode,'horizon':h,'model_name':name,'synthetic_only':True,'training_data_sha256':d['sha256']},dest,compress=3)
            artifacts.append(dict(file=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),warnings=[str(w.message) for w in caught]))
    result=pd.DataFrame(scores)
    require(len(result)==36 and len(artifacts)==30,'Incomplete model comparison')
    result.to_csv(OUT/'model_metrics.csv',index=False)
    pd.DataFrame(zones).to_csv(OUT/'model_zone_metrics.csv',index=False)
    pd.DataFrame(networks).to_csv(OUT/'model_network_metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(OUT/'validation_predictions.parquet',index=False)
    winners=result.sort_values(['mae','rmse','model']).groupby(['mode','horizon']).head(1).sort_values(['mode','horizon'])
    winners.to_csv(OUT/'best_initial_models.csv',index=False)
    for metric in ['mae','rmse','wape_pct','peak_mae']:
        fig=px.bar(result,x='horizon',y=metric,color='model',facet_col='mode',barmode='group',title=f'Initial validation comparison: {metric}')
        fig.update_xaxes(type='category'); fig.write_html(OUT/f'{metric}.html',include_plotlyjs='directory')
    report=dict(validation_status='PASS',source_audit_status=prep['source_audit_status'],synthetic_only=True,test_evaluated=False,trained_models=len(artifacts),comparison_count=len(result),selection_metric='mae',best_initial_models=winners.to_dict('records'),artifacts=artifacts,limitations=['Initial parameters, not tuned.','Historical mean fitted on train only; duplicated across feature modes for comparison.','Weather scenario uses realized target weather.','No actual Qatar demand validation.'])
    (OUT/'training_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(winners[['mode','horizon','model','mae','improvement_pct']].to_string(index=False))
    print('INITIAL MODEL TRAINING: SUCCESS')
def main():
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    report=OUT/'training_report.json'
    report.write_text(json.dumps({'validation_status':'RUNNING'}))
    try:
        run()
    except Exception as exc:
        report.write_text(json.dumps({'validation_status':'FAIL','error':str(exc)}))
        raise

if __name__=='__main__':
    main()
