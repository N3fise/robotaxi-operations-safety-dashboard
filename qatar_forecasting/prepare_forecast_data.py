"""Prepare direct horizon datasets. Timestamp denotes start of demand hour."""
import json
import hashlib
import numpy as np
import pandas as pd
from . import config as c


def require(condition, message):
    if not condition:
        raise ValueError(message)
    print('[PASS]', message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    c.OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = c.OUTPUT / 'forecast_preparation_report.json'
    report_path.write_text(json.dumps({'validation_status': 'RUNNING'}))
    try:
        prepare(report_path)
    except Exception as exc:
        report_path.write_text(json.dumps({'validation_status': 'FAIL', 'error': str(exc)}, indent=2))
        raise


def prepare(report_path):
    policy = read_json(c.POLICY)
    source = read_json(c.REPORT)
    require(source['validation_status'] == 'PASS', 'Demand generation passed')
    df = pd.read_parquet(c.INPUT)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['zone_id', 'timestamp']).reset_index(drop=True)
    require(len(df) == 83880 and df.zone_id.nunique() == 5, 'Expected input shape')
    require(not df.duplicated(['zone_id', 'timestamp']).any(), 'Unique keys')
    require(df['scenario'].eq('base').all() and df['is_synthetic_demand'].eq(True).all(), 'Base synthetic scenario only')
    require(df['demand_is_empirically_calibrated'].eq(False).all(), 'Uncalibrated provenance')
    times = pd.DatetimeIndex(df.timestamp.unique()).sort_values()
    require(len(times) == 16776 and (times[1:] - times[:-1] == pd.Timedelta(hours=1)).all(), 'Continuous hourly grid')
    require(df.groupby('zone_id').size().eq(len(times)).all(), 'Complete zone coverage')
    y = df[c.TARGET]
    require(np.isfinite(y).all() and (y >= 0).all() and (y == np.floor(y)).all(), 'Valid count target')
    fixed = list(dict.fromkeys(policy['fixed_context_forecast_candidates']))
    weather = list(dict.fromkeys(policy['weather_dependent_features']))
    prohibited = set(policy['prohibited_model_input_columns']) | {c.TARGET}
    require(not set(fixed) & set(weather), 'Fixed features exclude realized weather')
    require(not (set(fixed) | set(weather)) & prohibited, 'Generator features excluded')
    require(set(fixed + weather).issubset(df.columns), 'Policy columns present')
    for col in fixed + weather:
        require(pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]), f'Numeric feature: {col}')
    history = pd.DataFrame(index=df.index)
    group = df.groupby('zone_id', sort=False)[c.TARGET]
    for lag in c.LAGS:
        history[f'origin_lag_{lag}'] = group.shift(lag)
    for w in c.WINDOWS:
        history[f'origin_rolling_mean_{w}'] = group.transform(lambda s: s.shift(1).rolling(w, min_periods=w).mean())
        if w in (24,168):
            history[f'origin_rolling_std_{w}'] = group.transform(lambda s: s.shift(1).rolling(w, min_periods=w).std())
    history['zone_code'] = df.zone_id.map({z:i for i,z in enumerate(sorted(df.zone_id.unique()))})
    train_end = times[int(len(times)*c.TRAIN_RATIO)]
    val_end = times[int(len(times)*(c.TRAIN_RATIO+c.VALIDATION_RATIO))]
    results = []
    for h in c.HORIZONS:
        target_time = df.timestamp + pd.Timedelta(hours=h)
        target = group.shift(-h)
        # Seasonal baselines must refer to a completed hour at origin.
        baseline = pd.DataFrame({'naive': group.shift(1), 'daily_naive': group.shift(24-h if h<24 else 48-h), 'weekly_naive': group.shift(168-h)})
        origin_split = np.where(df.timestamp < train_end, 'train', np.where(df.timestamp < val_end, 'validation', 'test'))
        target_split = np.where(target_time < train_end, 'train', np.where(target_time < val_end, 'validation', 'test'))
        valid = history.notna().all(axis=1) & target.notna() & (origin_split == target_split)
        meta = pd.DataFrame({'origin_timestamp':df.timestamp, 'target_timestamp':target_time, 'zone_id':df.zone_id, 'zone_name':df.zone_name, 'split':target_split, 'target_demand':target})
        for mode, cols in [('calendar_static', fixed), ('weather_scenario', list(dict.fromkeys(fixed+weather)))]:
            future = df.groupby('zone_id', sort=False)[cols].shift(-h).add_prefix('target_')
            X = pd.concat([future, history], axis=1)
            features = X.columns.tolist()
            out = pd.concat([meta, baseline, X], axis=1).loc[valid].reset_index(drop=True)
            require(not out.isna().any().any(), f'{mode} h{h}: no missing values')
            require(np.isfinite(out[features].to_numpy(dtype=float)).all(), f'{mode} h{h}: finite features')
            require((out.target_timestamp-out.origin_timestamp == pd.Timedelta(hours=h)).all(), 'Correct horizon')
            require(out.groupby('split').size().size == 3, 'All splits present')
            for left,right in [('train','validation'),('validation','test')]:
                require(out.loc[out.split.eq(left),'target_timestamp'].max() < out.loc[out.split.eq(right),'origin_timestamp'].min(), 'Split boundaries purged')
            path = c.OUTPUT / f'{mode}_h{h}.parquet'
            out.to_parquet(path, index=False)
            results.append({'file':path.name,'mode':mode,'horizon':h,'rows':len(out),'feature_count':len(features),'feature_columns':features,'baseline_columns':baseline.columns.tolist(),'split_counts':{k:int(v) for k,v in out.split.value_counts().items()},'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            print(path.name, len(out), 'rows', len(features), 'features')
    report = {'validation_status':'PASS','source_audit_status':source['source_audit_status'],'synthetic_only':True,'operational_forecast_ready':False,'train_end_exclusive':str(train_end),'validation_end_exclusive':str(val_end),'datasets':results,'limitations':['Rolling-origin evaluation assumes completed synthetic demand observations available at each origin.','Weather scenario uses realized target-hour weather, not an operational forecast.','Static geography is a retrospective snapshot; calendar availability is assumed.','Daily baseline at horizon 24 uses target minus 48 hours to avoid unavailable observations.','Test data must not be used for model selection.']}
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('FORECAST DATA PREPARATION: SUCCESS')


if __name__ == '__main__':
    main()
