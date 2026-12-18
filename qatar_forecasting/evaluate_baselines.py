"""Validation-only rolling-origin baseline evaluation."""
import hashlib
import json
import numpy as np
import pandas as pd
import plotly.express as px
from . import config as c


def metrics(y, p, peak_threshold):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p-y
    peak = y >= peak_threshold
    ss = np.sum((y-y.mean())**2)
    return dict(rows=len(y), mae=float(np.mean(abs(e))),
                rmse=float(np.sqrt(np.mean(e**2))),
                wape_pct=float(100*np.sum(abs(e))/np.sum(y)) if y.sum() else None,
                r2=float(1-np.sum(e**2)/ss) if ss else None,
                mean_bias=float(e.mean()), peak_mae=float(np.mean(abs(e[peak]))) if peak.any() else None,
                peak_rows=int(peak.sum()), peak_threshold=float(peak_threshold))


def main():
    out = c.OUTPUT.parent / 'evaluation' / 'baselines'
    out.mkdir(parents=True, exist_ok=True)
    report_path = out/'baseline_report.json'
    report_path.write_text(json.dumps({'validation_status':'RUNNING'}))
    try:
        run(out, report_path)
    except Exception as exc:
        report_path.write_text(json.dumps({'validation_status':'FAIL','error':str(exc)}))
        raise


def run(out, report_path):
    prep = json.loads((c.OUTPUT/'forecast_preparation_report.json').read_text(encoding='utf-8-sig'))
    if prep['validation_status'] != 'PASS':
        raise ValueError('Preparation must pass first')
    models = ['naive','daily_naive','weekly_naive']
    keys = ['origin_timestamp','target_timestamp','zone_id','zone_name','split','target_demand']
    results, zones, network, predictions = [], [], [], []
    for h in c.HORIZONS:
        entries = [d for d in prep['datasets'] if d['horizon']==h]
        if len(entries)!=2 or {d['mode'] for d in entries}!={'calendar_static','weather_scenario'}:
            raise ValueError('Missing paired datasets')
        frames = []
        for d in sorted(entries,key=lambda d:d['mode']):
            path = c.OUTPUT/d['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=d['sha256']:
                raise ValueError(f'Checksum mismatch: {path}')
            frame = pd.read_parquet(path, columns=keys+models, filters=[('split','in',['train','validation'])])
            if set(frame.split)!={'train','validation'} or frame.duplicated(['origin_timestamp','zone_id']).any():
                raise ValueError('Invalid evaluation keys or splits')
            frames.append(frame.sort_values(['origin_timestamp','zone_id']).reset_index(drop=True))
        pd.testing.assert_frame_equal(*frames)
        train = frames[0].loc[frames[0].split.eq('train')]
        val = frames[0].loc[frames[0].split.eq('validation')].copy()
        if len(val)!=entries[0]['split_counts']['validation'] or not np.isfinite(val[['target_demand']+models].to_numpy(float)).all():
            raise ValueError('Invalid validation data')
        if (val[['target_demand']+models]<0).any().any():
            raise ValueError('Negative count')
        threshold = train.target_demand.quantile(.95)
        train_net = train.groupby('target_timestamp').target_demand.sum()
        net_threshold = train_net.quantile(.95)
        for model in models:
            common = dict(horizon=h,model=model,split='validation')
            results.append(dict(**common,**metrics(val.target_demand,val[model],threshold)))
            for zone,g in val.groupby('zone_name'):
                zthreshold = train.loc[train.zone_name.eq(zone),'target_demand'].quantile(.95)
                zones.append(dict(**common,zone_name=zone,**metrics(g.target_demand,g[model],zthreshold)))
            net = val.groupby('target_timestamp')[['target_demand',model]].sum()
            network.append(dict(**common,**metrics(net.target_demand,net[model],net_threshold)))
            p = val[keys].copy(); p['horizon']=h; p['model']=model; p['prediction']=val[model]; predictions.append(p)
        print(f'[PASS] Horizon {h}: paired datasets, {len(val)} validation rows')
    scores = pd.DataFrame(results)
    scores.to_csv(out/'baseline_metrics.csv',index=False)
    pd.DataFrame(zones).to_csv(out/'baseline_zone_metrics.csv',index=False)
    pd.DataFrame(network).to_csv(out/'baseline_network_metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(out/'baseline_validation_predictions.parquet',index=False)
    winners = scores.sort_values(['horizon','mae','rmse','model']).groupby('horizon').head(1)
    winners.to_csv(out/'best_baselines.csv',index=False)
    for metric in ['mae','rmse','wape_pct','peak_mae']:
        fig=px.bar(scores,x='horizon',y=metric,color='model',barmode='group',title=f'Validation baseline comparison: {metric}')
        fig.update_xaxes(type='category')
        fig.write_html(out/f'{metric}.html',include_plotlyjs='directory')
    report=dict(validation_status='PASS',source_audit_status=prep['source_audit_status'],synthetic_only=True,test_evaluated=False,comparison_count=len(scores),selection_metric='mae',best_baselines=winners.to_dict('records'),limitations=['Rolling-origin completed synthetic demand assumed available.','Peak thresholds estimated from training only.','No actual Qatar demand validation.'])
    report_path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(scores[['horizon','model','mae','rmse','wape_pct','r2','mean_bias','peak_mae']].to_string(index=False))
    print('\nBEST BASELINES\n',winners[['horizon','model','mae']].to_string(index=False))
    print('BASELINE EVALUATION: SUCCESS')


if __name__=='__main__':
    main()
