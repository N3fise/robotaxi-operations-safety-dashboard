"""Sensitivity of synthetic demand assumptions, not empirical Qatar estimates."""
import copy
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
from qatar_context import synthetic_demand_generator as gen

OUT = gen.QATAR_DIR / 'research' / 'sensitivity_analysis'
N_MC = 200
SEED = 2026
DELTA = .25
GROUPS = ['temporal', 'cultural', 'environmental', 'geographical']

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gen.checks.clear()
    config = gen.load_config()
    df, report, _ = gen.load_features(config)
    original = pd.read_parquet(gen.SYNTHETIC_DIR / 'qatar_demand_base.parquet', columns=['timestamp','zone_id','stochastic_factor','expected_demand_rate','demand_count'])
    original = original.sort_values(['timestamp','zone_id']).reset_index(drop=True)
    assert original[['timestamp','zone_id']].equals(df[['timestamp','zone_id']]), 'Key mismatch'
    demand_report = gen.load_json(gen.REPORT_PATH)
    assert demand_report['validation_status'] == 'PASS'
    assert demand_report['config_sha256'] == gen.file_sha256(gen.CONFIG_PATH), 'Configuration changed; regenerate demand first'
    assert demand_report['input_sha256'] == gen.file_sha256(gen.INPUT_PATH), 'Feature data changed'
    shock = original.stochastic_factor.to_numpy()
    hour_codes, hours = pd.factorize(df.timestamp, sort=True)
    n_hours = len(hours)
    capacity = 50*.8*60/35
    rng = np.random.default_rng(SEED)
    funcs = dict(zip(GROUPS, [gen.calculate_temporal_factor, gen.calculate_cultural_factor, gen.calculate_environmental_factor, gen.calculate_geographical_factor]))
    base_rate, _ = gen.calculate_base_demand(df, config)
    reference_factors = {g: f(df, config) for g,f in funcs.items()}
    def rate(cfg, factors=None, base=None, noise=shock):
        if factors is None:
            factors = {g:f(df,cfg) for g,f in funcs.items()}
        if base is None:
            base = gen.calculate_base_demand(df,cfg)[0]
        r = base.copy()*noise
        for g in GROUPS:
            r *= factors[g]
        return np.clip(r, cfg['bounds']['minimum_expected_demand'], cfg['bounds']['maximum_expected_demand'])
    reference = rate(config, reference_factors, base_rate)
    assert np.allclose(reference, original.expected_demand_rate), 'Reference rate mismatch'
    def metrics(r):
        assert np.isfinite(r).all() and (r>=0).all()
        h = np.bincount(hour_codes, weights=r, minlength=n_hours)
        return dict(total_demand=float(r.sum()), mean_hourly=float(h.mean()), p95_hourly=float(np.quantile(h,.95)), exceedance_pct=float(100*np.mean(h>capacity)))
    ref = metrics(reference)
    def change(m):
        return 100*(m['total_demand']/ref['total_demand']-1)
    def save(name, rows):
        t = pd.DataFrame(rows)
        t.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
        print('[PASS]',name,len(t))
        return t
    def chart(fig,name):
        fig.update_layout(template='plotly_white')
        fig.write_html(OUT/f'{name}.html',include_plotlyjs=True)
    # OAT: expected demand, fixed original shocks; dispersion tested separately.
    parameters = [(g,k) for g in GROUPS for k,v in config[g].items() if isinstance(v,(int,float))]
    parameters += [('base_demand','reference_trips_per_zone_hour')]
    def perturb(cfg,g,k,m):
        v=config[g][k]
        # Multipliers vary in their deviation from neutral 1, not absolute level.
        cfg[g][k] = 1+(v-1)*m if k.endswith('_multiplier') else v*m
    rows=[]
    for g,k in parameters:
        for m in [1-DELTA,1+DELTA]:
            cfg=copy.deepcopy(config); perturb(cfg,g,k,m)
            factors=reference_factors.copy(); base=base_rate
            if g in funcs: factors[g]=funcs[g](df,cfg)
            else: base=gen.calculate_base_demand(df,cfg)[0]
            result=metrics(rate(cfg,factors,base))
            rows.append(dict(group=g,parameter=k,scale=m,reference_value=config[g][k],tested_value=cfg[g][k],change_pct=change(result),**result))
    oat=save('oat_results',rows)
    chart(px.bar(oat,x='change_pct',y='parameter',color='scale',orientation='h',barmode='group',title='OAT: expected total demand change (%)',height=1100),'01_oat')
    # Remove explicit cross-factor terms in geographical factor as well.
    dependencies={
        'temporal':['commercial_morning','commercial_commute','residential_morning','residential_evening','education_arrival','education_departure','leisure_weekend','leisure_evening','tourism_weekend'],
        'cultural':['leisure_post_iftar','tourism_eid','commercial_ramadan_commute','residential_ramadan_commute','cultural_friday'],
        'environmental':['transportation_rain']}
    rows=[]
    for removed in [None,*GROUPS,'all']:
        cfg=copy.deepcopy(config); factors=reference_factors.copy(); base=base_rate
        if removed in dependencies:
            for k in dependencies[removed]: cfg['geographical'][k+'_effect']=0.
            factors['geographical']=funcs['geographical'](df,cfg)
        if removed in GROUPS: factors[removed]=np.ones(len(df))
        if removed in ['geographical','all']:
            base=np.full(len(df),config['base_demand']['reference_trips_per_zone_hour'])
        if removed=='all': factors={g:np.ones(len(df)) for g in GROUPS}
        result=metrics(rate(cfg,factors,base))
        rows.append(dict(experiment='full' if removed is None else 'without_'+removed,change_pct=change(result),**result))
    ab=save('ablation_results',rows)
    chart(px.bar(ab,x='experiment',y='change_pct',title='Factor ablation: expected total demand change (%)'),'02_ablation')
    # Dispersion affects sampled variation, not conditional expected rate.
    rows=[]
    for k in [6.,8.,10.]:
        for rep in range(30):
            local=np.random.default_rng(SEED+rep)
            sampled=local.negative_binomial(k,k/(k+reference))
            rows.append(dict(dispersion=k,replicate=rep,**metrics(sampled)))
    disp=save('dispersion_results',rows)
    chart(px.box(disp,x='dispersion',y='p95_hourly',title='Dispersion sensitivity: sampled hourly P95'),'03_dispersion')
    # Joint parameter uncertainty + new stochastic shocks + NB sampling.
    rows=[]
    for i in range(N_MC):
        cfg=copy.deepcopy(config)
        scales={g:float(rng.uniform(.75,1.25)) for g in GROUPS+['base_demand']}
        for g,k in parameters: perturb(cfg,g,k,scales[g])
        k=float(rng.uniform(6,10))
        # Fresh hierarchical shocks, preserving shared-day and zone-day structure.
        day_codes,_=pd.factorize(df.date,sort=True)
        zd_codes,_=pd.factorize(pd.MultiIndex.from_frame(df[['date','zone_id']]),sort=True)
        def ln(s,n): return rng.lognormal(-s*s/2,s,n)
        p=cfg['stochastic']
        noise=ln(p['daily_shared_log_sigma'],day_codes.max()+1)[day_codes]*ln(p['zone_daily_log_sigma'],zd_codes.max()+1)[zd_codes]*ln(p['hourly_log_sigma'],len(df))
        r=rate(cfg,noise=noise)
        sampled=rng.negative_binomial(k,k/(k+r))
        rows.append(dict(run=i+1,dispersion=k,**{g+'_scale':v for g,v in scales.items()},**metrics(sampled)))
        if (i+1)%25==0: print('Monte Carlo',i+1,'/',N_MC)
    mc=save('monte_carlo_results',rows)
    chart(px.histogram(mc,x='total_demand',nbins=30,title='Monte Carlo: synthetic total demand'),'04_monte_carlo')
    quantiles=mc[['total_demand','mean_hourly','p95_hourly','exceedance_pct']].quantile([.05,.5,.95])
    quantiles.to_csv(OUT/'monte_carlo_quantiles.csv',index_label='quantile')
    # Capacity grid uses existing sampled scenarios, not expected rates.
    rows=[]
    for scenario in gen.SCENARIOS:
        d=pd.read_parquet(gen.SYNTHETIC_DIR/f'qatar_demand_{scenario}.parquet',columns=['timestamp','demand_count'])
        h=d.groupby('timestamp').demand_count.sum().to_numpy()
        assert len(h)==n_hours
        for fleet,avail,trip,pickup in itertools.product([30,40,50,60,70,80],[.6,.8,1.],[15,25,35],[5,10,15]):
            cap=fleet*avail*60/(trip+pickup)
            rows.append(dict(scenario=scenario,fleet=fleet,availability=avail,trip_minutes=trip,pickup_minutes=pickup,capacity=cap,exceedance_pct=100*np.mean(h>cap)))
    fleet=save('fleet_capacity_sensitivity',rows)
    subset=fleet.query('availability == 0.8 and trip_minutes == 25 and pickup_minutes == 10')
    chart(px.line(subset,x='fleet',y='exceedance_pct',color='scenario',markers=True,title='Capacity exceedance vs fleet size (80% availability, 35 min cycle)'),'05_fleet_capacity')
    baseline=subset.query('fleet == 50')
    print(baseline.to_string(index=False))
    print(quantiles.to_string())
    result=dict(validation_status='PASS',source_audit_status=report.get('source_audit_status','PENDING'),reference_expected_metrics=ref,oat_experiments=len(oat),ablation_experiments=len(ab),dispersion_experiments=len(disp),monte_carlo_runs=len(mc),fleet_experiments=len(fleet),reference_capacity=capacity,monte_carlo_quantiles={str(q):{k:float(v) for k,v in row.items()} for q,row in quantiles.iterrows()},limitations=['Synthetic uncalibrated demand only','OAT and ablation use conditional expected rates; Monte Carlo and capacity grid use sampled counts','Parameter ranges are assumed, not confidence intervals','Ablation is not causal identification; remaining features can encode related context','Capacity is a steady-state approximation, not unmet demand','Source and redistribution review pending'])
    (OUT/'sensitivity_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('SENSITIVITY ANALYSIS: SUCCESS')

if __name__=='__main__':
    main()
