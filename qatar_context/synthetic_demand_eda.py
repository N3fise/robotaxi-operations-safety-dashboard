"""Descriptive EDA of synthetic demand, not observed Qatar demand."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'qatar'
META = ROOT / 'metadata'
OUT = ROOT / 'research' / 'synthetic_demand_eda'
SCENARIOS = ['low', 'base', 'high']
NOTE = 'Synthetic simulation | Uncalibrated assumptions | Not observed Qatar demand'


def main():
    report = json.loads((META / 'synthetic_demand_report.json').read_text(encoding='utf-8-sig'))
    if report['validation_status'] != 'PASS':
        raise ValueError('Demand generation must pass first')
    frames = []
    required = ['timestamp','zone_id','zone_name','hour','is_weekend','is_ramadan','pre_iftar_overlap_ratio','post_iftar_overlap_ratio','is_eid_al_fitr_holiday','is_eid_al_adha_holiday','is_national_holiday','temperature_c','is_raining','demand_count','expected_demand_rate','scenario','is_synthetic_demand','temporal_factor','cultural_factor','environmental_factor','geographical_factor']
    for s in SCENARIOS:
        d = pd.read_parquet(ROOT / 'synthetic' / f'qatar_demand_{s}.parquet', columns=required)
        d['timestamp'] = pd.to_datetime(d['timestamp'])
        d = d.sort_values(['timestamp','zone_id']).reset_index(drop=True)
        if len(d) != 83880 or d.duplicated(['timestamp','zone_id']).any() or d.isna().any().any() or not d['scenario'].eq(s).all() or not d['is_synthetic_demand'].all() or not d['demand_count'].ge(0).all():
            raise ValueError(f'Invalid scenario: {s}')
        if not np.isfinite(d.select_dtypes(include='number').to_numpy()).all():
            raise ValueError(f'Nonfinite values: {s}')
        frames.append(d)
    for a,b in zip(frames,frames[1:]):
        if not a[['timestamp','zone_id']].equals(b[['timestamp','zone_id']]) or not a.demand_count.le(b.demand_count).all():
            raise ValueError('Scenario alignment failed')
    OUT.mkdir(parents=True, exist_ok=True)
    charts, tables = [], []
    def save(name, fig):
        fig.update_layout(template='plotly_white', title={'text':fig.layout.title.text + '<br><sup>'+NOTE+'</sup>'}, margin=dict(t=100))
        fig.write_html(OUT / (name+'.html'), include_plotlyjs=True)
        charts.append(name+'.html')
        print('[PASS]',name)
    def table(name, d):
        d.to_csv(OUT / (name+'.csv'), index=False, encoding='utf-8-sig')
        tables.append(name+'.csv')
        return d
    all_d = pd.concat(frames, ignore_index=True)
    base = frames[1].copy()
    base['weekday'] = base.timestamp.dt.day_of_week
    base['month'] = base.timestamp.dt.strftime('%Y-%m')
    base['day_type'] = np.where(base.is_weekend,'Weekend','Workweek')
    base['period'] = np.where(base.is_ramadan,'Ramadan','Normal')
    network = all_d.groupby(['scenario','timestamp'],as_index=False).demand_count.sum()
    summary = table('scenario_summary',network.groupby('scenario',as_index=False).agg(total=('demand_count','sum'),mean_hourly=('demand_count','mean'),p95=('demand_count',lambda x:x.quantile(.95)),maximum=('demand_count','max')))
    save('01_scenario_comparison',px.bar(summary.melt(id_vars='scenario',value_vars=['mean_hourly','p95','maximum']),x='scenario',y='value',color='variable',barmode='group',title='Network hourly demand comparison'))
    save('02_demand_distribution',px.histogram(all_d,x='demand_count',color='scenario',barmode='overlay',opacity=.5,histnorm='probability',title='Zone-hour demand distribution'))
    hourly = table('hourly_profile',all_d.groupby(['scenario','hour'],as_index=False).demand_count.mean())
    save('03_hourly_profile',px.line(hourly,x='hour',y='demand_count',color='scenario',title='Mean zone-hour demand'))
    weekly = table('weekly_pattern',base.groupby(['weekday','hour'],as_index=False).demand_count.mean())
    save('04_weekly_pattern',px.imshow(weekly.pivot(index='weekday',columns='hour',values='demand_count').reindex(range(7)).set_axis(['Mon','Tue','Wed','Thu','Fri','Sat','Sun']),aspect='auto',labels={'color':'Mean demand'},title='Weekly demand pattern'))
    monthly = table('monthly_trends',base.groupby('month',as_index=False).demand_count.mean())
    save('05_monthly_trends',px.line(monthly,x='month',y='demand_count',markers=True,title='Monthly mean zone-hour demand'))
    zones = table('zone_hour_profile',base.groupby(['zone_name','hour'],as_index=False).demand_count.mean())
    save('06_zone_profile',px.imshow(zones.pivot(index='zone_name',columns='hour',values='demand_count'),aspect='auto',title='Zone-hour demand profile'))
    day = table('weekday_weekend',base.groupby(['day_type','hour'],as_index=False).demand_count.mean())
    save('07_weekday_weekend',px.line(day,x='hour',y='demand_count',color='day_type',title='Workweek versus weekend'))
    ram = table('ramadan_profile',base.groupby(['period','hour'],as_index=False).demand_count.mean())
    save('08_ramadan_profile',px.line(ram,x='hour',y='demand_count',color='period',title='Ramadan versus normal period'))
    # Compare exposed hourly bins; a bin may overlap both windows.
    iftar = []
    for label,col in [('Pre-iftar','pre_iftar_overlap_ratio'),('Post-iftar','post_iftar_overlap_ratio')]:
        sub = base.loc[base.is_ramadan & base[col].gt(0)]
        iftar.append(sub.assign(window=label))
    iftar = pd.concat(iftar).groupby(['window','hour'],as_index=False).agg(mean_demand=('demand_count','mean'),records=('demand_count','size'))
    table('iftar_profile',iftar)
    save('09_iftar_profile',px.line(iftar,x='hour',y='mean_demand',color='window',markers=True,title='Hourly bins overlapping iftar windows'))
    base['holiday'] = np.select([base.is_eid_al_fitr_holiday,base.is_eid_al_adha_holiday,base.is_national_holiday],['Eid Al-Fitr','Eid Al-Adha','National holiday'],default='Other days')
    hol = table('holiday_summary',base.groupby('holiday',as_index=False).agg(mean_demand=('demand_count','mean'),records=('demand_count','size')))
    save('10_holiday_demand',px.bar(hol,x='holiday',y='mean_demand',title='Holiday mean zone-hour demand'))
    base['temperature_band'] = pd.cut(base.temperature_c,[-np.inf,25,35,40,np.inf],right=False,labels=['Below 25','25–35','35–40','40+'])
    save('11_temperature_demand',px.box(base,x='temperature_band',y='demand_count',points=False,title='Demand by temperature band (°C)'))
    base['rain'] = np.where(base.is_raining,'Rain','No rain')
    save('12_rain_demand',px.box(base,x='rain',y='demand_count',points=False,title='Demand by rain condition'))
    for name,col in [('temperature_summary','temperature_band'),('rain_summary','rain')]:
        table(name,base.groupby(col,observed=True,as_index=False).agg(mean_demand=('demand_count','mean'),records=('demand_count','size')))
    factors = base[['temporal_factor','cultural_factor','environmental_factor','geographical_factor']].melt(var_name='factor',value_name='multiplier')
    save('13_contextual_factors',px.box(factors,x='factor',y='multiplier',points=False,title='Assumed contextual multiplier distributions'))
    series = base.groupby('timestamp').demand_count.sum().sort_index()
    if not series.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Noncontinuous hourly series')
    acf = table('autocorrelation',pd.DataFrame({'lag_hours':range(169),'autocorrelation':[series.autocorr(lag=i) for i in range(169)]}))
    save('14_autocorrelation',px.line(acf,x='lag_hours',y='autocorrelation',title='Network demand autocorrelation'))
    # Fixed theoretical capacity: 50 vehicles, 80% availability, 35 min cycle.
    capacity = 50*.8*60/35
    exceed = table('capacity_exceedance',pd.DataFrame([{'scenario':s,'capacity':c,'exceedance_pct':100*g.demand_count.gt(c).mean()} for s,g in network.groupby('scenario') for c in range(0,321,5)]))
    fig = px.line(exceed,x='capacity',y='exceedance_pct',color='scenario',title='Hourly demand exceeding theoretical capacity')
    fig.add_vline(x=capacity,line_dash='dash',annotation_text='Reference capacity')
    save('15_capacity_stress',fig)
    stress = table('reference_capacity_stress',network.groupby('scenario',as_index=False).agg(hours=('demand_count','size'),hours_above_capacity=('demand_count',lambda x:int(x.gt(capacity).sum())),exceedance_pct=('demand_count',lambda x:100*x.gt(capacity).mean())))
    sample = base.sample(n=5000,random_state=42)
    fig = px.scatter(sample,x='expected_demand_rate',y='demand_count',opacity=.3,title='Expected versus sampled demand (5,000 records)')
    upper = max(sample.expected_demand_rate.max(),sample.demand_count.max())
    fig.add_trace(go.Scatter(x=[0,upper],y=[0,upper],mode='lines',name='Equality reference'))
    save('16_expected_vs_generated',fig)
    result = {'validation_status':'PASS','source_audit_status':report.get('source_audit_status','PENDING'),'scenario_count':3,'records_per_scenario':83880,'total_records':len(all_d),'chart_count':len(charts),'table_count':len(tables),'charts':charts,'tables':tables,'reference_capacity_per_hour':capacity,'capacity_stress':stress.to_dict('records'),'acf_1':float(acf.loc[1,'autocorrelation']),'acf_24':float(acf.loc[24,'autocorrelation']),'acf_168':float(acf.loc[168,'autocorrelation']),'limitations':['All demand is synthetic and uncalibrated.','Descriptive comparisons do not identify causal effects.','Iftar bins may overlap both windows.','Capacity is theoretical, not a queue or dispatch simulation.','Source and redistribution review pending.']}
    (OUT/'synthetic_demand_eda_report.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2))
    print('SYNTHETIC DEMAND EDA: SUCCESS')

if __name__ == '__main__':
    main()
