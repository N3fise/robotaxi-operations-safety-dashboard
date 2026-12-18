"""Read-only audit of Qatar context inputs; no external source verification."""
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from shapely.geometry import shape, Point

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'qatar'
RAW = ROOT / 'raw'
META = ROOT / 'metadata'
SPECS = {
 'cultural/prayer_times': (730,24,['date']),
 'cultural/public_holidays': (8,13,['holiday_id']),
 'cultural/ramadan_calendar': (2,9,['year']),
 'cultural/ramadan_working_hours': (4,17,['schedule_id']),
 'environmental/hourly_weather': (16776,26,['timestamp']),
 'environmental/monthly_weather_summary': (23,17,['year','month']),
 'geographical/points_of_interest': (1244,40,['object_id']),
 'geographical/zone_metadata': (5,18,['zone_id']),
 'geographical/zone_poi_profiles': (5,67,['zone_id']),
 'temporal/school_hours': (12,13,['schedule_id']),
 'temporal/traffic_peak_hours': (4,9,['period_id']),
 'temporal/traffic_statistics': (7,9,['statistic_id']),
 'temporal/weekly_calendar': (7,12,['day_of_week']),
 'temporal/working_hours': (4,12,['schedule_id']),
}
ZONES = {'education_city','lusail','msheireb','the_pearl','west_bay'}

def main():
    results, tables = [], {}
    def check(name, ok, detail='', warning=False):
        status = 'PASS' if bool(ok) else ('WARNING' if warning else 'FAIL')
        results.append(dict(check=name,status=status,detail=str(detail)))
        print(f'{status:7} | {name} | {detail}')
    def run(name, fn):
        try: check(name, fn())
        except Exception as e: check(name, False, str(e))
    registry = json.loads((META/'source_registry.json').read_text(encoding='utf-8-sig'))['sources']
    ids = {s['source_id'] for s in registry}
    check('Registry unique IDs', len(ids)==len(registry)==15)
    for s in registry:
        check('Independent source review '+s['source_id'], False, s.get('verification_status','Not recorded')+'; external evidence not checked by this script', True)
    check('CSV inventory', {p.relative_to(RAW).as_posix() for p in RAW.rglob('*.csv')} == {k+'.csv' for k in SPECS})
    for key,(rows,cols,pk) in SPECS.items():
        try:
            d = pd.read_csv(RAW/(key+'.csv'),encoding='utf-8-sig')
            tables[key]=d
            check(key+' shape',d.shape==(rows,cols),d.shape)
            check(key+' primary key',all(c in d for c in pk) and not d[pk].isna().any().any() and not d.duplicated(pk).any())
            check(key+' duplicate rows',not d.duplicated().any())
            optional = {'name','name_en','name_ar'} if key.endswith('points_of_interest') else {'start_time','end_time','weekly_max_hours','flexible_start_limit','remote_work_max_percent'} if key.endswith('ramadan_working_hours') else set()
            missing = d.drop(columns=list(optional),errors='ignore').isna().sum().sum()
            check(key+' required nulls',missing==0,missing)
            check(key+' no actual demand', 'is_taxi_demand' in d and d.is_taxi_demand.astype(str).str.lower().eq('false').all())
            check(key+' provenance', 'data_type' in d and d.data_type.notna().all())
            for c in d:
                if c.endswith('source_id'):
                    check(key+' '+c, d[c].notna().all() and set(d[c]).issubset(ids))
            if 'timezone' in d: check(key+' timezone',d.timezone.eq('Asia/Qatar').all())
            check(key+' finite numeric',np.isfinite(d.select_dtypes(include='number').dropna().to_numpy()).all())
        except Exception as e: check(key+' read/schema',False,str(e))
    def get(k): return tables[k]
    def temporal():
        w=get('environmental/hourly_weather'); p=get('cultural/prayer_times')
        t=pd.to_datetime(w.timestamp,errors='raise'); dates=pd.to_datetime(p.date,errors='raise')
        expected=pd.date_range('2025-01-01','2026-11-30 23:00',freq='h')
        check('Hourly exact coverage',pd.DatetimeIndex(t.sort_values()).equals(expected))
        check('Prayer exact coverage',pd.DatetimeIndex(dates.sort_values()).equals(pd.date_range('2025-01-01','2026-12-31')))
        check('Weather date components',(t.dt.strftime('%Y-%m-%d').eq(w.date)&t.dt.year.eq(w.year)&t.dt.month.eq(w.month)&t.dt.hour.eq(w.hour)&t.dt.dayofweek.eq(w.day_of_week)).all())
        check('Prayer date components',(dates.dt.year.eq(p.year)&dates.dt.month.eq(p.month)&dates.dt.dayofweek.eq(p.day_of_week)).all())
        check('Weather physical ranges',w.humidity_pct.between(0,100).all() and w[['precipitation_mm','rain_mm','wind_speed_kmh','wind_gusts_kmh','solar_radiation_wm2']].ge(0).all().all() and (w.rain_mm<=w.precipitation_mm+0.11).all())
        m=get('environmental/monthly_weather_summary').set_index(['year','month']).sort_index()
        g=w.groupby(['year','month']); check('Monthly count reconciliation',g.size().equals(m.hourly_records))
        for col,raw,agg in [('mean_temperature_c','temperature_c','mean'),('total_precipitation_mm','precipitation_mm','sum'),('total_rain_mm','rain_mm','sum')]:
            check('Monthly '+col,np.allclose(g[raw].agg(agg),m[col],atol=.001,rtol=0))
        r=get('cultural/ramadan_calendar'); mask=pd.Series(False,index=p.index); day=pd.Series(0,index=p.index)
        for row in r.itertuples():
            a,b=pd.Timestamp(row.start_date),pd.Timestamp(row.end_date); inside=dates.between(a,b)
            check('Ramadan interval '+str(row.year), (b-a).days+1==row.duration_days and pd.Timestamp(row.eid_al_fitr_date)==b+pd.Timedelta(days=1))
            mask |= inside; day.loc[inside]=(dates.loc[inside]-a).dt.days+1
        check('Ramadan flags and day numbers',(mask.eq(p.is_ramadan)&day.eq(p.ramadan_day)).all())
        times=p[['imsak','fajr','sunrise','dhuhr','asr','sunset','maghrib','isha']]
        check('Prayer time format',times.apply(lambda c:c.str.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d')).all().all())
        check('Prayer ordering',all((times[a]<=times[b]).all() for a,b in zip(times.columns,times.columns[1:])))
        h=get('cultural/public_holidays'); check('Holiday duration',((pd.to_datetime(h.end_date)-pd.to_datetime(h.start_date)).dt.days+1).eq(h.duration_days).all() and h.duration_days.gt(0).all())
        rw=get('cultural/ramadan_working_hours'); public=rw.schedule_type.eq('Announced Schedule'); legal=rw.schedule_type.eq('Legal Maximum')
        check('Ramadan schedule conditional nulls',(public|legal).all() and rw.loc[public,['start_time','end_time','flexible_start_limit','remote_work_max_percent']].notna().all().all() and rw.loc[legal,['start_time','end_time','flexible_start_limit','remote_work_max_percent']].isna().all().all() and rw.loc[legal,'weekly_max_hours'].notna().all())
        week=get('temporal/weekly_calendar'); check('Weekly calendar',set(week.day_of_week)==set(range(7)) and week.is_standard_weekend.eq(week.day_of_week.isin([4,5])).all() and week.is_standard_workday.eq(~week.is_standard_weekend).all())
        for k in ['temporal/school_hours','temporal/working_hours','temporal/traffic_peak_hours']:
            d=get(k); check(k+' time intervals',d.start_time.str.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d').all() and d.end_time.str.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d').all() and (d.start_time<=d.end_time).all())
        merged=w[['timestamp','date','day_of_week']].merge(p[['date']],on='date',how='left',validate='many_to_one',indicator=True)
        check('Weather-prayer join',len(merged)==16776 and merged['_merge'].eq('both').all())
        check('Weekday join',set(w.day_of_week).issubset(set(week.day_of_week)))
    run('Temporal audit execution',lambda: (temporal(),True)[1])
    def spatial():
        p=get('geographical/points_of_interest'); z=get('geographical/zone_metadata').set_index('zone_id'); q=get('geographical/zone_poi_profiles').set_index('zone_id')
        check('Zone keys',set(z.index)==set(q.index)==set(p.zone_id)==ZONES)
        check('Zone names',p.zone_id.map(z.zone_name).eq(p.zone_name).all() and z.zone_name.sort_index().equals(q.zone_name.sort_index()))
        check('Zone area',z.area_km2.gt(0).all() and np.allclose(z.area_km2.sort_index(),q.area_km2.sort_index()))
        check('POI identity',p.object_id.eq(p.osm_type+'/'+p.osm_id.astype(str)).all())
        check('POI counts',p.groupby('zone_id').size().sort_index().equals(q.total_unique_osm_objects.sort_index()))
        check('POI density',np.allclose(q.total_unique_osm_objects/q.area_km2,q.poi_density_per_km2,atol=.001,rtol=0))
        check('POI names',p.has_name.eq(p.name.notna()).all())
        flags=[c for c in p if c.startswith('is_') and c!='is_taxi_demand']
        check('Category flags',len(flags)==18 and p[flags].sum(axis=1).eq(p.category_count).all())
        for c in flags:
            check('Category reconciliation '+c,p.groupby('zone_id')[c].sum().sort_index().equals(q[c[3:]+'_count'].sort_index()))
        geo=json.loads((RAW/'geographical/zone_boundaries.geojson').read_text(encoding='utf-8-sig'))
        shapes={f['properties'].get('zone',f['properties'].get('zone_name')):shape(f['geometry']) for f in geo['features']}
        check('Geofence geometry',set(shapes)==set(z.zone_name) and all(g.is_valid and not g.is_empty for g in shapes.values()))
        check('POI within geofence',all(shapes[r.zone_name].covers(Point(r.longitude,r.latitude)) for r in p.itertuples()))
        check('Synthetic boundary flags',z.synthetic_boundary.all() and not z.official_boundary.any() and q.synthetic_boundary.all())
        check('Planned hourly-zone grid',len(get('environmental/hourly_weather'))*len(z)==83880)
    run('Spatial audit execution',lambda: (spatial(),True)[1])
    for detail in ['Current OSM snapshot used only as static scenario context, not historical geography','Single Doha weather grid shared across five zones','Historical traffic and typical schedules are scenario proxies, not measured demand','School schedule is one institution, not all schools','Private workday flag requires semantic clarification','OSM coverage and real-world entity deduplication not verified','Source licenses and redistribution permissions require independent review','Reanalysis is retrospective; operational forecasts must use information available at prediction time']:
        check('Methodological limitation',False,detail,True)
    counts={s:sum(r['status']==s for r in results) for s in ['PASS','WARNING','FAIL']}
    report=dict(generated_at=datetime.now(timezone.utc).isoformat(),technical_status='FAIL' if counts['FAIL'] else 'PASS',source_audit_status='PENDING',publication_ready=False,actual_taxi_demand=False,counts=counts,files_loaded=len(tables),total_rows=sum(map(len,tables.values())),planned_context_rows=83880,checks=results)
    META.mkdir(parents=True,exist_ok=True)
    (META/'data_quality_audit_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame(results).to_csv(META/'data_quality_audit_results.csv',index=False,encoding='utf-8-sig')
    print('\nAUDIT SUMMARY:',json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
    return int(counts['FAIL']>0)

if __name__=='__main__':
    raise SystemExit(main())
