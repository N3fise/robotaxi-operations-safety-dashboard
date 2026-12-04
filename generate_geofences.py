import json
import math
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
BUFFER_M = 350

def generate():
    zones = defaultdict(list)
    for name in ('all_zone_routes.json', 'pickup_routes.json'):
        data = json.loads((ROOT / 'data' / 'routes' / name).read_text(encoding='utf-8-sig'))
        for route in data['routes']:
            zones[route['zone']].extend(route['coordinates'])
    features = []
    for zone, points in sorted(zones.items()):
        lat = sum(p[0] for p in points)/len(points)
        dy = BUFFER_M / 111320
        dx = BUFFER_M / (111320 * math.cos(math.radians(lat)))
        south = min(p[0] for p in points)-dy
        north = max(p[0] for p in points)+dy
        west = min(p[1] for p in points)-dx
        east = max(p[1] for p in points)+dx
        ring = [[west,south],[east,south],[east,north],[west,north],[west,south]]
        features.append({'type':'Feature','properties':{'zone':zone,'synthetic':True,'official':False,'buffer_m_approx':BUFFER_M,'method':'Buffered route bounding rectangle'},'geometry':{'type':'Polygon','coordinates':[ring]}})
    result = {'type':'FeatureCollection','features':features}
    path = ROOT/'data'/'odd'/'geofences.geojson'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Generated {len(features)} synthetic geofences: {path}')
    return result

if __name__ == '__main__':
    generate()
