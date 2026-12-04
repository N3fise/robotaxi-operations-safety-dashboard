import json
import math
from pathlib import Path
from functools import lru_cache

PATH = Path(__file__).resolve().parent/'data'/'odd'/'geofences.geojson'

@lru_cache(maxsize=1)
def load_geofences():
    return json.loads(PATH.read_text(encoding='utf-8'))

def geographic_assessment(zone, latitude, longitude):
    try:
        lat, lon = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return 'Unknown'
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return 'Unknown'
    try:
        features = load_geofences()['features']
    except (OSError, ValueError, KeyError):
        return 'Unknown'
    for feature in features:
        if feature['properties']['zone'] == zone:
            ring = feature['geometry']['coordinates'][0]
            xs, ys = zip(*ring)
            return 'Inside' if min(xs) <= lon <= max(xs) and min(ys) <= lat <= max(ys) else 'Outside'
    return 'Unknown'
