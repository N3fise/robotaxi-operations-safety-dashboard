import json
import unittest
from pathlib import Path
from geofence_engine import geographic_assessment, load_geofences

class GeofenceTests(unittest.TestCase):
    def test_five_zones(self):
        self.assertEqual(len(load_geofences()['features']),5)
    def test_all_route_points_and_midpoints(self):
        for name in ('all_zone_routes.json','pickup_routes.json'):
            routes=json.loads((Path(__file__).parent/'data'/'routes'/name).read_text(encoding='utf-8-sig'))['routes']
            self.assertEqual(len(routes),20)
            for r in routes:
                points=r['coordinates']
                for lat,lon in points:
                    self.assertEqual(geographic_assessment(r['zone'],lat,lon),'Inside',r['route_id'])
                for a,b in zip(points,points[1:]):
                    self.assertEqual(geographic_assessment(r['zone'],(a[0]+b[0])/2,(a[1]+b[1])/2),'Inside')
    def test_boundary_and_outside(self):
        for f in load_geofences()['features']:
            zone=f['properties']['zone']; lon,lat=f['geometry']['coordinates'][0][0]
            self.assertEqual(geographic_assessment(zone,lat,lon),'Inside')
            self.assertEqual(geographic_assessment(zone,lat-.01,lon),'Outside')
    def test_unknown(self):
        for lat,lon in [(None,51),('',51),(float('nan'),51),(91,51)]:
            self.assertEqual(geographic_assessment('West Bay',lat,lon),'Unknown')
        self.assertEqual(geographic_assessment('Missing',25,51),'Unknown')

if __name__=='__main__': unittest.main(verbosity=2)
