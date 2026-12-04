from generate_pickup_routes import load_pickup_routes
import unittest

from route_engine import (
    load_routes,
    position_on_route
)

from simulation_engine import (
    SimulationEngine,
    UPDATE_INTERVAL
)


class TestRouteEngine(unittest.TestCase):

    def setUp(self):

        self.service_routes = {
            r["route_id"]: r
            for r in load_routes()
        }

        self.pickup_routes = {
            r["route_id"]: r
            for r in load_pickup_routes()
        }

        self.routes = {
            **self.service_routes,
            **self.pickup_routes
        }

        self.engine = SimulationEngine()

    def test_01_route_count(self):

        self.assertEqual(
            len(self.service_routes), 20
        )

        self.assertEqual(
            len(self.pickup_routes), 20
        )

        self.assertEqual(
            len(self.routes), 40
        )

    def test_02_route_geometry(self):

        for route in self.routes.values():

            self.assertGreater(
                len(route["coordinates"]), 1
            )

            self.assertGreater(
                route["geometry_distance_m"], 0
            )

    def test_03_route_start(self):

        for route in self.routes.values():

            position = position_on_route(route, 0)

            self.assertEqual(
                position["progress_pct"], 0
            )

            self.assertFalse(position["arrived"])

    def test_04_route_destination(self):

        for route in self.routes.values():

            position = position_on_route(
                route,
                route["geometry_distance_m"]
            )

            self.assertAlmostEqual(
                position["progress_pct"], 100
            )

            self.assertTrue(position["arrived"])

    
    def test_05_vehicle_route_assignment(self):

        fleet = self.engine.get_snapshot()

        vehicles = fleet[
            fleet["status"] == "In Service"
        ]

        self.assertEqual(len(vehicles), 26)

        self.assertTrue(
            vehicles["route_id"].isin(
                self.routes.keys()
            ).all()
        )

        self.assertEqual(
            vehicles["zone"].nunique(), 5
        )

        for _, vehicle in vehicles.iterrows():

            route = self.routes[
                vehicle["route_id"]
            ]

            self.assertEqual(
                vehicle["zone"],
                route["zone"]
            )

        stationary = fleet[
            fleet["status"] != "In Service"
        ]

        self.assertTrue(
            stationary["route_id"].eq("").all()
        )

    def test_06_route_progress(self):

        before = self.engine.get_snapshot()

        self.engine.start()
        self.engine.step()

        after = self.engine.get_snapshot()

        routed = before[
            before["route_id"] != ""
        ]

        self.assertGreater(len(routed), 0)

        for idx, vehicle in routed.iterrows():

            self.assertGreaterEqual(
                after.at[idx, "route_distance_m"],
                vehicle["route_distance_m"]
            )

        self.assertTrue(
            (
                after.loc[routed.index, "route_distance_m"]
                > routed["route_distance_m"]
            ).any()
        )

    def test_07_vehicle_on_route(self):

        self.engine.start()

        for _ in range(10):

            self.engine.step()

            fleet = self.engine.get_snapshot()

            routed = fleet[
                fleet["route_id"] != ""
            ]

            self.assertGreater(len(routed), 0)

            for _, vehicle in routed.iterrows():

                route = self.routes[
                    vehicle["route_id"]
                ]

                expected = position_on_route(
                    route,
                    vehicle["route_distance_m"]
                )

                self.assertAlmostEqual(
                    vehicle["latitude"],
                    expected["latitude"],
                    places=7
                )

                self.assertAlmostEqual(
                    vehicle["longitude"],
                    expected["longitude"],
                    places=7
                )

    def test_08_stationary_vehicles(self):

        before = self.engine.get_snapshot()

        self.engine.start()
        self.engine.step()

        after = self.engine.get_snapshot()

        stationary = before[
            before["status"] != "In Service"
        ]

        for idx, vehicle in stationary.iterrows():

            self.assertEqual(
                vehicle["latitude"],
                after.at[idx, "latitude"]
            )

            self.assertEqual(
                vehicle["longitude"],
                after.at[idx, "longitude"]
            )

    def test_09_route_reset(self):

        initial = self.engine.get_snapshot()

        self.engine.start()

        for _ in range(5):
            self.engine.step()

        self.engine.reset()

        restored = self.engine.get_snapshot()

        self.assertTrue(
            initial.equals(restored)
        )

    def test_10_arrival_behavior(self):

        fleet = self.engine.fleet

        idx = fleet[
            fleet["route_id"] != ""
        ].index[0]

        route = self.routes[
            fleet.at[idx, "route_id"]
        ]

        total = route["geometry_distance_m"]

        position = position_on_route(
            route, total - 1
        )

        fleet.at[idx, "route_distance_m"] = total - 1
        fleet.at[idx, "latitude"] = position["latitude"]
        fleet.at[idx, "longitude"] = position["longitude"]
        fleet.at[idx, "route_progress_pct"] = position["progress_pct"]
        fleet.at[idx, "heading"] = position["heading"]
        fleet.at[idx, "speed_kmh"] = 30.0

        previous_trips = fleet.at[idx, "completed_trips"]

        self.engine.start()
        self.engine.step()

        vehicle = self.engine.get_snapshot().loc[idx]

        self.assertEqual(
            vehicle["status"], "Available"
        )

        self.assertEqual(
            vehicle["speed_kmh"], 0
        )

        self.assertAlmostEqual(
            vehicle["route_progress_pct"], 100
        )

        self.assertEqual(
            vehicle["completed_trips"],
            previous_trips + 1
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
