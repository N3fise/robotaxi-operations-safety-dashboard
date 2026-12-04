import unittest

from risk_engine import evaluate_vehicle
from geofence_engine import (
    load_geofences,
    geographic_assessment
)


class TestRiskEngine(unittest.TestCase):

    def setUp(self):

        feature = next(
            f for f in load_geofences()["features"]
            if f["properties"]["zone"] == "West Bay"
        )

        ring = feature["geometry"]["coordinates"][0]
        longitudes, latitudes = zip(*ring)

        self.latitude = (
            min(latitudes) + max(latitudes)
        ) / 2

        self.longitude = (
            min(longitudes) + max(longitudes)
        ) / 2

        self.outside_longitude = min(longitudes) - 0.002

        self.assertEqual(
            geographic_assessment(
                "West Bay",
                self.latitude,
                self.longitude
            ),
            "Inside"
        )

        self.base_vehicle = {
            "speed_kmh": 40,
            "max_speed_kmh": 60,
            "weather_condition": "Clear",
            "allowed_weather": "Clear, Cloudy",
            "road_type": "Urban Road",
            "allowed_road_type": "Urban Road",
            "battery_level": 70,
            "status": "In Service",
            "incident_status": "None",
            "zone": "West Bay",
            "latitude": self.latitude,
            "longitude": self.longitude
        }

    def check_risk(self, changes, expected_risk, expected_odd):

        vehicle = self.base_vehicle.copy()
        vehicle.update(changes)

        result = evaluate_vehicle(vehicle)

        self.assertEqual(
            result["risk_level"],
            expected_risk
        )

        self.assertEqual(
            result["odd_assessment"],
            expected_odd
        )

        return result

    def test_01_normal_operation(self):
        self.check_risk({}, "Low", "Compliant")

    def test_02_speed_violation(self):
        self.check_risk(
            {"speed_kmh": 85},
            "High", "Violation"
        )

    def test_03_adverse_weather(self):
        self.check_risk(
            {"weather_condition": "Sandstorm"},
            "High", "Violation"
        )

    def test_04_unauthorized_road(self):
        self.check_risk(
            {"road_type": "Highway"},
            "High", "Violation"
        )

    def test_05_low_battery(self):
        self.check_risk(
            {"battery_level": 15},
            "Medium", "Compliant"
        )

    def test_06_critical_battery(self):
        self.check_risk(
            {"battery_level": 5},
            "Critical", "Compliant"
        )

    def test_07_sensor_failure(self):
        self.check_risk(
            {"incident_status": "Sensor Failure"},
            "Critical", "Compliant"
        )

    def test_08_technical_fault(self):
        self.check_risk(
            {"incident_status": "Technical Fault"},
            "High", "Compliant"
        )

    def test_09_multiple_risks(self):
        self.check_risk(
            {
                "speed_kmh": 90,
                "weather_condition": "Sandstorm",
                "battery_level": 5
            },
            "Critical", "Violation"
        )

    def test_10_missing_weather(self):
        self.check_risk(
            {"weather_condition": None},
            "Low", "Unknown"
        )

    def test_11_geographic_violation(self):

        result = self.check_risk(
            {"longitude": self.outside_longitude},
            "High", "Violation"
        )

        self.assertIn(
            "Geographic ODD Violation",
            result["risk_reasons"]
        )

    def test_12_missing_location(self):

        result = self.check_risk(
            {"latitude": None, "longitude": None},
            "Low", "Unknown"
        )

        self.assertIn(
            "Geographic ODD",
            result["missing_checks"]
        )

    def test_13_unknown_zone(self):
        self.check_risk(
            {"zone": "Unknown Zone"},
            "Low", "Unknown"
        )

    def test_14_pickup_low_battery(self):
        self.check_risk(
            {
                "status": "Heading to Pickup",
                "battery_level": 15
            },
            "Medium", "Compliant"
        )

    def test_15_violation_priority(self):
        self.check_risk(
            {
                "speed_kmh": 90,
                "latitude": None
            },
            "High", "Violation"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)