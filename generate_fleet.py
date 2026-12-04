
import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible simulation
rng = np.random.default_rng(42)

# Output directory
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "data" / "synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. HYPOTHETICAL OPERATING ZONES
# --------------------------------------------------

zones = {
    "West Bay": (25.326, 51.532, 12),
    "The Pearl": (25.369, 51.551, 10),
    "Lusail": (25.419, 51.490, 10),
    "Msheireb": (25.285, 51.526, 10),
    "Education City": (25.313, 51.438, 8)
}

# --------------------------------------------------
# 2. FLEET STATUS DISTRIBUTION
# --------------------------------------------------

statuses = (
    ["In Service"] * 26
    + ["Available"] * 12
    + ["Charging"] * 6
    + ["Maintenance"] * 4
    + ["Out of Service"] * 2
)

rng.shuffle(statuses)

# --------------------------------------------------
# 3. GENERATE VEHICLES
# --------------------------------------------------

vehicles = []
vehicle_number = 1

for zone, (lat, lon, count) in zones.items():

    for _ in range(count):

        status = statuses[vehicle_number - 1]

        # Approximate simulated positions
        latitude = lat + rng.uniform(-0.003, 0.003)
        longitude = lon + rng.uniform(-0.003, 0.003)

        # Battery and speed based on vehicle status
        if status == "In Service":
            battery = int(rng.integers(25, 96))
            speed = int(rng.integers(15, 56))
            passengers = int(rng.integers(1, 5))

        elif status == "Available":
            battery = int(rng.integers(35, 101))
            speed = 0
            passengers = 0

        elif status == "Charging":
            battery = int(rng.integers(5, 41))
            speed = 0
            passengers = 0

        else:
            battery = int(rng.integers(10, 91))
            speed = 0
            passengers = 0

        # Simulated daily performance
        trips = int(rng.integers(5, 31))

        if status in ["Maintenance", "Out of Service"]:
            trips = int(rng.integers(0, 8))

        distance = round(
            trips * rng.uniform(4, 9), 2
        )

        revenue = round(
            trips * rng.uniform(12, 25), 2
        )

        # Hypothetical ODD rules
        max_speed = 60
        weather = "Clear"
        road_type = "Urban Road"
        operating_hours = "06:00 - 23:00"

        incident = "None"

        if status == "Out of Service":
            incident = "Technical Fault"

        # Partial ODD compliance check
        odd_compliance = (
            "Compliant"
            if speed <= max_speed
            and weather in ["Clear", "Cloudy"]
            and road_type == "Urban Road"
            else "Violation"
        )

        vehicles.append({
            "vehicle_id": f"KARWA-{vehicle_number:03d}",
            "vehicle_model": "Concept Robotaxi",
            "zone": zone,
            "latitude": round(latitude, 6),
            "longitude": round(longitude, 6),
            "status": status,
            "battery_level": battery,
            "speed_kmh": speed,
            "passenger_count": passengers,
            "completed_trips": trips,
            "distance_km": distance,
            "revenue_qar": revenue,
            "max_speed_kmh": max_speed,
            "weather_condition": weather,
            "allowed_weather": "Clear, Cloudy",
            "road_type": road_type,
            "allowed_road_type": "Urban Road",
            "operating_hours": operating_hours,
            "odd_compliance": odd_compliance,
            "incident_status": incident,
            "data_source": "Synthetic Simulation"
        })

        vehicle_number += 1

# --------------------------------------------------
# 4. CREATE DATAFRAME
# --------------------------------------------------

fleet = pd.DataFrame(vehicles)

# --------------------------------------------------
# 5. SAVE DATA
# --------------------------------------------------

output_path = OUTPUT_DIR / "robotaxi_fleet.csv"

fleet.to_csv(output_path, index=False)

# --------------------------------------------------
# 6. VALIDATION
# --------------------------------------------------

print("=" * 50)
print("ROBOTAXI FLEET SIMULATION")
print("=" * 50)

print("\nTotal vehicles:", len(fleet))
print("Total columns:", len(fleet.columns))
print("Missing values:", fleet.isna().sum().sum())
print("Unique vehicle IDs:", fleet["vehicle_id"].nunique())

print("\nFleet Status Distribution:")
print(fleet["status"].value_counts())

print("\nOperating Zone Distribution:")
print(fleet["zone"].value_counts())

print("\nODD Compliance:")
print(fleet["odd_compliance"].value_counts())

print("\nFirst 5 Vehicles:")
print(fleet.head())

print("\nFile saved successfully:")
print(output_path)
