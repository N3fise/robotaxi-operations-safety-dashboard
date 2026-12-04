import pandas as pd

from geofence_engine import geographic_assessment
RISK_PRIORITY = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3
}


def evaluate_vehicle(vehicle):

    risks = []
    odd_violations = []
    missing_checks = []

    def add_risk(name, level, odd=False):
        risks.append({
            "risk_type": name,
            "risk_level": level
        })

        if odd:
            odd_violations.append(name)

    # 1. Speed control
    speed = vehicle.get("speed_kmh")
    max_speed = vehicle.get("max_speed_kmh")

    if pd.isna(speed) or pd.isna(max_speed):
        missing_checks.append("Speed")
    elif speed > max_speed:
        add_risk("Speed Violation", "High", odd=True)

    # 2. Weather control
    weather = vehicle.get("weather_condition")
    allowed_weather = vehicle.get("allowed_weather")

    if pd.isna(weather) or pd.isna(allowed_weather):
        missing_checks.append("Weather")
    else:
        allowed = [
            w.strip().lower()
            for w in str(allowed_weather).split(",")
        ]

        if str(weather).strip().lower() not in allowed:
            add_risk("Weather Violation", "High", odd=True)

    # 3. Road type control
    road_type = vehicle.get("road_type")
    allowed_road = vehicle.get("allowed_road_type")

    if pd.isna(road_type) or pd.isna(allowed_road):
        missing_checks.append("Road Type")
    elif str(road_type).strip().lower() != str(allowed_road).strip().lower():
        add_risk("Road Type Violation", "High", odd=True)

    # 4. Battery control
    battery = vehicle.get("battery_level")
    status = vehicle.get("status")

    if status in ("In Service", "Heading to Pickup") and pd.notna(battery):

        if battery < 10:
            add_risk("Critical Battery", "Critical")

        elif battery < 20:
            add_risk("Low Battery", "Medium")

    # 5. Technical incidents
    incident = str(
        vehicle.get("incident_status", "")
    ).strip().lower()

    if incident == "sensor failure":
        add_risk("Sensor Failure", "Critical")

    elif incident == "technical fault":
        add_risk("Technical Fault", "High")
        
        # 6. Geographic ODD control
    geo_status = geographic_assessment(
        vehicle.get("zone"),
        vehicle.get("latitude"),
        vehicle.get("longitude")
    )

    if geo_status == "Outside":
        add_risk(
            "Geographic ODD Violation",
            "High",
            odd=True
        )

    elif geo_status == "Unknown":
        missing_checks.append("Geographic ODD")

    # ODD assessment
    if odd_violations:
        odd_status = "Violation"

    elif missing_checks:
        odd_status = "Unknown"

    else:
        odd_status = "Compliant"

    # Overall risk classification
    risk_level = max(
        [risk["risk_level"] for risk in risks],
        key=lambda level: RISK_PRIORITY[level],
        default="Low"
    )

    return {
        "risk_level": risk_level,
        "risk_count": len(risks),
        "risk_reasons": "; ".join(
            risk["risk_type"] for risk in risks
        ) or "No detected risk",
        "odd_assessment": odd_status,
        "odd_violation_count": len(odd_violations),
        "odd_violations": "; ".join(odd_violations),
        "missing_checks": "; ".join(missing_checks)
    }


def evaluate_fleet(fleet_df):

    results = fleet_df.apply(
        evaluate_vehicle,
        axis=1
    ).apply(pd.Series)

    return pd.concat(
        [
            fleet_df.reset_index(drop=True),
            results.reset_index(drop=True)
        ],
        axis=1
    )


# Test risk engine
if __name__ == "__main__":

    fleet = pd.read_csv(
        "data/synthetic/robotaxi_fleet.csv"
    )

    evaluated_fleet = evaluate_fleet(fleet)

    print("=" * 55)
    print("ROBOTAXI RISK DETECTION ENGINE")
    print("=" * 55)

    print("\nTotal vehicles:", len(evaluated_fleet))

    print("\nRISK LEVEL DISTRIBUTION")
    print(evaluated_fleet["risk_level"].value_counts())

    print("\nODD ASSESSMENT")
    print(evaluated_fleet["odd_assessment"].value_counts())

    print("\nDETECTED RISKS")

    alerts = evaluated_fleet[
        evaluated_fleet["risk_count"] > 0
    ]

    print(
        alerts[
            [
                "vehicle_id",
                "zone",
                "status",
                "risk_level",
                "risk_reasons"
            ]
        ].to_string(index=False)
    )

    evaluated_fleet.to_csv(
        "data/synthetic/robotaxi_fleet_risk.csv",
        index=False
    )

    print("\nRisk analysis saved successfully.")