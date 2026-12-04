import pandas as pd

from geofence_engine import geographic_assessment


def calculate_geographic_metrics(fleet):

    evaluated = fleet.copy()

    evaluated["geographic_odd"] = evaluated.apply(
        lambda vehicle: geographic_assessment(
            vehicle.get("zone"),
            vehicle.get("latitude"),
            vehicle.get("longitude")
        ),
        axis=1
    )

    total = len(evaluated)

    inside = int(
        evaluated["geographic_odd"].eq("Inside").sum()
    )

    outside = int(
        evaluated["geographic_odd"].eq("Outside").sum()
    )

    unknown = total - inside - outside

    compliance_rate = (
        inside / total * 100 if total else None
    )

    coverage_rate = (
        (inside + outside) / total * 100
        if total else None
    )

    return {
        "total_vehicles": total,
        "inside": inside,
        "outside": outside,
        "unknown": unknown,
        "compliance_rate": compliance_rate,
        "coverage_rate": coverage_rate,
        "fleet": evaluated
    }


def calculate_zone_metrics(fleet):

    rows = []

    for zone, group in fleet.groupby(
        "zone", dropna=False
    ):

        metrics = calculate_geographic_metrics(group)

        rows.append({
            "Operating Zone": zone,
            "Total Vehicles": metrics["total_vehicles"],
            "Inside ODD": metrics["inside"],
            "Outside ODD": metrics["outside"],
            "Unknown": metrics["unknown"],
            "Compliance (%)": round(
                metrics["compliance_rate"], 2
            )
        })

    return pd.DataFrame(rows)