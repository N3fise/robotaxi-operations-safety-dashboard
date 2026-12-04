from pathlib import Path
import json
import pandas as pd
import streamlit.components.v1 as components
from route_engine import load_routes
from geofence_engine import load_geofences, geographic_assessment

_map = components.declare_component("robotaxi_event_map_v5", path=str(Path(__file__).parent / "live_map_frontend"))


def prepare_events(events):
    if events is None or events.empty or not {"latitude", "longitude"}.issubset(events.columns):
        return []
    data = events.copy()
    for col in ("latitude", "longitude"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.loc[data.latitude.between(-90, 90) & data.longitude.between(-180, 180)]
    return json.loads(data.to_json(orient="records"))


def render_live_map(fleet, *, zone, running, tick, interval, routes=None,
                    events=None, key="robotaxi_event_map_v5", event_only=False):
    fields = ["vehicle_id", "latitude", "longitude", "zone", "status", "risk_level", "risk_reasons", "odd_assessment", "speed_kmh", "battery_level", "route_id", "route_distance_m", "route_progress_pct", "heading", "passenger_count"]
    records = [] if fleet is None else json.loads(fleet[fields].to_json(orient="records"))
    for vehicle in records:
        vehicle["geographic_odd"] = geographic_assessment(vehicle["zone"], vehicle["latitude"], vehicle["longitude"])
    if routes is None:
        routes = {route["route_id"]: route for route in load_routes()}
    return _map(vehicles=records, routes=routes, geofences=load_geofences(),
                events=prepare_events(events), event_only=event_only, zone=zone,
                running=running, tick=tick, interval=interval, key=key, default=None)
