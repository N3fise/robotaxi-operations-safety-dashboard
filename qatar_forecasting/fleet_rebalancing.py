"""Offline, synthetic-only fleet capacity allocation replay.

From the repository root:
    python -m qatar_forecasting.fleet_rebalancing

Uses frozen h1 calendar/static and historical-mean test predictions.
Does NOT dispatch vehicles, approve ODD movement, or simulate actual trips.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .select_models import ROOT, EVAL, MANIFEST, require, sha256, read_json, write_json, relative

FINAL_REPORT = EVAL / "final_test" / "final_test_report.json"
PREDICTIONS = EVAL / "final_test" / "final_test_predictions.parquet"
FLEET = ROOT / "data" / "synthetic" / "robotaxi_fleet.csv"
OUT = EVAL / "fleet_rebalancing"
STRATEGIES = ("static", "historical", "predictive", "constrained_predictive")
MODE = "calendar_static"
HORIZON = 1


def normalized(series):
    return series.astype(str).str.strip().str.casefold()


def load_fleet_snapshot(zones):
    # Reassess the existing synthetic fleet via the project's current risk engine.
    # Reading this snapshot is the only integration with the original engine.
    from simulation_engine import load_initial_fleet

    fleet = load_initial_fleet().copy()
    required = {"vehicle_id", "zone", "status", "risk_level", "odd_compliance"}
    require(required <= set(fleet.columns),
            f"Fleet schema missing columns: {sorted(required - set(fleet.columns))}")
    require(len(fleet) == 50, f"Expected original 50-vehicle scenario, got {len(fleet)}")
    require(not fleet["vehicle_id"].duplicated().any(), "Duplicate vehicle IDs")
    require(not fleet[list(required)].isna().any().any(), "Missing fleet fields")
    require(fleet["vehicle_id"].astype(str).str.strip().ne("").all(), "Blank vehicle ID")
    require(set(fleet["zone"]) == set(zones), "Fleet zones do not match forecast zones")
    available = normalized(fleet["status"]).eq("available")
    compliant = normalized(fleet["odd_compliance"]).eq("compliant")
    low_risk = normalized(fleet["risk_level"]).eq("low")
    eligible = available & compliant & low_risk
    snapshot = fleet[["vehicle_id", "zone", "status", "risk_level", "odd_compliance"]].copy()
    snapshot["eligible_for_planning"] = eligible
    snapshot["synthetic_only"] = True
    inventory = pd.DataFrame({
        "zone_name": zones,
        "total_vehicles": [int(fleet["zone"].eq(z).sum()) for z in zones],
        "available_vehicles": [int((fleet["zone"].eq(z) & available).sum()) for z in zones],
        "eligible_vehicles": [int((fleet["zone"].eq(z) & eligible).sum()) for z in zones],
    })
    initial = inventory["eligible_vehicles"].to_numpy(dtype=int)
    require(initial.sum() > 0, "No Available + Low + Compliant vehicles in snapshot")
    return snapshot, inventory, initial


def load_frozen_forecasts():
    manifest = read_json(MANIFEST)
    report = read_json(FINAL_REPORT)
    require(manifest.get("validation_status") == "PASS" and
            report.get("validation_status") == "PASS" and report.get("test_evaluated") is True,
            "Final test evaluation must pass first")
    require(report.get("synthetic_only") is True and manifest.get("synthetic_only") is True,
            "Only synthetic-demand artifacts are supported")
    require(sha256(MANIFEST) == report["selection_manifest_sha256"], "Selection manifest changed")
    matches = [s for s in manifest["selected_models"]
               if s["mode"] == MODE and int(s["horizon"]) == HORIZON]
    require(len(matches) == 1, "Missing selected h1 calendar/static task")
    selected = matches[0]
    require(selected["model"] == "catboost", "Expected frozen CatBoost selection")
    prediction_path = relative(PREDICTIONS)
    artifacts = [a for a in report["artifacts"] if a["file"] == prediction_path]
    require(len(artifacts) == 1, "Prediction artifact missing from report")
    require(sha256(PREDICTIONS) == artifacts[0]["sha256"], "Final predictions changed")

    columns = ["mode", "horizon", "split", "role", "model", "version", "origin_timestamp",
               "target_timestamp", "zone_id", "zone_name", "target_demand", "prediction",
               "synthetic_only", "operational_forecast"]
    data = pd.read_parquet(PREDICTIONS, columns=columns,
                           filters=[("mode", "==", MODE), ("horizon", "==", HORIZON)])
    require(data["mode"].eq(MODE).all() and data["horizon"].eq(HORIZON).all(),
            "Unexpected forecast mode/horizon")
    require(data["split"].eq("test").all(), "Unexpected evaluation split")
    require(data["synthetic_only"].eq(True).all() and
            data["operational_forecast"].eq(False).all(), "Unexpected data provenance")
    for col in ("origin_timestamp", "target_timestamp"):
        data[col] = pd.to_datetime(data[col], errors="raise")
    keys = ["origin_timestamp", "target_timestamp", "zone_id", "zone_name"]
    model = data.loc[data["role"].eq("selected")].copy()
    hist = data.loc[data["role"].eq("reference") & data["model"].eq("historical_mean")].copy()
    require(len(model) == len(hist) == selected["split_counts"]["test"], "Test row count mismatch")
    require(model["model"].eq(selected["model"]).all() and
            model["version"].eq(selected["version"]).all(), "Selected checkpoint mismatch")
    for frame in (model, hist):
        require(not frame[keys].isna().any().any(), "Missing prediction keys")
        require(not frame.duplicated(keys).any(), "Duplicate prediction keys")
        numeric = frame[["target_demand", "prediction"]].to_numpy(dtype=float)
        require(np.isfinite(numeric).all() and np.all(numeric >= 0), "Invalid forecast or demand")
        require(frame["target_timestamp"].sub(frame["origin_timestamp"]).eq(
            pd.Timedelta(hours=HORIZON)).all(), "Incorrect forecast horizon")
    order = ["target_timestamp", "zone_name", "zone_id", "origin_timestamp"]
    model = model.sort_values(order).reset_index(drop=True)
    hist = hist.sort_values(order).reset_index(drop=True)
    require(model[keys + ["target_demand"]].equals(hist[keys + ["target_demand"]]),
            "Reference and predictive policies have different targets")
    require(model.groupby("zone_id")["zone_name"].nunique().eq(1).all() and
            model.groupby("zone_name")["zone_id"].nunique().eq(1).all(), "Inconsistent zone mapping")
    zones = sorted(model["zone_name"].unique())
    require(len(zones) == 5, "Expected five zones")
    panels = model.groupby("target_timestamp")["zone_name"].agg(["size", "nunique"])
    require(panels["size"].eq(5).all() and panels["nunique"].eq(5).all(),
            "Incomplete five-zone hourly panels")
    timestamps = panels.index.sort_values()
    require(len(timestamps) > 0 and
            (len(timestamps) == 1 or timestamps.to_series().diff().dropna().eq(
                pd.Timedelta(hours=1)).all()), "Test replay has discontinuous hour panels")
    actual = model["target_demand"].to_numpy(dtype=float)
    require(np.all(actual == np.floor(actual)), "Actual synthetic target must be integer counts")
    replay = model[keys + ["target_demand", "prediction"]].rename(
        columns={"prediction": "catboost_forecast"})
    replay["historical_forecast"] = hist["prediction"].to_numpy(dtype=float)
    return replay, zones, report


def allocate(forecast, previous, floor, capacity):
    """Exact discrete greedy allocation for separable concave potential coverage.

    Maximizes sum(min(expected requests, capacity * allocated vehicles)).
    On equal marginal gain, favor retaining a vehicle in its previous zone,
    then the greatest remaining expected shortfall, then stable zone order.
    """
    forecast = np.asarray(forecast, dtype=float)
    current = np.asarray(previous, dtype=int)
    allocation = np.asarray(floor, dtype=int).copy()
    for _ in range(int(current.sum() - allocation.sum())):
        residual = np.maximum(forecast - capacity * allocation, 0.0)
        gain = np.minimum(residual, capacity)
        zone = max(range(len(allocation)), key=lambda i: (
            round(float(gain[i]), 12), int(allocation[i] < current[i]),
            float(residual[i]), -i))
        allocation[zone] += 1
    return allocation


def constrained_allocate(forecast, previous, floor, capacity, max_moves):
    """Improve predicted coverable demand via count transfers, with a move cap.

    A 'move' is a virtual reassignment of one vehicle's capacity.
    No actual route, vehicle ID, departure time or driving instruction is issued.
    """
    allocation = np.asarray(previous, dtype=int).copy()
    forecast = np.asarray(forecast, dtype=float)
    for _ in range(max_moves):
        best = None
        for donor in range(len(allocation)):
            if allocation[donor] <= floor[donor]:
                continue
            loss = min(forecast[donor], capacity * allocation[donor]) - min(
                forecast[donor], capacity * (allocation[donor] - 1))
            for recipient in range(len(allocation)):
                if donor == recipient:
                    continue
                gain = min(forecast[recipient], capacity * (allocation[recipient] + 1)) - min(
                    forecast[recipient], capacity * allocation[recipient])
                benefit = float(gain - loss)
                key = (round(benefit, 12), -donor, -recipient)
                if benefit > 1e-9 and (best is None or key > best[0]):
                    best = (key, donor, recipient)
        if best is None:
            break
        _, donor, recipient = best
        allocation[donor] -= 1
        allocation[recipient] += 1
    return allocation


def replay_policies(replay, zones, initial, capacity=2, max_moves=2):
    budget = int(initial.sum())
    # Keep one vehicle in zones initially represented in the eligible pool.
    # If a zone initially has none, its floor is zero, not fabricated supply.
    floor = np.minimum(initial, 1)
    previous = {name: initial.copy() for name in STRATEGIES}
    hourly, zone_rows = [], []
    for time, panel in replay.groupby("target_timestamp", sort=True):
        panel = panel.set_index("zone_name").reindex(zones)
        require(not panel.isna().any().any(), f"Invalid replay panel: {time}")
        actual = panel["target_demand"].to_numpy(dtype=int)
        forecast = panel["catboost_forecast"].to_numpy(dtype=float)
        hist = panel["historical_forecast"].to_numpy(dtype=float)
        # Allocation receives predictions only; actual is used below for scoring.
        allocations = {
            "static": initial.copy(),
            "historical": allocate(hist, previous["historical"], floor, capacity),
            "predictive": allocate(forecast, previous["predictive"], floor, capacity),
            "constrained_predictive": constrained_allocate(
                forecast, previous["constrained_predictive"], floor, capacity, max_moves),
        }
        for strategy, allocated in allocations.items():
            require(np.issubdtype(allocated.dtype, np.integer), "Non-integer allocation")
            require(int(allocated.sum()) == budget and np.all(allocated >= floor),
                    f"Fleet conservation or zone floor failed: {strategy}")
            moved_out = np.maximum(previous[strategy] - allocated, 0)
            moved_in = np.maximum(allocated - previous[strategy], 0)
            moves = int(moved_out.sum())
            require(moves == int(moved_in.sum()), "Reassignment conservation failed")
            if strategy == "static":
                require(moves == 0, "Static strategy moved vehicles")
            if strategy == "constrained_predictive":
                require(moves <= max_moves, "Exceeded hourly reassignment cap")
            slots = allocated * capacity
            coverable = np.minimum(actual, slots)
            uncovered = actual - coverable
            idle_slots = slots - coverable
            require(np.all(uncovered >= 0) and np.all(idle_slots >= 0), "Invalid coverage math")
            require(np.all(coverable + uncovered == actual), "Demand is not conserved")
            require(np.all(coverable + idle_slots == slots), "Capacity is not conserved")
            totals = dict(strategy=strategy, target_timestamp=time,
                          origin_timestamp=panel["origin_timestamp"].iloc[0],
                          allocated_vehicles=budget, synthetic_demand=int(actual.sum()),
                          potential_capacity=int(slots.sum()), potential_covered=int(coverable.sum()),
                          uncovered_requests=int(uncovered.sum()), unused_capacity=int(idle_slots.sum()),
                          virtual_reassignments=moves, synthetic_only=True)
            hourly.append(totals)
            basis = hist if strategy == "historical" else forecast
            for i, zone in enumerate(zones):
                zone_rows.append(dict(strategy=strategy, target_timestamp=time, zone_name=zone,
                    zone_id=panel.iloc[i]["zone_id"], origin_timestamp=panel.iloc[i]["origin_timestamp"],
                    initial_eligible_vehicles=int(initial[i]), min_allocated_vehicles=int(floor[i]),
                    allocated_vehicles=int(allocated[i]), virtual_in=int(moved_in[i]),
                    virtual_out=int(moved_out[i]), synthetic_demand=int(actual[i]),
                    prediction_used=float(basis[i]) if strategy != "static" else None,
                    catboost_forecast=float(forecast[i]), historical_forecast=float(hist[i]),
                    potential_capacity=int(slots[i]), potential_covered=int(coverable[i]),
                    uncovered_requests=int(uncovered[i]), unused_capacity=int(idle_slots[i]),
                    synthetic_only=True))
            previous[strategy] = allocated.copy()
    return pd.DataFrame(hourly), pd.DataFrame(zone_rows)


def ratio(n, d):
    return 100.0 * n / d if d > 0 else None


def summarize(hourly):
    results = []
    for strategy in STRATEGIES:
        rows = hourly[hourly["strategy"].eq(strategy)]
        demand = int(rows["synthetic_demand"].sum())
        covered = int(rows["potential_covered"].sum())
        slots = int(rows["potential_capacity"].sum())
        total_moves = int(rows["virtual_reassignments"].sum())
        results.append(dict(strategy=strategy, hours=len(rows), total_synthetic_demand=demand,
            total_potential_capacity=slots, total_potential_covered=covered,
            total_uncovered_requests=int(rows["uncovered_requests"].sum()),
            total_unused_capacity=int(rows["unused_capacity"].sum()),
            potential_coverage_pct=ratio(covered, demand),
            capacity_utilization_proxy_pct=ratio(covered, slots),
            total_virtual_reassignments=total_moves, mean_virtual_reassignments_per_hour=total_moves/len(rows)))
    df = pd.DataFrame(results)
    static = df.loc[df["strategy"].eq("static")].iloc[0]
    historical = df.loc[df["strategy"].eq("historical")].iloc[0]
    df["additional_potential_covered_vs_static"] = (
        df["total_potential_covered"] - int(static["total_potential_covered"]))
    df["additional_potential_covered_vs_historical"] = (
        df["total_potential_covered"] - int(historical["total_potential_covered"]))
    df["uncovered_reduction_vs_static_pct"] = (
        100 * (static["total_uncovered_requests"] - df["total_uncovered_requests"]) /
        static["total_uncovered_requests"] if static["total_uncovered_requests"] > 0 else np.nan)
    return df


def run(capacity=2, max_moves=2):
    require(capacity >= 1 and max_moves >= 0, "Capacity must be positive and move limit non-negative")
    replay, zones, final = load_frozen_forecasts()
    snapshot, inventory, initial = load_fleet_snapshot(zones)
    print("Eligible synthetic planning pool:", int(initial.sum()), "of", len(snapshot), flush=True)
    print(inventory.to_string(index=False), flush=True)
    hourly, zone_rows = replay_policies(replay, zones, initial, capacity, max_moves)
    summary = summarize(hourly)
    zone_summary = zone_rows.groupby(["strategy", "zone_name"], as_index=False).agg(
        mean_allocated_vehicles=("allocated_vehicles", "mean"),
        total_synthetic_demand=("synthetic_demand", "sum"),
        total_potential_covered=("potential_covered", "sum"),
        total_uncovered_requests=("uncovered_requests", "sum"),
        total_unused_capacity=("unused_capacity", "sum"),
        total_virtual_in=("virtual_in", "sum"), total_virtual_out=("virtual_out", "sum"),
    )
    zone_summary["potential_coverage_pct"] = np.where(zone_summary["total_synthetic_demand"] > 0,
        100 * zone_summary["total_potential_covered"] / zone_summary["total_synthetic_demand"], np.nan)
    require(hourly.groupby("strategy")["synthetic_demand"].sum().nunique() == 1,
            "Strategies did not see identical synthetic demand")
    require(hourly.groupby("strategy")["potential_capacity"].sum().nunique() == 1,
            "Strategies did not have identical total capacity")
    require(len(hourly) == 4 * len(replay) // 5 and len(zone_rows) == 4 * len(replay),
            "Incomplete strategy replay")
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "eligible_fleet_snapshot.csv": snapshot, "fleet_zone_inventory.csv": inventory,
        "rebalancing_hourly.csv": hourly, "rebalancing_zone_hour.csv": zone_rows,
        "rebalancing_summary.csv": summary, "rebalancing_zone_summary.csv": zone_summary,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUT / filename, index=False, encoding="utf-8-sig")
    filenames = list(outputs)

    import plotly.express as px
    chart_summary = summary.copy()
    chart_summary["strategy"] = pd.Categorical(chart_summary["strategy"],
                                               categories=list(STRATEGIES), ordered=True)
    fig = px.bar(chart_summary, x="strategy", y="potential_coverage_pct", color="strategy",
                 title="Potential synthetic request coverage — offline capacity replay",
                 labels={"potential_coverage_pct": "Potential coverage (%)"})
    fig.update_layout(showlegend=False)
    fig.update_yaxes(range=[0,100])
    fig.write_html(OUT / "01_strategy_coverage.html", include_plotlyjs="directory")
    filenames.append("01_strategy_coverage.html")
    fig = px.bar(chart_summary, x="strategy", y="total_virtual_reassignments", color="strategy",
                 title="Virtual capacity reassignments — not actual vehicle trips",
                 labels={"total_virtual_reassignments": "Virtual reassignments"})
    fig.update_layout(showlegend=False)
    fig.write_html(OUT / "02_reassignment_tradeoff.html", include_plotlyjs="directory")
    filenames.append("02_reassignment_tradeoff.html")
    fig = px.bar(zone_summary, x="zone_name", y="potential_coverage_pct", color="strategy",
                 barmode="group", title="Potential coverage by zone",
                 labels={"potential_coverage_pct": "Potential coverage (%)", "zone_name": "Zone"})
    fig.update_yaxes(range=[0,100])
    fig.write_html(OUT / "03_zone_coverage.html", include_plotlyjs="directory")
    filenames.append("03_zone_coverage.html")
    # First 24 consecutive held-out hours, fixed rather than peak-selected.
    first_day = sorted(hourly["target_timestamp"].unique())[:24]
    view = hourly[hourly["target_timestamp"].isin(first_day)]
    fig = px.line(view, x="target_timestamp", y="uncovered_requests", color="strategy",
                  title="Uncovered synthetic requests — first 24 test hours",
                  labels={"uncovered_requests":"Uncovered request count", "target_timestamp":"Target hour"})
    fig.write_html(OUT / "04_first_24_hours.html", include_plotlyjs="directory")
    filenames.append("04_first_24_hours.html")
    if (OUT / "plotly.min.js").exists():
        filenames.append("plotly.min.js")

    report = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), validation_status="PASS",
        source_audit_status=final.get("source_audit_status", "PENDING"), synthetic_only=True,
        actual_dispatch_performed=False, operational_forecast_ready=False,
        route_feasibility_validated=False, test_models_refitted=False, policies_tuned_on_test=False,
        forecast_mode=MODE, horizon=HORIZON, comparison_strategies=list(STRATEGIES),
        fleet_total=len(snapshot), eligible_vehicles=int(initial.sum()), excluded_vehicles=int(len(snapshot)-initial.sum()),
        assumptions=dict(request_capacity_per_vehicle_hour=capacity, constrained_max_virtual_reassignments_per_hour=max_moves,
                         same_eligible_pool_all_hours=True, virtual_transfers_instantaneous=True,
                         zone_floor_policy="one vehicle where eligible supply initially exists; otherwise zero"),
        start_target_hour=str(replay["target_timestamp"].min()), end_target_hour=str(replay["target_timestamp"].max()),
        test_hours=int(replay["target_timestamp"].nunique()),
        selection_manifest_sha256=sha256(MANIFEST), final_test_report_sha256=sha256(FINAL_REPORT),
        forecast_sha256=sha256(PREDICTIONS), fleet_source_sha256=sha256(FLEET),
        artifacts=[dict(file=relative(OUT / f), sha256=sha256(OUT / f)) for f in filenames],
        strategy_summaries=read_json_table(summary),
        limitations=[
            "Planning replay, not a trip-level or queue simulation. Coverage is min(realized synthetic demand, assigned hourly capacity).",
            "Fleet eligibility is reassessed once from the existing synthetic snapshot; statuses and risk do not evolve hourly.",
            "Capacity assumptions are illustrative, not measured Mowasalat vehicle productivity.",
            "Historical and predictive allocations have no hourly move limit. Constrained predictive limits count transfers, not routes.",
            "All virtual capacity transfers are assumed instantaneous; no travel, charging, queue, trip duration or reposition time.",
            "Zone floor is only an allocation assumption; it does not validate geographic ODD or permit inter-zone driving.",
            "Realized synthetic demand is used for scoring only, never for allocation decisions.",
            "Results do not measure actual trip completion, wait times, empty kilometers, costs, or real-world operational performance.",
            "No model or policy parameters are selected using held-out scores. Treat alternative assumptions as sensitivity scenarios.",
        ])
    write_json(OUT / "fleet_rebalancing_report.json", report)
    print("\n", summary[["strategy","potential_coverage_pct","total_uncovered_requests",
                            "total_virtual_reassignments","additional_potential_covered_vs_historical"]].to_string(index=False))
    print(f"FLEET REBALANCING: SUCCESS | {report['test_hours']} hours | 4 strategies | {int(initial.sum())} eligible vehicles")
    print(f"Report: {OUT / 'fleet_rebalancing_report.json'}")


def read_json_table(frame):
    # DataFrame's JSON conversion represents NaN values as JSON null.
    import json
    return json.loads(frame.to_json(orient="records"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=2,
                        help="Assumed request slots per eligible vehicle per hour")
    parser.add_argument("--max-moves", type=int, default=2,
                        help="Maximum virtual reassignments per hour for constrained policy")
    args = parser.parse_args()
    run(args.capacity, args.max_moves)


if __name__ == "__main__":
    main()
