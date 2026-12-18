# Robotaxi Operations & Safety Dashboard

**Autonomous Mobility | Safety Analytics | Predictive Decision Support**

A web-based decision-support prototype for monitoring a hypothetical autonomous taxi fleet in Doha, Qatar. It combines public local pilot information, international safety evidence and reproducible synthetic fleet operations.

## Business context

The dashboard supports two perspectives: fleet operators monitoring service, battery health and dispatch; and regulators reviewing safety, operating restrictions and geographic exceptions. Published evidence remains separate from simulated performance.

## Quick start

Python 3.12 is the development environment. From the repository root, create a virtual environment and install the dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate with `source venv/bin/activate` instead.

After installation, launch the website with one command:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 (or the URL printed by Streamlit). Internet access is required for map tiles and Leaflet assets. Cached routes are used by default. If the risk snapshot is missing or outdated, run `python risk_engine.py`.

## Dashboard workspace

| Page | Purpose |
| --- | --- |
| Overview | Local pilot milestones, synthetic fleet summary and external safety reference |
| Safety & Incidents | NHTSA report filters, severity and monthly trends, report inspection, export and Waymo benchmark comparisons |
| Fleet Operations | Static fleet snapshot, status/risk map, filters, battery and individual vehicle details |
| Operational Performance | Availability, active service, trips, distance, illustrative revenue and zone-level analysis |
| Regulator / MOT | Shared simulation snapshot, geographic and partial ODD metrics, safety alerts, review queue and recorded scenario event map |
| Live Simulation | Road-based vehicle movement, start/pause/reset, dispatch, scenario injection, route and vehicle inspection |
| Demand Forecasting | Retrospective synthetic demand forecasts, baseline comparisons, spatial errors and explainability |
| Fleet Rebalancing | Virtual allocation strategies, potential coverage and reassignment trade-offs |
| Scenario Analysis | Fleet size, demand pressure and forecast robustness decision support |
| Data Sources & Methodology | Source register, generation assumptions, KPI definitions, validation and limitations |

## Dashboard screenshots

![Overview](screenshots/Overview/Ekran%20g%C3%B6r%C3%BCnt%C3%BCs%C3%BC%202026-12-04%20160218.png)

Browse the original 55 screenshots by workspace (legacy interface; newer research pages are not represented in this gallery):

| Workspace | Gallery | Images |
| --- | --- | ---: |
| Overview | [View screenshots](screenshots/Overview/) | 5 |
| Safety & Incidents | [View screenshots](screenshots/Safety%20%26%20Incidents/) | 9 |
| Fleet Operations | [View screenshots](screenshots/Fleet%20Operations/) | 6 |
| Operational Performance | [View screenshots](screenshots/Operational%20Performance/) | 7 |
| Regulator / MOT | [View screenshots](screenshots/Regulator%20%20MOT/) | 9 |
| Live Simulation | [View screenshots](screenshots/Live%20Simulation/) | 12 |
| Data Sources & Methodology | [View screenshots](screenshots/Data%20Sources%20%26%20Methodology/) | 3 |
| Geographic ODD Violation | [View screenshots](screenshots/Geographic%20ODD%20Violation/) | 4 |

## Architecture and technology

```mermaid
flowchart TD
    A[Public Qatar pilot records] --> D[Streamlit dashboard]
    B[NHTSA reports and Waymo benchmarks] --> D
    C[Seeded synthetic fleet] --> E[Simulation engine]
    R[Cached OSRM routes] --> E
    G[Synthetic geofences] --> F[Risk and ODD assessment]
    E --> F
    F --> E
    E <--> H[Dispatch engine]
    E --> I[Session snapshot and scenario history]
    I --> D
    I --> J[Leaflet live map]
    J --> D
    K[Qatar contextual data] --> L[Synthetic demand research]
    L --> M[Temporal model evaluation]
    M --> N[Frozen forecasts]
    N --> O[Virtual fleet rebalancing]
    O --> P[Sensitivity analysis]
    N --> D
    O --> D
    P --> D
    Q[Source registry and validation reports] --> D
```

**Application:** Python 3.12, Streamlit, pandas, NumPy, Plotly and PyArrow. **Mapping:** JavaScript, Leaflet, OpenStreetMap, OSRM, pyproj and Shapely. **Research:** CatBoost, scikit-learn, LightGBM, XGBoost and Optuna. The 61 pinned dependencies capture the working Windows environment; a fresh installation of the expanded environment remains untested.

## Algorithmic Architecture & Analytical Methods

The application combines deterministic risk assessment, geospatial analysis, discrete-time simulation and exposure-normalised safety benchmarking.

| Algorithm / Method | Application | Design Rationale |
|---|---|---|
| Rule-Based Classification | Vehicle risk and partial ODD assessment | Transparent and explainable safety decisions |
| Maximum-Severity Aggregation | Selection of the highest detected risk level | Prevents critical risks from being diluted by lower-severity conditions |
| Buffered Bounding Rectangle | Synthetic operational geofence generation | Lightweight and reproducible geographic demonstration |
| Rectangular Geofencing | Inside, Outside or Unknown geographic assessment | Interpretable geographic compliance monitoring |
| Haversine Formula | Geographic distance and route connection checks | Efficient distance estimation from geographic coordinates |
| OSRM Road Routing | Service routes and pickup connections | Road-based geometry instead of straight-line movement |
| Cumulative-Distance Positioning | Vehicle positioning along cached routes | Consistent road-based simulated movement |
| Discrete-Time Simulation | Five-second operational updates | Reproducible and controllable simulation |
| Rule-Based Dispatch | Vehicle eligibility and trip assignment | Transparent operational constraints and assignment logic |
| Seeded Random Generation | Synthetic fleet and simulation generation | Reproducibility using a fixed random seed |
| Latest-Version Deduplication | NHTSA ADS report preprocessing | Avoids counting multiple versions of the same report |
| Exposure-Normalised Benchmarking | Waymo and human-driver safety rate comparison | Accounts for differences in driving exposure |
| Priority-Based Sorting | Regulatory exception review | Supports prioritisation of higher-risk vehicles |

### Engineering Rationale

Deterministic rules make operational and regulatory decisions traceable. Cached road geometry and configurable scenarios enable reproducible simulation without live telemetry.

Risk aggregation retains the highest severity. Geographic compliance and assessment coverage are reported separately so unknown locations are not treated as compliant.

External safety benchmarks remain separate from synthetic fleet metrics; they do not establish local crash probabilities or driving authorisation.

## Research and decision-support extension

The research pipeline is separate from the live simulation. It uses synthetic hourly demand across five Doha zones and contextual inputs such as calendar, weather and geographic features. NYC taxi records are an external reference, not observed Qatar demand.

### Demand forecasting

Six CatBoost configurations were selected on chronological validation data across two modes (calendar-static and weather-scenario) and three horizons (1, 6 and 24 hours). Final test data was not used for reselection or refitting. Weather scenarios use realized target-hour weather; SHAP explanations are not causal.

The dashboard reads frozen results: 376,000 prediction rows, 30 aggregate metric rows, 150 zone metric rows and 30 network metric rows. MAE, RMSE, WAPE and R² support retrospective comparison with baseline methods.

### Fleet rebalancing

Four policies share a synthetic replay with 12 eligible vehicles, two requests per vehicle-hour and a constrained limit of two virtual transfers per hour. A one-vehicle floor applies where eligible supply initially exists. Forecasts guide allocation; realized synthetic demand determines scores.

| Strategy | Potential coverage | Potentially covered requests | Virtual reassignments |
|---|---:|---:|---:|
| Static | 52.11% | 46,452 | 0 |
| Historical | 53.44% | 47,637 | 62 |
| Predictive | 53.46% | 47,656 | 14 |
| Constrained predictive | 53.46% | 47,656 | 14 |

Over 2,516 hours and 89,143 synthetic requests, constrained predictive allocation gains 1.35 percentage points over static allocation (+1,204 potentially covered requests). Predictive and constrained predictive tie in this baseline. Coverage is a planning proxy, not completed trips.

### Scenario analysis

The study covers 93 scenarios and 372 strategy evaluations across fleet size, demand, capacity, move limits and forecast noise. All 30 fleet-demand interaction scenarios show positive constrained-predictive gains over static allocation. At the first tested 10% noise level, mean predictive coverage falls below historical coverage; this is not an operational threshold.

### Research KPI definitions

| Metric | Interpretation |
|---|---|
| MAE / RMSE | Mean absolute / root mean squared forecast error |
| WAPE | Sum of absolute errors divided by sum of actual synthetic demand |
| R² | Coefficient of determination |
| Potential coverage | Potentially covered synthetic requests divided by synthetic demand |
| Uncovered requests | Synthetic demand minus potentially covered requests |
| Capacity utilization proxy | Potentially covered requests divided by illustrative capacity |
| Virtual reassignments | Count of virtual vehicle transfers, not road trips |
| Coverage gain | Difference in coverage, expressed in percentage points |

## Data sources and provenance

| Source | Classification | Use |
| --- | --- | --- |
| [Qatar Ministry of Transport](https://www.mot.gov.qa/) | Real local public data | Pilot metrics, deployment milestones, published test routes and conditions |
| [NHTSA Standing General Order crash reporting](https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting) | Real external data | ADS crash report analytics |
| [Waymo Safety Impact Data Hub](https://waymo.com/safety/impact/) | Real external data | Published exposure-adjusted crash rates and human benchmarks |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) / [OSRM](https://project-osrm.org/) | External geographic data | Map background and hypothetical road-based routes |
| [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | External reference | 2025 taxi demand research |
| Qatar context registry | Contextual data | Calendar, weather and geographic features |
| `generate_fleet.py` | Synthetic | Vehicle positions, status, battery, speed, passengers and illustrative service totals |

`data/mowasalat/sources.json` records announcement links and dates. External safety and routing snapshots were accessed on 2026-12-03; Waymo coverage spans September 2020–June 2026.

NHTSA preprocessing retains 1,745 latest-version ADS reports (1,744 unique incident IDs) from 1,792 raw rows. Reports are not necessarily distinct crashes. Reporting changes and incomplete months limit comparisons. Waymo uses published exposure-adjusted benchmarks, not sums of overlapping groups. Neither dataset establishes Qatar crash rates.

The registry contains 22 entries (15 Qatar context, four external references and three Mowasalat/simulation). Context includes schedules, calendars, weather and POIs. NYC TLC validation records 12 monthly files and 48,722,602 rows. Independent source accuracy and licensing review remain pending.

## Simulation methodology

The seeded synthetic fleet (seed 42) contains 50 vehicles: West Bay 12, The Pearl 10, Lusail 10, Msheireb 10 and Education City 8. Initial statuses are 26 in service, 12 available, 6 charging, 4 maintenance and 2 out of service. These are illustrative inputs, not calibrated fleet estimates.

The static snapshot uses illustrative daily totals. Live simulation uses 20 cached service routes and 20 pickup connections, five-second ticks, battery consumption of 0.30 percentage points/km and charging of 0.02 percentage points/second. Dispatch requires route continuity, low risk, compliant ODD and at least 25% battery; reassignment may occur after 15 seconds. Nominal pickup/service speeds are 25/35 km/h; illustrative fare is QAR 10 + QAR 2/km.

Live Simulation and Regulator / MOT share session state; other fleet views retain their static snapshot. Only the live page advances simulated time. Reset clears the scenario history and restores the initial simulation state.

## Risk and operational design domain (ODD)

Five buffered rectangular geofences support Inside, Outside and Unknown assessments. Partial ODD checks cover geography, speed, weather and road type; operating hours are not enforced. Risk rules include technical faults, sensor failures and battery thresholds (moving below 20%, critical below 10%).

Scenarios include speed, weather, battery, technical faults, road type and geographic breaches. A geographic breach relocates and stops the vehicle. Event markers preserve recorded locations; they are not actual crashes or a complete incident log.

## KPI interpretation

| KPI | Definition / purpose |
| --- | --- |
| Fleet availability | (In Service + Available) / total vehicles, static snapshot |
| Active service rate | In Service / total vehicles, static snapshot |
| Revenue per trip | Illustrative revenue / completed trips |
| Trips per vehicle | Completed trips / monitored vehicles |
| Geographic compliance | Inside ODD / all monitored vehicles |
| Assessment coverage | (Inside + Outside) / all monitored vehicles |
| Partial ODD compliance | Compliant assessments / all monitored vehicles |
| Priority risk rate | High or Critical risk vehicles / monitored vehicles |
| Average pickup time | Assignment-to-pickup duration for completed dispatched jobs |
| Deadheading share | Pickup distance / (pickup + passenger-service distance) |
| IPMM | Published incidents per million miles |
| Benchmark rate ratio | Waymo IPMM / corresponding published human benchmark IPMM |

Live dispatch revenue and trip totals are distinct from the initial static service totals. Geographic coverage is reported separately so unknown assessments are not treated as compliant.

## Project structure

```text
robotaxi-dashboard/
├── app.py
├── chart_theme.py
├── simulation_engine.py
├── dispatch_engine.py
├── route_engine.py
├── risk_engine.py
├── geofence_engine.py
├── geographic_metrics.py
├── live_map.py
├── generate_fleet.py
├── generate_pickup_routes.py
├── generate_geofences.py
├── validate_mowasalat_data.py
├── test_*.py                  # Seven test modules
├── screenshots/              # Dashboard galleries
├── requirements.txt
├── .streamlit/config.toml
├── assets/style.css
├── live_map_frontend/index.html
└── data/
    ├── mowasalat/             # Pilot records and source register
    ├── nhtsa/sgo_summary.json
    ├── waymo_safety_all_groups.csv
    ├── waymo_safety_overall.csv
    ├── odd/geofences.geojson
    ├── routes/                # Cached service and pickup geometry
    └── synthetic/             # Fleet and risk snapshots
```

Additional research directories:

```text
dashboard_modules/     # Read-only research loaders and dashboard pages
demand_forecasting/    # External reference demand research
qatar_context/         # Context preparation and quality checks
qatar_forecasting/     # Forecast evaluation, rebalancing and sensitivity
models/                # Research model artifacts
tests/                 # Additional automated tests
notebooks/             # Research notebooks
data/demand/           # NYC reference data and metadata
data/qatar/            # Context, synthetic research and frozen evaluation outputs
```

## Testing and validation

### Final local validation — 2026-12-18

| Check | Result |
|---|---|
| Python syntax and compilation | PASS |
| Automated regression commands | PASS (final test counts not recorded) |
| Mowasalat structural validation | 47 passed, 0 failed |
| Qatar context recorded technical audit | 179 passed, 23 warnings, 0 failed |
| NYC raw-data recorded validation | 12/12 files |
| Final forecast artifacts | 5 verified |
| Rebalancing artifacts | 11 verified |
| Sensitivity artifacts | 20 verified |
| Source registry | 22 unique entries, no missing display values |
| Manual dashboard smoke test | 10/10 pages passed |
| Live simulation start, pause, reset and speed scenario | PASS |
| Direct shutdown after running live simulation | FAIL; workaround verified |
| Independent source audit | PENDING |

The current environment passes `python -m pip check`. A fresh installation of the expanded requirements has not yet been tested. The earlier test counts below are historical, not the final regression total.

### Historical validation — 2026-12-04

Final local regression results reported on 2026-12-04: Python syntax checks passed, 47/47 local data validation checks passed, 89/89 automated tests passed in 10.188 seconds, and the Streamlit server started successfully.

| Test suite | Passed |
| --- | ---: |
| Dispatch | 22 |
| Simulation | 22 |
| Risk | 15 |
| Route | 10 |
| Geographic metrics | 10 |
| Geographic scenario | 6 |
| Geofence | 4 |
| **Total** | **89** |

Re-run from the repository root:

```bash
python -m py_compile app.py chart_theme.py live_map.py simulation_engine.py dispatch_engine.py route_engine.py risk_engine.py geofence_engine.py geographic_metrics.py
python validate_mowasalat_data.py
python -m unittest discover -s . -p "test_*.py" -v
```

These checks cover software behavior and data structure, not autonomous driving safety certification or independent verification of public claims. Browser interactions and responsive layouts require separate manual testing.

Additional final validation commands:

```powershell
python -m compileall -q dashboard_modules qatar_forecasting qatar_context demand_forecasting tests
python -m unittest discover -s tests -p "test_*.py" -v
python -c "from dashboard_modules.research_data import smoke_test; smoke_test()"
python -c "from dashboard_modules.research_data import rebalancing_smoke_test; rebalancing_smoke_test()"
python -c "from dashboard_modules.research_data import sensitivity_smoke_test; sensitivity_smoke_test()"
python -c "from dashboard_modules.research_methodology import smoke_test; smoke_test()"
```

## Reproducibility

Regenerate synthetic fleet data with `python generate_fleet.py` followed by `python risk_engine.py`. Route and geofence regeneration may require network access and subsequent regression testing. External safety data is supplied as snapshots rather than a complete ingestion pipeline.

Preserve frozen evaluation outputs, manifests, relative paths and fingerprints under `data/qatar/forecasting/evaluation/`. Do not regenerate fleet data or overwrite frozen artifacts for a normal demonstration. Raw data and training artifacts may require separate distribution; portable packaging is not yet verified.

## Assumptions and limitations

- Synthetic demand is not actual passenger demand, a market-size estimate or an operational forecast.
- Contextual sources are proxies; weather uses a shared Doha grid and current geographic features are not historical observations.
- Rebalancing assumes instantaneous virtual transfers and illustrative capacity, without queues, route feasibility, charging schedules or actual dispatch.
- Sensitivity findings are conditional on the tested assumptions, not validated fleet-sizing recommendations.
- Independent source accuracy and licensing review remain pending; technical artifact integrity is not source verification.
- Live simulation startup can be delayed. Direct shutdown after running the live simulation can hang; the verified workaround is Pause, navigate to Overview, wait briefly, then press Ctrl+C. The root cause remains unresolved.

- No live Mowasalat telemetry, actual customer demand, verified local crash exposure or official complete ODD boundaries are available in this prototype.
- Synthetic geofences may include non-drivable areas; road routing does not imply regulatory authorization.
- The risk engine is rule-based, not a validated crash-probability model. Review suggestions are not vehicle commands or official MOT decisions.
- Traffic, sensors, remote assistance, operating-hour enforcement and charging infrastructure are not fully modeled.
- Simulation state is session-local and resettable, not a persistent audit log.
- External benchmark findings cannot be transferred directly to Doha without local exposure and comparable reporting definitions.
- Map assets depend on external services; the application is not an offline or production-grade control system.

## Suggested demonstration

Begin with Overview and Safety & Incidents. In Live Simulation, reset, start, pause and inject a geographic ODD breach. Inspect the exception in Regulator / MOT (one breach changes geographic compliance from 100% to 98%), then reset. Continue through Demand Forecasting, Fleet Rebalancing and Scenario Analysis. Finish with Data Sources & Methodology. Pause and return to Overview before shutdown.

For third-party data sources, attribution, and redistribution conditions, see [DATA_LICENSES.md](DATA_LICENSES.md).