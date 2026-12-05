# Robotaxi Operations & Safety Dashboard

**Mowasalat (Karwa) — Technical Affairs & Innovation | Take-home demonstration project**

A web-based decision-support prototype for monitoring a hypothetical autonomous taxi fleet in Doha, Qatar. It combines public local pilot information, international safety evidence and reproducible synthetic fleet operations. It is an independent demonstration, not an official Mowasalat system.

## Business context

The operator needs to monitor vehicle availability, service delivery, battery health, dispatch and operational exceptions. The Ministry of Transport (MOT) needs evidence about safety, operating restrictions, geographic boundary breaches and vehicles requiring review. The dashboard separates these perspectives and distinguishes actual published evidence from simulated performance.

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
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501). Internet access is needed for external map tiles and Leaflet CDN assets. Cached route data is included in the project; route regeneration is not necessary for normal use. If the risk snapshot is missing or older than the fleet CSV, run `python risk_engine.py` before launching.

## Dashboard workspace

| Page | Purpose |
| --- | --- |
| Overview | Local pilot milestones, synthetic fleet summary and external safety reference |
| Safety & Incidents | NHTSA report filters, severity and monthly trends, report inspection, export and Waymo benchmark comparisons |
| Fleet Operations | Static fleet snapshot, status/risk map, filters, battery and individual vehicle details |
| Operational Performance | Availability, active service, trips, distance, illustrative revenue and zone-level analysis |
| Regulator / MOT | Shared simulation snapshot, geographic and partial ODD metrics, safety alerts, review queue and recorded scenario event map |
| Live Simulation | Road-based vehicle movement, start/pause/reset, dispatch, scenario injection, route and vehicle inspection |
| Data Sources & Methodology | Source register, generation assumptions, KPI definitions, validation and limitations |

## Dashboard screenshots

![Overview](screenshots/Overview/Ekran%20g%C3%B6r%C3%BCnt%C3%BCs%C3%BC%202026-12-04%20160218.png)

Browse the 55 screenshots by workspace:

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
```

Python, Streamlit, pandas, NumPy and Plotly provide the application and analytics. JavaScript and Leaflet provide the interactive live map; OpenStreetMap and OSRM supply map and road geometry. Requests supports route retrieval. CSS provides a light, responsive interface. The development environment reported Python 3.12.3, Streamlit 1.68.0, pandas 3.1.2, NumPy 2.5.5, Plotly 7.2.0 and requests 2.34.2. The supplied requirements file records the environment; a fresh Windows virtual environment successfully installed all 35 pinned packages and started Streamlit on 2026-12-04. Two deprecation warnings were observed; full browser verification in that environment and pip check are not separately documented.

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

Deterministic rules were selected to make operational and regulatory decisions traceable and explainable. The simulation combines cached road geometry, vehicle state transitions and configurable risk scenarios without requiring access to live fleet telemetry.

The risk engine uses the highest detected severity rather than averaging risk levels. Geographic compliance is assessed separately from assessment coverage, ensuring that unknown location information is not automatically classified as compliant.

External safety benchmarks are kept separate from synthetic Doha fleet metrics. The application does not predict crash probabilities, establish autonomous driving authorisation or claim globally optimal dispatch decisions.

## Data sources and provenance

| Source | Classification | Use |
| --- | --- | --- |
| [Qatar Ministry of Transport](https://www.mot.gov.qa/) | Real local public data | Pilot metrics, deployment milestones, published test routes and conditions |
| [NHTSA Standing General Order crash reporting](https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting) | Real external data | ADS crash report analytics |
| [Waymo Safety Impact Data Hub](https://waymo.com/safety/impact/) | Real external data | Published exposure-adjusted crash rates and human benchmarks |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) / [OSRM](https://project-osrm.org/) | External geographic data | Map background and hypothetical road-based routes |
| `generate_fleet.py` | Synthetic | Vehicle positions, status, battery, speed, passengers and illustrative service totals |

The local source register (`data/mowasalat/sources.json`) contains announcement-specific links, publication dates and access dates. NHTSA and Waymo data were accessed on 2026-12-03, as were OpenStreetMap/OSRM route data. NHTSA data was processed on the same date. The Waymo dataset covers September 2020–June 2026.

NHTSA processing retains ADS records and the latest version per report ID: 1,792 raw rows, 1,791 ADS rows and 1,745 deduplicated reports, with 1,744 unique incident IDs. Reports are not necessarily distinct crashes. Reporting changes in June 2025 and incomplete recent months limit comparisons. Counts are not exposure-adjusted operator safety rankings. Waymo comparisons use the published aggregate exposure and corresponding human benchmarks, not sums of overlapping geographic groups. Neither US dataset establishes Qatar crash rates.

## Simulation methodology

Doha was selected because local pilot announcements provide relevant deployment context while public vehicle-level operational telemetry is unavailable. The synthetic fleet uses seed 42 and 50 vehicles across West Bay (12), The Pearl (10), Lusail (10), Msheireb (10) and Education City (8). Initial statuses are 26 in service, 12 available, 6 charging, 4 maintenance and 2 out of service. Status-dependent battery, speed and passenger ranges provide internally consistent demonstration inputs, not empirically calibrated fleet estimates.

The static snapshot uses randomized coordinates and illustrative daily service totals. The live simulation initializes vehicles on cached road routes, with 20 service routes and 20 pickup connections. It advances in five-second simulated ticks, models battery consumption at 0.30 percentage points/km and charging at 0.02 percentage points/second. Eligible vehicles finishing a route may receive another assignment after 15 seconds, with at least 25% battery, low risk, compliant ODD assessment and route continuity. Nominal pickup and service speeds are 25 and 35 km/h. Illustrative fares are QAR 10 plus QAR 2 per service km. Dispatch is predefined, not a real demand or optimization model.

Live Simulation and Regulator / MOT share session state; other fleet views retain their static snapshot. Only the live page advances simulated time. Reset clears the scenario history and restores the initial simulation state.

## Risk and operational design domain (ODD)

Five synthetic rectangular geofences are derived from route extents with a buffer. Geographic assessment is Inside, Outside or Unknown. Partial ODD checks include geography, speed, weather and road type; operating hours are displayed but not enforced. Risk rules also consider technical faults, sensor failures and battery conditions. Moving vehicles below 20% battery are flagged, with critical battery below 10%.

Manual scenarios include speed violations, adverse weather, low battery, technical faults, road type violations and geographic ODD breaches. A geographic breach scenario relocates a vehicle outside its assigned boundary and stops it in the simulation. Recorded event markers preserve scenario locations rather than following vehicles. They are not actual crashes or a complete automatically detected incident log.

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

## Testing and validation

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

## Reproducibility

The synthetic fleet can be regenerated with `python generate_fleet.py`, followed by `python risk_engine.py`. Cached routes are used for ordinary execution. Route and geofence generation scripts are provided; regeneration may require network access and should be followed by risk snapshot regeneration and regression tests. The processed external safety datasets are included as snapshots; a complete automated external-data ingestion pipeline is not provided.

## Assumptions and limitations

- No live Mowasalat telemetry, actual customer demand, verified local crash exposure or official complete ODD boundaries are available in this prototype.
- Synthetic geofences may include non-drivable areas; road routing does not imply regulatory authorization.
- The risk engine is rule-based, not a validated crash-probability model. Review suggestions are not vehicle commands or official MOT decisions.
- Traffic, sensors, remote assistance, operating-hour enforcement and charging infrastructure are not fully modeled.
- Simulation state is session-local and resettable, not a persistent audit log.
- External benchmark findings cannot be transferred directly to Doha without local exposure and comparable reporting definitions.
- Map assets depend on external services; the application is not an offline or production-grade control system.

## Suggested demonstration

Open Overview and Safety & Incidents to inspect the evidence. Open Live Simulation, reset, start playback and inspect a vehicle. Pause, apply a Geographic ODD Violation to an in-service vehicle, then open Regulator / MOT to inspect the boundary exception, review queue and recorded event location. With all 50 vehicles initially inside their boundaries, one injected breach reduces geographic compliance from 100% to 98%. Reset restores the baseline.

---

Independent take-home demonstration for Mowasalat (Karwa), Technical Affairs & Innovation. Not an official operational or regulatory system.
