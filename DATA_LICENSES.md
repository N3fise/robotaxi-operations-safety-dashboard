# Data Sources and Third-Party Licenses

This project combines public reference information, contextual data,
synthetic demand, and independently generated analytical results.
Third-party materials retain their respective rights and licenses.

## Data Sources

| Source | License / Usage Conditions |
|---|---|
| Open-Meteo | CC BY 4.0; attribution and modification disclosure required |
| Copernicus / ERA5 | Open data; Copernicus attribution required |
| OpenStreetMap | Open Database License (ODbL 1.0) |
| OSRM | BSD 2-Clause software license; OSM data conditions apply |
| Qatar University traffic study | CC BY-NC 4.0 |
| NYC Taxi and Limousine Commission | NYC Open Data |
| NHTSA | Public incident reporting data; third-party rights may apply |
| Waymo Safety Impact | Public research data; explicit redistribution permission not confirmed |
| AlAdhan | Free API; explicit data redistribution license not confirmed |
| QMIC | Public reference information; redistribution license not confirmed |
| Doha College | Public schedule information; redistribution license not confirmed |
| Marhaba Qatar | Copyright-protected publication; factual reference only |
| Qatar News Agency | Copyright reserved; factual reference only |
| Amiri Diwan | Official announcements; redistribution license not confirmed |
| Qatar Cabinet | Official announcements; redistribution license not confirmed |
| Al Meezan | Official legal reference information |
| Qatar Ministry of Transport | Public pilot announcements; redistribution license not confirmed |

## Attribution

- Weather data: [Open-Meteo](https://open-meteo.com/en/license),
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Weather data was processed for contextual feature engineering.
  Free API access is subject to non-commercial service conditions.
- Contains modified Copernicus Climate Change Service information (2026).
  Neither the European Commission nor ECMWF is responsible for subsequent use.
- Map data: OpenStreetMap contributors,
  [copyright and attribution](https://www.openstreetmap.org/copyright),
  [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- Routing: [OSRM Project](https://project-osrm.org/).
- Mohammed et al. (2023), Area-Specific Traffic Peak Hour Timing Using
  Traffic Signal Detectors: A Case Study of Qatar.
  [DOI](https://doi.org/10.29117/cic.2023.0129).
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- Prayer times: [AlAdhan](https://aladhan.com/credits-and-terms),
  Qatar calculation method.
- Taxi data: [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- Safety reports: [NHTSA](https://www.nhtsa.gov/laws-regulations/standing-general-order-crash-reporting).
- Safety benchmarks: [Waymo Safety Impact](https://waymo.com/safety/impact/).
  Existing aggregate benchmark tables are retained for dashboard continuity.
  Explicit redistribution permission has not been confirmed.
  [Waymo Terms](https://waymo.com/terms/).

Additional contextual references are documented in the project's
Data Sources & Methodology section and source metadata.

## Distribution Scope

Raw external datasets, selected intermediate feature datasets,
and local SHAP explanations containing contextual feature values
are excluded from the public repository.

Global SHAP results, synthetic demand predictions, fleet rebalancing
evaluations, and scenario analysis outputs are retained.

No unrestricted redistribution rights over third-party materials
are claimed.

Technical validation does not constitute independent source verification,
legal clearance, or operational readiness.

License review date: 18 December 2026.
