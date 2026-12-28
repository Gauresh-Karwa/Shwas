# Shwas

**Air-quality information and ward action planning for Mumbai.**

Shwas brings dated monitor readings, pollutant forecasts, community reports and ward-office workflows into one application. Residents can understand their area; officers can turn inspection evidence into reviewed field work.

**24 wards ? 7 pollutants ? forecasts up to 24 hours**

[Features](#features) ? [Architecture](#architecture) ? [Models and results](#models-and-results) ? [Run locally](#run-locally) ? [Project structure](#project-structure)

## Demo

**YouTube walkthrough:** _Add your video link here._
<!-- Replace the line above with [Watch the Shwas demo](YOUR_YOUTUBE_URL). -->

## Features

| Workspace | What Shwas provides |
| --- | --- |
| Mumbai map | Station readings, ward summaries, pollutant details and dated source evidence. |
| Forecasts and Best Time | Up to 24 hourly forecasts and activity-window ranking from an identified monitor reference. |
| Ward comparison | Recorded trends from qualified reporting days and consistent station groups. |
| Community reports | Smoke/dust reports, optional photos, officer moderation and status history. |
| Ward office | All 24 wards, inspection evidence, road jobs, tankers, water supplies, plan approval, shift replanning and completion receipts. |
| Inspection layers | Sensor-survey candidates, mapped waste sites and NASA thermal observations with acquisition dates. |
| Personal updates | Ward-based WhatsApp message preparation; automatic delivery requires a configured messaging provider. |

### What makes Shwas useful

| Challenge | Shwas approach |
| --- | --- |
| One forecasting method may not suit every pollutant or horizon. | Development-ranked model routes select among tree, statistical and sequence candidates. |
| A number without context can be misleading. | Source, timestamp, units and quality status accompany readings; observations, estimates and forecasts remain distinct. |
| Air-quality information needs an operational follow-through. | The ward workspace connects evidence review to resource planning, approvals and recorded field outcomes. |
| Collection can fail independently of the website. | Automatic polling, bounded retries, worker recovery and station/pollutant freshness monitoring. |

## Architecture

```mermaid
flowchart TB
    A[OpenAQ and imported CPCB records] --> B[Source identity, units and quality checks]
    B --> C[(MySQL: observations and lineage)]
    C --> D[Rolling AQI calculations]
    C --> E[Saved forecast and spatial models]
    D --> F[FastAPI services]
    E --> F
    G[NASA, OSM and BMC context] --> F
    H[(SQLite: community reports)] --> F
    F --> I[React and MapLibre]
    I --> J[Residents and ward officers]
```

**Stack:** React, Vite, MapLibre, Recharts, FastAPI, MySQL, SQLite, LightGBM, PyTorch and statsmodels. Backend services handle collection, inference, provenance and officer operations; the frontend presents their results.

## Models and results

### Existing forecast candidates

The checksum-verified [production checkpoint](backend/models/production.pkl) contains the following temporal candidates. Pollutant/horizon routes are frozen from development scores; the service can fall back through available ranked candidates. Spatial routes use distance-aware donor GNNs for particulate matter and spatial trees for gases; outage comparisons retain a kriging candidate.

| Candidate | Inputs / method | AQI MAE ? | AQI RMSE ? |
| --- | --- | ---: | ---: |
| LightGBM: core | Pollutant lag features | 9.98 | 16.45 |
| LightGBM: geography | Lag and geographic features | 10.25 | 16.84 |
| LightGBM: weather | Lag and permitted weather features | 10.62 | 17.51 |
| BiGRU | Bidirectional recurrent sequence model | 9.45 | 16.39 |
| SARIMAX | Statistical model with daily seasonality | 9.40 | 14.85 |
| LightGBM + BiGRU | Tree/sequence blend | 8.06 | **12.34** |
| LightGBM + SARIMAX | Tree/statistical blend | **7.98** | 12.90 |

These are **individual candidate scores on 2,346 cases each**, from the checkpoint's retrospective November comparison. They are not a new prospective score for the complete deployed routing policy. Errors are in AQI points.

![MAE and RMSE for the seven saved Shwas forecast candidates](.github/assets/model-evaluation.svg)

### Research comparison and R?

A separate experiment compares **six-hour PM2.5 forecasts** at four stations: 151 training, 33 validation and 43 test cases, including **41 common test cases** across all 13 candidates. Training, validation and test targets end on 20, 23 and 27 November 2026 respectively. Model selection uses validation MAE only; targets are never imputed.

<details>
<summary>View all 13 candidates and evaluation metrics</summary>

| Candidate | Validation MAE ? | Test MAE ? | Test RMSE ? | Test R? ? |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 18.27 | 22.08 | 33.00 | 0.254 |
| Daily seasonal persistence | 16.46 | 22.22 | 42.85 | -0.257 |
| LightGBM: lags | 14.26 | 18.72 | 35.41 | 0.142 |
| **LightGBM: lags + coordinates** | **14.05** | **18.70** | 35.23 | 0.150 |
| Attention DNN | 15.83 | 20.63 | 35.40 | 0.142 |
| GRU | 15.22 | 19.76 | 31.95 | 0.301 |
| BiGRU | 15.08 | 19.32 | 31.18 | 0.334 |
| LSTM | 15.45 | 19.79 | 32.47 | 0.278 |
| Transformer | 15.96 | 20.14 | 36.00 | 0.112 |
| Masked donor GNN | 14.49 | 20.77 | 34.43 | 0.188 |
| Masked donor GNN: no distance | 15.74 | 21.25 | 32.61 | 0.272 |
| ARIMA(1,0,0) | 17.76 | 22.61 | 32.27 | 0.287 |
| Daily SARIMA | 14.11 | 19.56 | **31.04** | **0.340** |

MAE/RMSE are in ?g/m?; R? is dimensionless. R? was calculated from the saved predictions on the same 41 common cases using `1 ? SSE/SST`. A negative R? is possible and is retained.

</details>

**Measured improvement:** the validation-selected lag/coordinate tree reduced paired test MAE by **15.29% versus persistence**. Its RMSE was worse than persistence, so this is an MAE improvement on a small historical experiment, not evidence of superiority on every metric. This experiment did not replace production.

**Metrics:** MAE measures average absolute error; RMSE gives larger errors more weight; R? measures fit against the test-set mean. A classification ?accuracy percentage? and production R? are not present in the saved comparison. Concentration and AQI results above are different tasks and must not be compared directly.

Evidence: [evaluation summary](backend/reports/model_evaluation.json), [experiment protocol and saved predictions](backend/reports/architecture_review.json), [comparison script](backend/scripts/review_architectures.py).

## Data and interpretation

| Source | Role |
| --- | --- |
| OpenAQ | Primary live collection path, with original station/pollutant observation times. |
| CPCB exports | Imported, reviewed source records and historical validation. An unavailable or semantically unverified API feed is not promoted into concentrations. |
| Published weather | Forecast context, subject to the existing publication and freshness gates. |
| NASA FIRMS and OSM | Dated inspection context and mapped geometry; neither establishes a confirmed burning incident. |
| BMC boundaries and Census 2011 | Ward geography and dated population context. |

AQI is calculated from qualified rolling pollutant windows. Source gaps can require the latest valid historical record to remain visible. Map interpolation and nearby-monitor references are labelled estimates/context, not measurements at every location. Collection runs while the backend is running; upstream delays remain possible.

## Run locally

**Requirements:** Python, Node.js/npm, local MySQL 8, an OpenAQ API key, and the project's authorised source archives or a prepared `shwas_v2` database. Large downloads and private databases are not bundled in Git.

1. Create the private backend configuration, then fill its values:

   ```powershell
   if (-not (Test-Path backend/.env)) { Copy-Item backend/.env.example backend/.env }
   ```

   Required settings: `MYSQL_HOST=127.0.0.1`, `MYSQL_PORT=3306`, `MYSQL_DATABASE=shwas_v2`, database credentials, `OPENAQ_API_KEY` and an officer desk token. CPCB and FIRMS credentials are optional. Keep `.env` private.

2. Install dependencies:

   ```powershell
   .\Setup-Shwas.ps1
   ```

3. For a **new database**, place the matching source archives under `data/download/`, then initialise and restore using the existing tools. Skip restoration when using an already prepared database:

   ```powershell
   .\backend\.venv\Scripts\python.exe -B backend\scripts\mysql_database.py --init
   .\backend\.venv\Scripts\python.exe -B backend\scripts\restore_local_data.py
   ```

   The restore validates saved source checksums and station identities. Stop Shwas before restoring; a clean clone alone does not contain the required source archives.

4. Check setup and start:

   ```powershell
   .\backend\.venv\Scripts\python.exe -B backend\scripts\check_runtime.py
   .\Start-Shwas.ps1 -NoBrowser
   ```

| Service | Local address |
| --- | --- |
| Dashboard | http://127.0.0.1:5174 |
| API documentation | http://127.0.0.1:8001/docs |
| Readiness | http://127.0.0.1:8001/api/v2/ready |
| Source monitoring | http://127.0.0.1:8001/api/v2/sources |

Use `.\Start-Shwas.ps1 -Dev` for development mode and `.\Stop-Shwas.ps1` to stop the launcher-managed services. The default launcher builds and serves the frontend bundle. Runtime process settings such as `SHWAS_BACKGROUND_VALIDATION` and `SHWAS_AUTO_RETRAIN` are opt-in environment variables.

## Project structure

```text
Shwas-v2/
??? README.md                  # Project documentation
??? Setup-Shwas.ps1            # Dependency setup
??? Start-Shwas.ps1            # Local service launcher
??? Stop-Shwas.ps1             # Stop managed service trees
??? .github/assets/            # README evaluation chart
??? backend/
?   ??? app/                   # API, forecasting and operations services
?   ??? config/                # Station registry
?   ??? models/                # Production checkpoint and checksum
?   ??? reports/               # Required source receipts and model evidence
?   ??? scripts/               # Import, collection, validation and research tools
?   ??? sql/                   # Ordered schema migrations
?   ??? tests/                 # Backend tests
?   ??? .env.example           # Credential-free configuration template
??? frontend/
    ??? public/data/           # Required geographic data and retained displays
    ??? src/components/        # Reusable interface components
    ??? src/pages/             # Resident and ward-office workspaces
    ??? src/hooks/             # Shared React hooks
    ??? src/utils/             # API, data and presentation helpers
```

Local datasets (`data/`), runtime files (`.local/`), generated audit outputs, logs, dependencies and builds are ignored. Required source receipts stay versioned because the existing restore and quality-selection tools consume them.

## API and verification

| Area | Main endpoints |
| --- | --- |
| Observations | `/api/v2/stations/latest-records`, `/api/v2/history/{station_id}` |
| Forecasts | `/api/v2/forecast/{station_id}`, `/api/v2/point`, `/api/v2/models` |
| Ward office | `/api/v2/wards`, `/api/v2/operations/*` |
| Collection | `/api/v2/sources`, `/api/v2/freshness`, `/api/v2/stream` |

Officer operations, manual collection and diagnostic logs require `X-Admin-Token`. Subscription management uses `X-Subscription-Token`. The current shared desk credential is pilot authentication; multi-user government identity management remains future work.

```powershell
# From backend/
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -B -m pytest -q

# From frontend/
npm test
npm run lint
npm run build
```

To rerun the bounded research comparison from `backend/`, use `.venv/Scripts/python.exe -B scripts/review_architectures.py`. This trains research candidates and writes its report; it does not deploy a model.

**Current validation limits:** the recorded comparisons are retrospective and limited in season/station coverage. Independent spatial and prospective evaluation remain outstanding. Inspection priorities and before/after field reviews do not by themselves establish causal pollution reduction.
