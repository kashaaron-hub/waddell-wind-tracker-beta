# Waddell Wind Monitor (beta)

```
GitHub Actions (every 15 min)                         iPhone (web app on home screen)
  backend/monitor.py ─► NWS · NDBC · Synoptic · Open-Meteo     ▲
     ├─► status.json + web app ─► `status` branch ─► GitHub Pages
     └─► Telegram: Stage 1 Standby / Stage 2 Go / Stage 2b Downgrade
```

## Layout
| Path | What |
|---|---|
| `backend/waddell/engine.py` | The decision rules: the original 3-stage algorithm, as one function shared by live and backtest |
| `backend/waddell/config.py` | Every threshold, station and season date |
| `backend/waddell/sources.py` | NWS / NDBC / Synoptic fetchers |
| `backend/waddell/forecast.py` | HRRR model forecast (Open-Meteo, free) |
| `backend/monitor.py` | Cron job: writes status.json, sends Telegram stages |
| `backend/backtest.py` | Replays a past season through the same rules |
| `web/index.html` | The app, served by GitHub Pages: current conditions, ride windows, forecast, detail (redesigned 2026-12-29) |
| `web/waddell.css`, `web/art.js` | Styles, pictures and coastline for that page |
| `web/previous.html` | The layout it replaced, kept available and unchanged |
| `web/classic.html` | The first layout, kept available and unchanged |
| `web/blocks.js`, `web/blocks.css` | Shared card renderers — one copy per block, used by every view |
| `ios/` | SwiftUI app, kept for a later App Store release |

## Rules (ported from the original monitor.py)
Seasons: **spring** Feb 22–May 31 · **summer** Jun–Aug · **fall** Sep–Oct · **winter** Nov 1–Feb 21.

**Stage 1 Standby** (spring/summer, alert 8–11am) → 🟠
pressure preload (SFO−SAC ≥ 1.5 or ACV−MRY ≥ 2.5 mb) · summer inland heating (SAC ≥ 64°F at 8am, ≥ 68°F from 9am) ·
buoy ≥ 10 kt from 280–335° · gust spread ≤ 9 kt · inversion > 0 (ridge temp: BNDC1 → highest Synoptic station >1800 ft → **Oakland 12Z balloon at 2,000 ft**; minus coast temp 458PG/KHAF) ·
no fog lock (temp−dew ≤ 1.5°F with inversion < 4°F) · no eddy

**Stage 2 Go time** (alert 11am–7pm) → 🟢
SFO−SAC ≥ 2.8 mb (spring/summer) or 3.0 (fall/winter) · buoy ≥ 14.5 kt · direction 280–330° (winter 280–345°) ·
winter gust spread ≤ 8.7 kt · summer inland heat (SAC ≥ 78°F and SAC−coast ≥ 18°F) · no eddy

**Stage 2b** from 11:30am: standby fired but go didn't → "stalled" alert.
**Eddy:** first reporting station of SCXC1 → KWVI → F2595, from 130–220° at ≥ 8 mph.
Optional blockers (heating, storm, inversion, fog, eddy, heat) are skipped when their data is missing, as in the original.

### Bugs fixed from the original
- Synoptic `/latest` values were read as lists, but they're dicts. Every Synoptic lookup silently returned nothing, so **eddy, inversion, fog lock and ACV−MRY never ran**.
- `utc − 8` ignored daylight saving, so all season the stage windows ran an hour late.
- The state file was wiped every Actions run, so stage alerts could repeat every 15 min. State now persists on the `status` branch.
- Synoptic station elevation was treated as metres. It's feet.
- The tokens were hard-coded in a public repo. They now come from secrets only. **Rotate the old ones.**
- `.github/workflows/run_tracker.yml` contained Python, not a workflow. Replaced.

## Forecast models (switch in the app)
| Model | What it does | When it's the default |
|---|---|---|
| **WWF-WFM-1** | Original 3-stage rules (gradient, inversion, heat, eddy) | never; pick it to compare |
| **WWF-WFM-2** | Morning: buoy 46012 ≥ 8 kt NW + no southerly at Half Moon Bay/Monterey Bay → "Load the car". Day: estimated Bluff wind ≥ 14.5 kt → "Wind is good: get out there" | 7am → sunset |
| **WWF-NDF-1** | Tomorrow's % chance from persistence + season + forecast wind; "check back after 9 AM" | sunset → 7am |

2026 replay vs iKitesurf Waddell Bluff (May–Aug): WFM-1 9am call right 60%, caught 31% of good days; **WFM-2 9am call right 83%, caught 92%** (fitted on 2026: confirm next season).
Alerts follow `ALERT_MODEL` (default WWF-WFM-2): "load the car" (morning), "get out there" (confirmed go), "stalled" update.
**Forecaster's notes:** every run writes a summary, a "how this forecast works" explanation, what to watch, and each evening a review of the day's forecast vs what happened (with the cause, from the day's logged signals). Without a key they're auto-written from the model checks; add repo secret `ANTHROPIC_API_KEY` (from console.anthropic.com, paid) for Claude-written notes. Claude only rewrites when the phase or a model's call changes, at most hourly.
**Calibrated chances:** morning calls show "x% chance (n of m similar 2026 mornings)" from the 2026 replay vs iKitesurf.
**Notify-me button:** create a public Telegram channel, add the bot as admin, set `TELEGRAM_CHAT_ID` to the channel (`@channelname`) and repo variable `ALERT_CHANNEL_URL` to its `https://t.me/...` link.

## Setup
1. **Rotate tokens** (Telegram @BotFather `/revoke`; new Synoptic token).
2. Repo → Settings → Secrets and variables → Actions → secrets `SYNOPTIC_TOKEN`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`; variable `NWS_USER_AGENT` = `WaddellWind/4.0 (your@email)`.
3. Actions → **Waddell Wind Monitor** → Run workflow.
4. Settings → Pages → Deploy from branch `status`, folder `/ (root)`.
5. iPhone Safari → `https://kashaaron-hub.github.io/waddell-wind-tracker-beta/` → Share → **Add to Home Screen**.

Tests: `cd backend && pip install pytest requests && python -m pytest`

## Backtest (tune for the season during winter)
1. Actions → **Season Backtest** → Run workflow (default: 2025, Mar 1–Sep 30).
2. Download the `backtest-2025` artifact from the run page. You get `2025_days.csv` (one row per day) and `2025_summary.txt` (hit rates).
3. **Auto truth** = buoy 46012 had ≥ 2 h of rideable wind between 11am and 6pm. The buoy isn't the beach, so fill in `your_label` (`good` / `meh` / `no`) for days you know, using memory or the iKitesurf history graphs.
4. Commit the labelled file as `backend/backtest/2025_days.csv` and re-run. The summary then scores against your labels too.

Columns worth watching: `morning_fails` (which rule blocked the 9am call), `stage1_at` / `stage2_at` (when alerts would have fired), and `eddy_clear_hour`.

## Data-source notes
- **iKitesurf / WeatherFlow** (Waddell Bluff / Nearshore): the membership is for personal viewing only, so don't scrape it. API access to stations you don't own needs a commercial agreement; email support@weatherflow.com with a proposal.
- **Synoptic:** the Weather API now needs a paid plan (free API access is .edu-only, otherwise a 14-day trial). The account returns 403, and the original script failed silently for the same reason. Without it the app falls back to free sources: coast temp/dewpoint from KHAF and the eddy from KWVI, both via NWS. The ridge temperature now comes from the **Oakland weather balloon** (free via Iowa State IEM): its temperature at 2,000 ft stands in for BNDC1, and the app also shows the marine-layer depth (inversion base).
- **Forecast:** NWS hourly forecast first; Open-Meteo HRRR when reachable (it's intermittent from GitHub runners). After 7pm it shows tomorrow.
- Free: NDBC, NWS, IEM ASOS archive (used by the backtest).

## Roadmap
- [ ] Tune thresholds from the backtest
- [ ] Web Push notifications (iOS 16.4+ home-screen apps, no Apple account) to replace Telegram
- [ ] Decide on App Store vs. website. App Store needs the $99/yr developer account, plus APNs for push
- [ ] Ask WeatherFlow about Waddell Bluff data access
- [ ] Add the stage checklist to the Swift app (`ios/`). It decodes the new JSON but doesn't show the checklist yet
