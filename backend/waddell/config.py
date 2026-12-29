"""Thresholds ported from the original monitor.py (kashaaron-hub/waddell-wind-tracker).
Secrets come from env only."""
import os

# --- Secrets (GitHub Actions secrets; never hard-code) ---
SYNOPTIC_TOKEN = os.environ.get("SYNOPTIC_TOKEN", "")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
ALERT_CHANNEL_URL = os.environ.get("ALERT_CHANNEL_URL", "")   # public Telegram channel link for the "notify me" button
USER_AGENT = os.environ.get("NWS_USER_AGENT", "WaddellWindMonitorBeta/4.0 (contact: set NWS_USER_AGENT)")

# --- Synoptic (paid Weather API) ---
# Switched OFF: the free account returns 403 (API needs a paid plan or .edu Open Access).
# All Synoptic code is kept; set True to use it again (needs SYNOPTIC_TOKEN with API access).
# While off, free fallbacks are used: KHAF (coast), KWVI (eddy), Oakland balloon (ridge temp).
SYNOPTIC_ENABLED = False

# --- Stations ---
NWS_STATIONS = ["KSFO", "KSAC", "KHAF", "KACV", "KMRY", "KWVI"]   # KWVI = eddy station, free via NWS
BUOY_ID = "46012"
COAST_STATION = "458PG"              # coast temp/dewpoint; falls back to KHAF (NWS)
RIDGE_STATION = "BNDC1"              # inversion; falls back to highest Synoptic station >1800 ft within 15 mi
RIDGE_FALLBACK_MIN_FT = 1800
SOUNDING_STATION = "OAK"             # Oakland weather balloon (00Z/12Z), via Iowa State IEM — free
SOUNDING_RIDGE_FT = 2000             # balloon temperature at this height stands in for BNDC1
SOUNDING_MAX_AGE_H = 18
WADDELL_LATLON = (37.0913, -122.2797)
EDDY_STATIONS = ["SCXC1", "KWVI", "F2595"]   # first one reporting is used (original behaviour)

# --- Seasons: spring Feb 22–May 31, summer Jun–Aug, fall Sep–Oct, winter Nov 1–Feb 21 ---
def season(month, day):
    if (month == 2 and day >= 22) or 3 <= month <= 5:
        return "spring"
    if 6 <= month <= 8:
        return "summer"
    if 9 <= month <= 10:
        return "fall"
    return "winter"

# --- Stage windows (Pacific time, DST-correct) ---
STAGE1_HOURS = range(8, 11)          # 8:00–10:59 standby check (spring/summer only)
STAGE2_HOURS = range(11, 19)         # 11:00–18:59 go-time check
STAGE2B_AT = (11, 30)                # downgrade if standby fired but no go by 11:30

# --- Stage 1: standby ---
PRELOAD_SFO_SAC_MB = 1.5
PRELOAD_ACV_MRY_MB = 2.5
SUMMER_SAC_MIN_F_8AM = 64.0
SUMMER_SAC_MIN_F_9AM = 68.0
STANDBY_DIR = (280, 335)
STANDBY_MIN_KT = 10.0
STORM_GUST_SPREAD_KT = 9.0           # gust − wind > this blocks standby
FOG_SPREAD_F = 1.5                   # temp − dewpoint ≤ this ...
FOG_INVERSION_F = 4.0                # ... and inversion < this = fog lock

# --- Stage 2: go ---
GRADIENT_MIN_MB = {"spring": 2.8, "summer": 2.8, "fall": 3.0, "winter": 3.0}
WIND_MIN_KT = 14.5
WIND_DIR = {"winter": (280, 345)}    # others use DEFAULT_WIND_DIR
DEFAULT_WIND_DIR = (280, 330)
WINTER_GUST_SPREAD_KT = 8.7
SUMMER_SAC_MIN_F = 78.0
SUMMER_HEAT_SPREAD_F = 18.0          # SAC − coast

# --- Eddy ---
EDDY_DIR = (130, 220)
EDDY_MIN_KT = 8.0 / 1.15078          # 8 mph

def wind_dir(season_name):
    return WIND_DIR.get(season_name, DEFAULT_WIND_DIR)

# Legacy names used by forecast.py
WIND_DIR_MIN, WIND_DIR_MAX = DEFAULT_WIND_DIR

# A buoy reading older than this is treated as missing rather than current. NDBC serves the last
# good row indefinitely after a station fails (46012 froze 2026-12-15 and was still being used on 12-19).
STALE_BUOY_H = 3.0

# PG&E land stations beside Waddell, free on api.weather.gov with no token (probed 2026-12-25,
# backend/pge_probe.py). LOGGED ONLY: no model, rule or page reads them. api.weather.gov keeps no
# archive, so what is logged from now on is the only history there will be for the beta season.
NEARBY_STATIONS = ["069PG", "229PG", "330PG"]      # Ano Nuevo, Last Chance Road, Swanton Road

# MBARI's OA2 buoy, 1.5 miles off Ano Nuevo. LOGGED ONLY, to learn how late its readings arrive and how often it is
# down before the live Bluff estimate is allowed to use it (2026-12-29, training/nowcast/oa2_test.py).
# Never a 9am model input: it has no readings for 2023, 2024 and most of 2025.
OA2_URL = "https://erddap.cencoos.org/erddap/tabledap/oa2-mbari-buoy.csv"
