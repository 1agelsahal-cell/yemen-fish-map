"""Wave and wind forecast for the Yemen fish map (free, no key).

Fetches daily maximum wave height (Open-Meteo Marine API) and daily maximum
wind speed and gusts at 10 m (Open-Meteo Forecast API) for the next 6 days on
a 0.25 degree grid over the map, and writes docs/sea.json. The page turns this
into a safe / caution / danger note for each spot. Runs twice a day; any
failure is caught so the fish map update never breaks.

Open-Meteo is free for non-commercial use (https://open-meteo.com/en/terms).
"""
import base64, json, os, sys, time, urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
STEP = 0.25
DAYS = 6
CHUNK = 100
UA = "yemen-fish-map sea-state updater"


def _get_json(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            print(f"Sea state try {i + 1} failed: {str(e)[:160]}", file=sys.stderr)
            if getattr(e, "code", None) in (400, 403):
                break
            time.sleep(10 * (i + 1))
    return None


def _grid(static):
    lo0 = np.floor((static["lon0"] - 0.1) / STEP) * STEP
    la0 = np.floor((static["lat0"] - 0.1) / STEP) * STEP
    lo1 = static["lon0"] + static["step"] * static["nx"] + 0.1
    la1 = static["lat0"] + static["step"] * static["ny"] + 0.1
    lons = np.round(np.arange(lo0, lo1 + STEP, STEP), 3)
    lats = np.round(np.arange(la0, la1 + STEP, STEP), 3)
    # only ask for points with sea nearby (saves Open-Meteo calls on the wider map)
    nx, ny, st = static["nx"], static["ny"], static["step"]
    land = np.frombuffer(base64.b64decode(static["land"]), np.uint8).reshape(ny, nx).astype(bool)
    want = np.zeros((len(lats), len(lons)), bool)
    r = int(np.ceil(0.2 / st))
    for j, la in enumerate(lats):
        jj = int(round((la - static["lat0"]) / st))
        for i, lo in enumerate(lons):
            ii = int(round((lo - static["lon0"]) / st))
            j0, j1, i0, i1 = max(0, jj - r), min(ny, jj + r + 1), max(0, ii - r), min(nx, ii + r + 1)
            if j0 < j1 and i0 < i1 and (~land[j0:j1, i0:i1]).any():
                want[j, i] = True
    return lats, lons, want


def _fetch(base, daily, lats, lons, want):
    """Returns {var: array[days, ny, nx]} and the list of dates."""
    pts = [(la, lo, j, i) for j, la in enumerate(lats) for i, lo in enumerate(lons) if want[j, i]]
    out = {v: np.full((DAYS, len(lats), len(lons)), np.nan) for v in daily}
    dates = None
    for s in range(0, len(pts), CHUNK):
        part = pts[s:s + CHUNK]
        url = (f"{base}?latitude={','.join(f'{p[0]:.3f}' for p in part)}"
               f"&longitude={','.join(f'{p[1]:.3f}' for p in part)}"
               f"&daily={','.join(daily)}&timezone=Asia%2FAden&forecast_days={DAYS}&wind_speed_unit=kn")
        js = _get_json(url)
        if js is None:
            return None, None
        if isinstance(js, dict):
            js = [js]
        for n, item in enumerate(js):
            d = item.get("daily") or {}
            if dates is None and d.get("time"):
                dates = d["time"][:DAYS]
            j, i = part[n][2], part[n][3]
            for v in daily:
                vals = (d.get(v) or [])[:DAYS]
                for t, x in enumerate(vals):
                    if x is not None:
                        out[v][t, j, i] = x
        time.sleep(12)   # stay well under Open-Meteo's per-minute limit
    return out, dates


def _enc(a, scale):
    q = np.where(np.isfinite(a), np.clip(np.round(a / scale), 0, 254), 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def sea_due(path):
    """Fetch at most every 12 hours."""
    if not os.path.exists(path):
        return True
    try:
        got = json.load(open(path)).get("fetchedAt", "")
        t = datetime.fromisoformat(got.replace("Z", "+00:00"))
    except Exception:
        return True
    return datetime.now(timezone.utc) - t > timedelta(hours=11, minutes=30)


def update_sea(static, force=False):
    path = os.path.join(DOCS, "sea.json")
    if not (force or sea_due(path)):
        print("Sea state: up to date.")
        return
    try:
        lats, lons, want = _grid(static)
        wav, d1 = _fetch("https://marine-api.open-meteo.com/v1/marine", ["wave_height_max"], lats, lons, want)
        wnd, d2 = _fetch("https://api.open-meteo.com/v1/forecast",
                         ["wind_speed_10m_max", "wind_gusts_10m_max"], lats, lons, want)
        if wav is None and wnd is None:
            print("Sea state: Open-Meteo did not answer; keeping the old forecast.")
            return
        dates = d1 or d2
        res = dict(source="Open-Meteo Marine + Forecast API", lon0=float(lons[0]), lat0=float(lats[0]),
                   d=STEP, nx=len(lons), ny=len(lats), days=dates,
                   fetchedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                   waveScale=0.1, windScale=1)
        if wav is not None:
            res["wave"] = [_enc(wav["wave_height_max"][t], 0.1) for t in range(DAYS)]
            print(f"Waves: {dates[0]} to {dates[-1]}, max today {np.nanmax(wav['wave_height_max'][0]):.1f} m")
        if wnd is not None:
            res["wind"] = [_enc(wnd["wind_speed_10m_max"][t], 1) for t in range(DAYS)]
            res["gust"] = [_enc(wnd["wind_gusts_10m_max"][t], 1) for t in range(DAYS)]
            print(f"Wind: max today {np.nanmax(wnd['wind_speed_10m_max'][0]):.0f} kn")
        with open(path, "w") as f:
            json.dump(res, f, separators=(",", ":"))
        print("Wrote sea.json")
    except Exception as e:
        print(f"Sea state failed: {e}")
