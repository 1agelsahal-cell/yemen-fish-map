"""Daily update for the Yemen small-fish spot map.

Fetches the newest sea temperature (NASA JPL MUR, daily) and chlorophyll
(NASA Aqua MODIS, 8-day) for the coast from Bir Ali to Al Ghaydah from NOAA
CoastWatch ERDDAP, puts them on the map's 2 x 2 km grid and writes
docs/data.json. It also keeps one small file per day in docs/history/ (last
35 days) for the time charts. The web page does all the scoring itself.

Run:  python update.py            (does nothing when NOAA has nothing new)
      python update.py --force    (rebuild anyway)
"""
import base64, csv, io, json, math, os, sys, time, urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/"
SST_ID, SST_VAR = "jplMURSST41", "analysed_sst"
CHL_ID, CHL_VAR = "erdMH1chla8day_R2022NRT", "chlorophyll"
KEEP_DAYS = 35
UA = "yemen-fish-map daily updater"


def get(url, tries=8):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read().decode()
        except Exception as e:  # ERDDAP often answers 503 for a short while
            print(f"try {i + 1} failed for {url[:90]}...: {e}", file=sys.stderr)
            time.sleep(min(90, 15 * (i + 1)))
    raise SystemExit(f"Could not fetch {url}")


def q(s):
    return s.replace("[", "%5B").replace("]", "%5D").replace(" ", "")


def last_time(ds):
    rows = list(csv.reader(io.StringIO(get(f"{ERDDAP}{ds}.csv?{q('time[(last)]')}"))))
    return rows[2][0]


def read_points(text):
    """ERDDAP griddap csv: header, units row, then time,latitude,longitude,value."""
    lat, lon, val = [], [], []
    for r in list(csv.reader(io.StringIO(text)))[2:]:
        if len(r) < 4:
            continue
        lat.append(float(r[1])); lon.append(float(r[2]))
        val.append(float(r[3]) if r[3] not in ("", "NaN") else math.nan)
    return np.array(lat), np.array(lon), np.array(val)


def to_grid(lat, lon, val, glat, glon):
    """Nearest-neighbour from a regular source grid onto the map grid."""
    ulat, ulon = np.unique(lat), np.unique(lon)
    src = np.full((len(ulat), len(ulon)), np.nan)
    src[np.searchsorted(ulat, lat), np.searchsorted(ulon, lon)] = val
    jj = np.clip(np.searchsorted(ulat, glat), 1, len(ulat) - 1)
    jj = np.where(np.abs(ulat[jj - 1] - glat) < np.abs(ulat[jj] - glat), jj - 1, jj)
    ii = np.clip(np.searchsorted(ulon, glon), 1, len(ulon) - 1)
    ii = np.where(np.abs(ulon[ii - 1] - glon) < np.abs(ulon[ii] - glon), ii - 1, ii)
    out = src[jj][:, ii]
    # outside the source extent
    out[(glat < ulat[0] - 0.05) | (glat > ulat[-1] + 0.05), :] = np.nan
    out[:, (glon < ulon[0] - 0.05) | (glon > ulon[-1] + 0.05)] = np.nan
    return out


def b64(a):
    return base64.b64encode(a.astype(np.uint8).tobytes()).decode()


def encode(sst, chl, land):
    q_s = np.where(land | ~np.isfinite(sst), 255, np.clip(np.round((np.nan_to_num(sst, nan=20) - 20) / 0.05), 0, 254))
    lc = np.log10(np.clip(np.nan_to_num(chl, nan=1), 0.03, 30))
    q_c = np.where(np.isfinite(chl) & ~land, np.clip(np.round((lc + 1.5) / 3 * 253) + 1, 1, 254), 0)
    return b64(q_s), b64(q_c)


def build(static, sst_t, chl_t):
    nx, ny, step = static["nx"], static["ny"], static["step"]
    glon = np.round(static["lon0"] + step * np.arange(nx), 4)
    glat = np.round(static["lat0"] + step * np.arange(ny), 4)
    land = np.frombuffer(base64.b64decode(static["land"]), np.uint8).reshape(ny, nx).astype(bool)
    la0, la1, lo0, lo1 = glat[0] - 0.05, glat[-1] + 0.05, glon[0] - 0.05, glon[-1] + 0.05
    sst_txt = get(f"{ERDDAP}{SST_ID}.csv?" + q(f"{SST_VAR}[({sst_t})][({la0:.2f}):2:({la1:.2f})][({lo0:.2f}):2:({lo1:.2f})]"))
    chl_txt = get(f"{ERDDAP}{CHL_ID}.csv?" + q(f"{CHL_VAR}[({chl_t})][({la1:.2f}):({la0:.2f})][({lo0:.2f}):({lo1:.2f})]"))
    sst = to_grid(*read_points(sst_txt), glat, glon)
    chl = to_grid(*read_points(chl_txt), glat, glon)
    sst[land] = np.nan
    chl[land] = np.nan
    sea = ~land
    print(f"SST: {np.isfinite(sst[sea]).mean():.0%} of sea filled, {np.nanmin(sst):.1f} to {np.nanmax(sst):.1f} C")
    print(f"Chlorophyll: {np.isfinite(chl[sea]).mean():.0%} of sea cloud-free, median {np.nanmedian(chl[sea]):.2f} mg/m3")
    if np.isfinite(sst[sea]).mean() < 0.9:
        raise SystemExit("Sea temperature grid looks wrong (too many gaps); not writing.")
    return encode(sst, chl, land)


def main(force=False):
    with open(os.path.join(DOCS, "static.json")) as f:
        static = json.load(f)
    path = os.path.join(DOCS, "data.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    sst_t, chl_t = last_time(SST_ID), last_time(CHL_ID)
    print(f"NOAA latest: SST {sst_t}, chlorophyll {chl_t}")
    with open(os.path.join(DOCS, "status.json"), "w") as f:
        json.dump({"checkedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                   "noaaSstTime": sst_t, "noaaChlTime": chl_t}, f)
    if not force and old.get("sstTime") == sst_t and old.get("chlTime") == chl_t and old.get("source", "").startswith("NOAA"):
        print("Nothing new.")
        return
    s, c = build(static, sst_t, chl_t)
    chl_mid = datetime.fromisoformat(chl_t.replace("Z", "+00:00"))
    data = dict(sst=s, chl=c, sstTime=sst_t, chlTime=chl_t, sstDate=sst_t[:10],
                chlStart=(chl_mid - timedelta(days=4)).strftime("%Y-%m-%d"),
                chlEnd=(chl_mid + timedelta(days=3)).strftime("%Y-%m-%d"),
                updatedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                source="NOAA CoastWatch ERDDAP",
                sstSrc=f"NASA JPL MUR SST v4.1 ({SST_ID})", chlSrc=f"NASA Aqua MODIS chlorophyll 8-day NRT ({CHL_ID})")
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    hist = os.path.join(DOCS, "history")
    os.makedirs(hist, exist_ok=True)
    day = sst_t[:10]
    with open(os.path.join(hist, f"{day}.json"), "w") as f:
        json.dump({k: data[k] for k in ("sst", "chl", "sstDate", "chlStart", "chlEnd")}, f, separators=(",", ":"))
    cutoff = (datetime.fromisoformat(day) - timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    days = []
    for name in sorted(os.listdir(hist)):
        if name.endswith(".json") and name != "index.json":
            if name[:10] < cutoff:
                os.remove(os.path.join(hist, name))
            else:
                days.append(name[:10])
    with open(os.path.join(hist, "index.json"), "w") as f:
        json.dump({"days": days}, f)
    print(f"Wrote data for {day}; history has {len(days)} days.")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
