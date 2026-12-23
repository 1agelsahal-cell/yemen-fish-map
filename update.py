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
from tuna_update import update_tuna
from sea_state import update_sea

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/"
SST_ID, SST_VAR = "jplMURSST41", "analysed_sst"
CHL_ID, CHL_VAR = "erdMH1chla8day_R2022NRT", "chlorophyll"
CHLD_ID = "erdMH1chla1day_R2022NRT"            # NOAA/NASA MODIS daily (holes under cloud)
COP_PRODUCT = "OCEANCOLOUR_GLO_BGC_L4_NRT_009_102"
COP_DATASET = "cmems_obs-oc_glo_bgc-plankton_nrt_l4-gapfree-multi-4km_P1D"   # gap-free daily
OSTIA_PRODUCT = "SST_GLO_SST_L4_NRT_OBSERVATIONS_010_001"
OSTIA_DS = "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2"      # backup sea temperature, daily, 0.05 degree
PHY_PRODUCT = "GLOBAL_ANALYSISFORECAST_PHY_001_024"
PHY_CUR = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"    # daily mean currents, 10-day forecast
CUR_SCALE = 0.02    # m/s per step in currents.json (int8, -128 = no data)
# chlorophyll source codes per box: 0 none/land, 1 NOAA daily (newest day), 2 NOAA daily (day before),
# 3 Copernicus gap-free, 4 NOAA 8-day average
KEEP_DAYS = 35
UA = "yemen-fish-map daily updater"

# Some GitHub runners have no IPv6 route; NOAA's server also has an IPv6 address,
# which then fails with "Network is unreachable". Use IPv4 only.
import socket
_gai = socket.getaddrinfo
def _ipv4_only(host, *a, **k):
    res = _gai(host, *a, **k)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 or res
socket.getaddrinfo = _ipv4_only


UA_ALT = "Mozilla/5.0 (X11; Linux x86_64) yemen-fish-map/1.0 (python urllib)"


def get(url, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA if i % 2 == 0 else UA_ALT,
                                                       "Accept": "text/csv,*/*"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read().decode()
        except Exception as e:  # ERDDAP often answers 503 for a short while
            body = ""
            if hasattr(e, "read"):
                try:
                    body = " | " + e.read().decode(errors="replace")[:300].replace("\n", " ")
                except Exception:
                    pass
            print(f"try {i + 1} failed for {url[:90]}...: {e}{body}", file=sys.stderr)
            if getattr(e, "code", None) == 403:
                # NOAA has put this runner's shared address on its block list; repeating the
                # same request only keeps it there. Give up for this run.
                break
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


def times(ds, n):
    rows = list(csv.reader(io.StringIO(get(f"{ERDDAP}{ds}.csv?{q(f'time[(last-{n-1}):1:(last)]')}"))))
    return [r[0] for r in rows[2:]]


def erddap_chl(ds, t, glat, glon):
    la0, la1, lo0, lo1 = glat[0] - 0.05, glat[-1] + 0.05, glon[0] - 0.05, glon[-1] + 0.05
    txt = get(f"{ERDDAP}{ds}.csv?" + q(f"{CHL_VAR}[({t})][({la1:.2f}):({la0:.2f})][({lo0:.2f}):({lo1:.2f})]"))
    return to_grid(*read_points(txt), glat, glon)


def copernicus_chl(glat, glon):
    """Gap-free daily chlorophyll from Copernicus Marine. Needs the repository secrets
    COPERNICUSMARINE_SERVICE_USERNAME and COPERNICUSMARINE_SERVICE_PASSWORD; skipped without them."""
    if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
        print("Copernicus: no login saved, skipped.")
        return None, None
    try:
        import copernicusmarine
        ds_id = COP_DATASET
        try:
            cat = copernicusmarine.describe(product_id=COP_PRODUCT, disable_progress_bar=True)
            ids = [d.dataset_id for p in cat.products for d in p.datasets]
            pick = [i for i in ids if "gapfree" in i and "P1D" in i]
            if pick:
                ds_id = pick[0]
            print("Copernicus datasets:", ", ".join(ids))
        except Exception as e:
            print(f"Copernicus describe failed ({e}); using {ds_id}")
        end = datetime.now(timezone.utc)
        ds = copernicusmarine.open_dataset(
            dataset_id=ds_id, variables=["CHL"],
            minimum_longitude=float(glon[0]) - 0.1, maximum_longitude=float(glon[-1]) + 0.1,
            minimum_latitude=float(glat[0]) - 0.1, maximum_latitude=float(glat[-1]) + 0.1,
            start_datetime=(end - timedelta(days=10)).strftime("%Y-%m-%dT00:00:00"),
            end_datetime=end.strftime("%Y-%m-%dT23:59:59"))
        da = ds["CHL"]
        for k in range(da.sizes["time"] - 1, -1, -1):
            sl = da.isel(time=k)
            v = sl.values.astype(float)
            if np.isfinite(v).mean() > 0.3:
                day = str(np.datetime_as_string(sl["time"].values, unit="D"))
                lat = sl["latitude"].values; lon = sl["longitude"].values
                L, O = np.meshgrid(lat, lon, indexing="ij")
                g = to_grid(L.ravel(), O.ravel(), v.ravel(), glat, glon)
                print(f"Copernicus gap-free chlorophyll for {day} ({ds_id})")
                return g, day
        print("Copernicus: no usable day found.")
    except Exception as e:
        print(f"Copernicus failed: {e}")
    return None, None


def currents(static):
    """Surface currents from the Copernicus global ocean model: yesterday plus the 10-day
    forecast. Written to docs/currents.json on the model's own 1/12 degree grid."""
    if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
        print("Currents: no Copernicus login saved, skipped.")
        return None
    import copernicusmarine
    ds_id = PHY_CUR
    try:
        cat = copernicusmarine.describe(product_id=PHY_PRODUCT, disable_progress_bar=True)
        ids = [d.dataset_id for p in cat.products for d in p.datasets]
        pick = [i for i in ids if "-cur_" in i and "P1D" in i]
        if pick:
            ds_id = pick[0]
    except Exception as e:
        print(f"Currents describe failed ({e}); using {ds_id}")
    nx, ny, step = static["nx"], static["ny"], static["step"]
    lo0, la0 = static["lon0"] - 0.1, static["lat0"] - 0.1
    lo1, la1 = static["lon0"] + step * nx + 0.1, static["lat0"] + step * ny + 0.1
    now = datetime.now(timezone.utc)
    ds = copernicusmarine.open_dataset(
        dataset_id=ds_id, variables=["uo", "vo"],
        minimum_longitude=lo0, maximum_longitude=lo1, minimum_latitude=la0, maximum_latitude=la1,
        minimum_depth=0, maximum_depth=1,
        start_datetime=(now - timedelta(days=1)).strftime("%Y-%m-%dT00:00:00"),
        end_datetime=(now + timedelta(days=11)).strftime("%Y-%m-%dT23:59:59"))
    if "depth" in ds.dims:
        ds = ds.isel(depth=0)
    ds = ds.sortby("latitude").sortby("longitude")
    lat = ds["latitude"].values; lon = ds["longitude"].values
    days, us, vs = [], [], []
    for k in range(ds.sizes["time"]):
        u = ds["uo"].isel(time=k).values.astype(float)
        v = ds["vo"].isel(time=k).values.astype(float)
        if np.isfinite(u).mean() < 0.3:
            continue
        def enc(a):
            q = np.where(np.isfinite(a), np.clip(np.round(a / CUR_SCALE), -127, 127), -128).astype(np.int8)
            return base64.b64encode(q.tobytes()).decode()
        days.append(str(np.datetime_as_string(ds["time"].values[k], unit="D")))
        us.append(enc(u)); vs.append(enc(v))
    if not days:
        print("Currents: no usable days.")
        return None
    sp = np.hypot(ds["uo"].values, ds["vo"].values)
    print(f"Currents {ds_id}: {days[0]} to {days[-1]}, grid {len(lon)} x {len(lat)}, "
          f"speed median {np.nanmedian(sp):.2f} m/s, max {np.nanmax(sp):.2f} m/s")
    return dict(dataset=ds_id, lon0=round(float(lon[0]), 5), lat0=round(float(lat[0]), 5),
                dlon=round(float(lon[1] - lon[0]), 6), dlat=round(float(lat[1] - lat[0]), 6),
                nx=int(len(lon)), ny=int(len(lat)), scale=CUR_SCALE, days=days, u=us, v=vs,
                fetchedAt=now.strftime("%Y-%m-%dT%H:%MZ"))


def currents_due(path):
    """Copernicus issues the forecast once a day around 12:00 UTC; fetch once after 14:00 UTC."""
    if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
        return False
    if not os.path.exists(path):
        return True
    try:
        got = json.load(open(path)).get("fetchedAt", "")
    except Exception:
        return True
    now = datetime.now(timezone.utc)
    mark = now.replace(hour=14, minute=0, second=0, microsecond=0)
    if now < mark:
        mark -= timedelta(days=1)
    return got < mark.strftime("%Y-%m-%dT%H:%MZ")


def update_currents(static, force=False):
    path = os.path.join(DOCS, "currents.json")
    if not (force or currents_due(path)):
        print("Currents: up to date.")
        return
    try:
        cur = currents(static)
    except Exception as e:
        print(f"Currents failed: {e}")
        return
    if cur:
        with open(path, "w") as f:
            json.dump(cur, f, separators=(",", ":"))
        print("Wrote currents.json")


def ostia_sst(glat, glon):
    """Backup sea temperature: Met Office OSTIA daily analysis from Copernicus Marine."""
    if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
        return None, None
    try:
        import copernicusmarine
        cands = [OSTIA_DS]
        try:
            cat = copernicusmarine.describe(product_id=OSTIA_PRODUCT, disable_progress_bar=True)
            ids = [d.dataset_id for p in cat.products for d in p.datasets]
            cands += [i for i in ids if i != OSTIA_DS and "SST" in i.upper() and "ANOM" not in i.upper()]
        except Exception as e:
            print(f"OSTIA describe failed ({e})")
        now = datetime.now(timezone.utc)
        for ds_id in cands:
            try:
                ds = copernicusmarine.open_dataset(
                    dataset_id=ds_id, variables=["analysed_sst"],
                    minimum_longitude=float(glon[0]) - 0.1, maximum_longitude=float(glon[-1]) + 0.1,
                    minimum_latitude=float(glat[0]) - 0.1, maximum_latitude=float(glat[-1]) + 0.1,
                    start_datetime=(now - timedelta(days=6)).strftime("%Y-%m-%dT00:00:00"),
                    end_datetime=now.strftime("%Y-%m-%dT23:59:59"))
            except Exception as e:
                print(f"OSTIA: {ds_id} not usable ({str(e)[:120]})")
                continue
            da = ds["analysed_sst"]
            for k in range(da.sizes["time"] - 1, -1, -1):
                sl = da.isel(time=k)
                v = sl.values.astype(float)
                if np.isfinite(v).mean() > 0.5:
                    if np.nanmean(v) > 100:
                        v = v - 273.15
                    day = str(np.datetime_as_string(sl["time"].values, unit="D"))
                    L_, O_ = np.meshgrid(sl["latitude"].values, sl["longitude"].values, indexing="ij")
                    print(f"OSTIA backup sea temperature for {day} ({ds_id})")
                    return to_grid(L_.ravel(), O_.ravel(), v.ravel(), glat, glon), day
        print("OSTIA: no usable day.")
    except Exception as e:
        print(f"OSTIA failed: {e}")
    return None, None


def backup_build(static, old, path, force=False):
    """When NOAA refuses: rebuild the map from Copernicus only (OSTIA temperature + gap-free
    chlorophyll), but only if OSTIA has a newer day than the map already shows."""
    nx, ny, step = static["nx"], static["ny"], static["step"]
    glon = np.round(static["lon0"] + step * np.arange(nx), 4)
    glat = np.round(static["lat0"] + step * np.arange(ny), 4)
    land = np.frombuffer(base64.b64decode(static["land"]), np.uint8).reshape(ny, nx).astype(bool)
    sst, sday = ostia_sst(glat, glon)
    if sst is None:
        return False
    if not force and old.get("sstDate") and sday <= old["sstDate"]:
        print(f"OSTIA {sday} is not newer than the map's {old['sstDate']}; keeping the map.")
        return False
    sst[land] = np.nan
    if np.isfinite(sst[~land]).mean() < 0.9:
        print("OSTIA grid has too many gaps; keeping the map.")
        return False
    data = dict(old)
    cop, cday = copernicus_chl(glat, glon)
    if cop is not None:
        chl, src, agree, off = blend_chl(land, None, None, cop, None)
        s_, c_ = encode(sst, chl, land)
        # chlorophyll now comes from Copernicus alone, so drop the NOAA daily dates
        data.update(chl=c_, chlSrcGrid=b64(src), chlAgree=b64(agree), copDate=cday, copOffset=0.0,
                    chlDaily=None, chlDailyPrev=None)
    else:
        s_ = encode(sst, np.full(sst.shape, np.nan), land)[0]
    now = datetime.now(timezone.utc)
    data.update(sst=s_, sstDate=sday, sstTime=f"{sday}T00:00:00Z OSTIA", sstBackup=True,
                sstSrc=f"Met Office OSTIA via Copernicus Marine ({OSTIA_DS})",
                updatedAt=now.strftime("%Y-%m-%dT%H:%MZ"), copCheckedToday=now.strftime("%Y-%m-%d"))
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    write_history(data, sday)
    print(f"Wrote backup data for {sday} from Copernicus (OSTIA newer than NOAA, or NOAA unreachable).")
    return True


def write_history(data, day):
    hist = os.path.join(DOCS, "history")
    os.makedirs(hist, exist_ok=True)
    fp = os.path.join(hist, f"{day}.json")
    keep = {}
    if os.path.exists(fp):   # keep sea height saved earlier for the same day
        try:
            keep = {k: v for k, v in json.load(open(fp)).items() if k == "ssh"}
        except Exception:
            keep = {}
    with open(fp, "w") as f:
        json.dump({**keep, **{k: data[k] for k in ("sst", "chl", "chlSrcGrid", "sstDate", "chlStart", "chlEnd")},
                   **{k: data[k] for k in ("copDate", "sstBackup", "sstSrc", "chlSrc") if data.get(k) is not None}},
                  f, separators=(",", ":"))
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
    print(f"History has {len(days)} days.")


def blend_chl(land, d1, d2, cop, c8):
    """Pick per box: NOAA daily, NOAA day before, Copernicus (matched to NOAA), NOAA 8-day."""
    src = np.zeros(land.shape, np.uint8)
    out = np.full(land.shape, np.nan)
    agree = np.full(land.shape, 255, np.uint8)
    offset = 0.0
    if cop is not None:
        ref = d1 if d1 is not None else c8
        both = (np.isfinite(ref) & np.isfinite(cop) & ~land & (ref > 0) & (cop > 0)) if ref is not None else np.zeros(land.shape, bool)
        if both.sum() >= 50:
            offset = float(np.clip(np.median(np.log10(ref[both]) - np.log10(cop[both])), -0.3, 0.3))
        cop = cop * 10 ** offset
        if d1 is not None:
            both = np.isfinite(d1) & np.isfinite(cop) & ~land
            agree[both] = np.clip(np.round(np.abs(np.log10(d1[both]) - np.log10(cop[both])) * 100), 0, 254)
    for code, grid in ((1, d1), (2, d2), (3, cop), (4, c8)):
        if grid is None:
            continue
        m = (src == 0) & np.isfinite(grid) & ~land & (grid > 0)
        out[m] = grid[m]; src[m] = code
    return out, src, agree, offset


def build(static, sst_t, chl_t):
    nx, ny, step = static["nx"], static["ny"], static["step"]
    glon = np.round(static["lon0"] + step * np.arange(nx), 4)
    glat = np.round(static["lat0"] + step * np.arange(ny), 4)
    land = np.frombuffer(base64.b64decode(static["land"]), np.uint8).reshape(ny, nx).astype(bool)
    la0, la1, lo0, lo1 = glat[0] - 0.05, glat[-1] + 0.05, glon[0] - 0.05, glon[-1] + 0.05
    sst_txt = get(f"{ERDDAP}{SST_ID}.csv?" + q(f"{SST_VAR}[({sst_t})][({la0:.2f}):2:({la1:.2f})][({lo0:.2f}):2:({lo1:.2f})]"))
    chl_txt = get(f"{ERDDAP}{CHL_ID}.csv?" + q(f"{CHL_VAR}[({chl_t})][({la1:.2f}):({la0:.2f})][({lo0:.2f}):({lo1:.2f})]"))
    sst = to_grid(*read_points(sst_txt), glat, glon)
    chl8 = to_grid(*read_points(chl_txt), glat, glon)
    sst[land] = np.nan
    chl8[land] = np.nan
    sea = ~land
    info = {"chlDaily": None, "chlDailyPrev": None, "copDate": None, "copOffset": None}
    d1 = d2 = None
    try:
        td = times(CHLD_ID, 2)
        d1 = erddap_chl(CHLD_ID, td[-1], glat, glon); info["chlDaily"] = td[-1][:10]
        if len(td) > 1:
            d2 = erddap_chl(CHLD_ID, td[-2], glat, glon); info["chlDailyPrev"] = td[-2][:10]
    except SystemExit as e:
        print(f"NOAA daily chlorophyll skipped: {e}")
    cop, cday = copernicus_chl(glat, glon)
    chl, src, agree, off = blend_chl(land, d1, d2, cop, chl8)
    if cop is not None:
        info["copDate"] = cday; info["copOffset"] = round(off, 3)
    for code, name in ((1, "NOAA daily"), (2, "NOAA day before"), (3, "Copernicus"), (4, "NOAA 8-day")):
        print(f"  {name}: {(src[sea] == code).mean():.0%} of sea")
    print(f"SST: {np.isfinite(sst[sea]).mean():.0%} of sea filled, {np.nanmin(sst):.1f} to {np.nanmax(sst):.1f} C")
    print(f"Chlorophyll: {np.isfinite(chl[sea]).mean():.0%} of sea cloud-free, median {np.nanmedian(chl[sea]):.2f} mg/m3")
    if np.isfinite(sst[sea]).mean() < 0.9:
        raise SystemExit("Sea temperature grid looks wrong (too many gaps); not writing.")
    s_, c_ = encode(sst, chl, land)
    return s_, c_, b64(src), b64(agree), info


def main(force=False):
    with open(os.path.join(DOCS, "static.json")) as f:
        static = json.load(f)
    path = os.path.join(DOCS, "data.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    now = datetime.now(timezone.utc)
    try:
        sst_t, chl_t = last_time(SST_ID), last_time(CHL_ID)
    except SystemExit as e:
        # NOAA sometimes refuses a runner for a while (HTTP 403/503). Keep the current map,
        # still refresh the Copernicus currents, and only fail once the map is over 36 hours old.
        print(f"NOAA unreachable this run: {e}")
        with open(os.path.join(DOCS, "status.json"), "w") as f:
            json.dump({"checkedAt": now.strftime("%Y-%m-%dT%H:%MZ"), "noaaError": True,
                       "noaaSstTime": old.get("sstTime"), "noaaChlTime": old.get("chlTime")}, f)
        update_currents(static, force)
        update_tuna(static, force)
        update_sea(static, force)
        if backup_build(static, old, path, force):
            return
        upd = old.get("updatedAt")
        age = (now - datetime.fromisoformat(upd.replace("Z", "+00:00"))).total_seconds() / 3600 if upd else 999
        if age > 36:
            raise SystemExit(f"NOAA has been unreachable and the map is {age:.0f} hours old.")
        print(f"Map data is {age:.0f} hours old; trying NOAA again at the next check.")
        return
    print(f"NOAA latest: SST {sst_t}, chlorophyll {chl_t}")
    with open(os.path.join(DOCS, "status.json"), "w") as f:
        json.dump({"checkedAt": now.strftime("%Y-%m-%dT%H:%MZ"),
                   "noaaSstTime": sst_t, "noaaChlTime": chl_t}, f)
    update_currents(static, force)
    update_tuna(static, force)
    update_sea(static, force)
    try:
        dtime = times(CHLD_ID, 1)[-1][:10]
    except SystemExit:
        dtime = old.get("chlDaily")
    cop_due = os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME") and old.get("copDate") != (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d") and not old.get("copCheckedToday") == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # a backup (OSTIA) day that is as new as NOAA's latest counts as up to date
    sst_same = old.get("sstTime") == sst_t or (old.get("sstBackup") and old.get("sstDate", "") >= sst_t[:10])
    if not force and sst_same and old.get("chlTime") == chl_t and old.get("chlDaily") == dtime and not cop_due and "chlSrcGrid" in old:
        print("Nothing new from NOAA.")
        # NOAA's temperature can fall a day or two behind; use OSTIA when it has a newer day
        backup_build(static, old, path)
        return
    s, c, src, agree, info = build(static, sst_t, chl_t)
    chl_mid = datetime.fromisoformat(chl_t.replace("Z", "+00:00"))
    data = dict(sst=s, chl=c, chlSrcGrid=src, chlAgree=agree, **info, sstTime=sst_t, chlTime=chl_t, sstDate=sst_t[:10],
                chlStart=(chl_mid - timedelta(days=4)).strftime("%Y-%m-%d"),
                chlEnd=(chl_mid + timedelta(days=3)).strftime("%Y-%m-%d"),
                updatedAt=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
                source="NOAA CoastWatch ERDDAP + Copernicus Marine",
                copCheckedToday=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                sstSrc=f"NASA JPL MUR SST v4.1 ({SST_ID})", chlSrc=f"NASA Aqua MODIS chlorophyll 8-day NRT ({CHL_ID})")
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    day = sst_t[:10]
    write_history(data, day)
    print(f"Wrote data for {day}.")
    backup_build(static, data, path)   # only changes the map if OSTIA has a newer day


def check_backup():
    """Fetch the OSTIA backup temperature and print it, without changing the map."""
    with open(os.path.join(DOCS, "static.json")) as f:
        static = json.load(f)
    nx, ny, step = static["nx"], static["ny"], static["step"]
    glon = np.round(static["lon0"] + step * np.arange(nx), 4)
    glat = np.round(static["lat0"] + step * np.arange(ny), 4)
    land = np.frombuffer(base64.b64decode(static["land"]), np.uint8).reshape(ny, nx).astype(bool)
    sst, day = ostia_sst(glat, glon)
    if sst is None:
        raise SystemExit("Backup check: OSTIA not available.")
    sst[land] = np.nan
    print(f"Backup check: OSTIA {day}, {np.isfinite(sst[~land]).mean():.0%} of sea, "
          f"{np.nanmin(sst):.1f} to {np.nanmax(sst):.1f} C, median {np.nanmedian(sst):.2f} C")


if __name__ == "__main__":
    if "--check-backup" in sys.argv:
        check_backup()
    else:
        main(force="--force" in sys.argv)
