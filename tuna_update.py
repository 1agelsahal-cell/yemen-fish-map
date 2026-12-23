"""Sea height for the tuna mode of the Yemen fish map.

Fetches today's daily-mean sea surface height (zos) from the Copernicus global
ocean model (GLOBAL_ANALYSISFORECAST_PHY_001_024, 1/12 degree) for the map box
and writes docs/tuna.json. The web page turns it into an eddy layer (height
against its ~150 km surroundings, plus the speed of the flow around eddies).
If this file is missing, the page falls back to the surface currents in
docs/currents.json, so the tuna mode still works.

Called from update.py:  from tuna_update import update_tuna;  update_tuna(static, force)
"""
import base64, json, os
from datetime import datetime, timezone, timedelta
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
PHY_PRODUCT = "GLOBAL_ANALYSISFORECAST_PHY_001_024"
PHY_SSH = "cmems_mod_glo_phy_anfc_0.083deg_P1D-m"   # daily mean 2D fields incl. zos


def encode_ssh(z):
    """Sea height in metres -> base64 int16 millimetres, -32768 = no data."""
    q = np.where(np.isfinite(z), np.clip(np.round(z * 1000), -32767, 32767), -32768).astype("<i2")
    return base64.b64encode(q.tobytes()).decode()


def tuna_due(path):
    """Copernicus issues the run once a day around 12:00 UTC; fetch once after 14:00 UTC."""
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


def sea_height(static):
    if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
        print("Sea height: no Copernicus login saved, skipped.")
        return None
    import copernicusmarine
    cands = [PHY_SSH]
    try:
        cat = copernicusmarine.describe(product_id=PHY_PRODUCT, disable_progress_bar=True)
        ids = [d.dataset_id for p in cat.products for d in p.datasets]
        print("Sea height: datasets in product:", ", ".join(ids))
        cands += [i for i in ids if "P1D" in i and i != PHY_SSH and "-cur_" not in i]
    except Exception as e:
        print(f"Sea height describe failed ({e}); trying {PHY_SSH}")
    nx, ny, step = static["nx"], static["ny"], static["step"]
    lo0, la0 = static["lon0"] - 0.2, static["lat0"] - 0.2
    lo1, la1 = static["lon0"] + step * nx + 0.2, static["lat0"] + step * ny + 0.2
    now = datetime.now(timezone.utc)
    yday = (now + timedelta(hours=3)).date()      # today in Yemen
    ds = None
    for ds_id in cands:
        try:
            ds = copernicusmarine.open_dataset(
                dataset_id=ds_id, variables=["zos"],
                minimum_longitude=lo0, maximum_longitude=lo1, minimum_latitude=la0, maximum_latitude=la1,
                start_datetime=(yday - timedelta(days=1)).strftime("%Y-%m-%dT00:00:00"),
                end_datetime=yday.strftime("%Y-%m-%dT23:59:59"))
            break
        except Exception as e:
            print(f"Sea height: {ds_id} has no usable zos ({str(e)[:120]})")
    if ds is None:
        print("Sea height: no dataset with zos found.")
        return None
    if "depth" in ds.dims:
        ds = ds.isel(depth=0)
    ds = ds.sortby("latitude").sortby("longitude")
    lat, lon = ds["latitude"].values, ds["longitude"].values
    # newest day with enough sea values
    for k in range(ds.sizes["time"] - 1, -1, -1):
        z = ds["zos"].isel(time=k).values.astype(float)
        if np.isfinite(z).mean() >= 0.3:
            day = str(np.datetime_as_string(ds["time"].values[k], unit="D"))
            break
    else:
        print("Sea height: no usable day.")
        return None
    print(f"Sea height {ds_id}: {day}, grid {len(lon)} x {len(lat)}, "
          f"range {np.nanmin(z):.3f} to {np.nanmax(z):.3f} m")
    return dict(dataset=ds_id, date=day, lon0=round(float(lon[0]), 5), lat0=round(float(lat[0]), 5),
                dlon=round(float(lon[1] - lon[0]), 6), dlat=round(float(lat[1] - lat[0]), 6),
                nx=int(len(lon)), ny=int(len(lat)), unit="mm", ssh=encode_ssh(z),
                fetchedAt=now.strftime("%Y-%m-%dT%H:%MZ"))


def update_tuna(static, force=False):
    path = os.path.join(DOCS, "tuna.json")
    if not (force or tuna_due(path)):
        print("Sea height: up to date.")
        return
    try:
        t = sea_height(static)
    except Exception as e:      # never break the mackerel map update
        print(f"Sea height failed: {e}")
        return
    if t:
        with open(path, "w") as f:
            json.dump(t, f, separators=(",", ":"))
        print("Wrote tuna.json")
        save_ssh_history(t)


def save_ssh_history(t, keep_days=35):
    """Keep each day's sea height in docs/history/ssh/ so the day picker can show
    past tuna maps with eddies. Same 35 days as the rest of the history."""
    hist = os.path.join(DOCS, "history", "ssh")
    os.makedirs(hist, exist_ok=True)
    with open(os.path.join(hist, f"{t['date']}.json"), "w") as f:
        json.dump({k: v for k, v in t.items() if k != "fetchedAt"}, f, separators=(",", ":"))
    cutoff = (datetime.fromisoformat(t["date"]) - timedelta(days=keep_days)).strftime("%Y-%m-%d")
    for name in os.listdir(hist):
        if name.endswith(".json") and name[:10] < cutoff:
            os.remove(os.path.join(hist, name))
