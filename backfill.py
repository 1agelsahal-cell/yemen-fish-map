"""Download past mackerel seasons (June to September) for the map's day picker.

Runs in GitHub Actions ("Backfill past seasons", started by hand). For each day it saves
the sea temperature, chlorophyll and sea height on the map's 2 x 2 km grid in
docs/seasons/YYYY/YYYY-MM-DD.json, and lists all saved days in docs/seasons/index.json.
Days already saved are skipped, so a stopped run can simply be started again.

Sources, best first:
  sea temperature  NASA MUR (1 km) from NOAA ERDDAP, else Met Office OSTIA (about 5 km) from Copernicus
  chlorophyll      Copernicus gap-free daily (4 km), multi-year archive first, then near-real-time
  sea height       Copernicus/DUACS satellite altimetry (about 14 km), multi-year first, then near-real-time

Usage:  python backfill.py 2025                    (June 1 to September 30)
        python backfill.py 2026 --max-days 40      (stop after 40 new days)
        python backfill.py 2025 --start 2025-07-01 --end 2025-07-31
"""
import argparse, json, os, sys, time
from datetime import date, timedelta
import numpy as np
import base64
import update as U
from tuna_update import encode_ssh

SEAS = os.path.join(U.DOCS, "seasons")
CHL_PRODUCTS = ["OCEANCOLOUR_GLO_BGC_L4_MY_009_104", "OCEANCOLOUR_GLO_BGC_L4_NRT_009_102"]
SST_PRODUCTS = ["SST_GLO_SST_L4_NRT_OBSERVATIONS_010_001", "SST_GLO_SST_L4_REP_OBSERVATIONS_010_011"]
SSH_PRODUCTS = ["SEALEVEL_GLO_PHY_L4_MY_008_047", "SEALEVEL_GLO_PHY_L4_NRT_008_046"]


def map_grid():
    with open(os.path.join(U.DOCS, "static.json")) as f:
        st = json.load(f)
    nx, ny, step = st["nx"], st["ny"], st["step"]
    glon = np.round(st["lon0"] + step * np.arange(nx), 4)
    glat = np.round(st["lat0"] + step * np.arange(ny), 4)
    land = np.frombuffer(base64.b64decode(st["land"]), np.uint8).reshape(ny, nx).astype(bool)
    return glat, glon, land


class Cop:
    """One Copernicus variable over the whole date range, from the first product/dataset that has it."""

    def __init__(self, products, var, need, start, end, box, avoid=()):
        self.sets = []          # (dataset id, xarray dataset, {day: index})
        if not os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME"):
            print(f"{var}: no Copernicus login, skipped.")
            return
        import copernicusmarine
        lo0, lo1, la0, la1 = box
        for pid in products:
            try:
                cat = copernicusmarine.describe(product_id=pid, disable_progress_bar=True)
                ids = [d.dataset_id for p in cat.products for d in p.datasets]
            except Exception as e:
                print(f"{var}: {pid} not listed ({str(e)[:100]})")
                continue
            ids = [i for i in ids if all(n in i for n in need) and not any(a in i.upper() for a in avoid)]
            for ds_id in ids:
                try:
                    ds = copernicusmarine.open_dataset(
                        dataset_id=ds_id, variables=[var],
                        minimum_longitude=lo0, maximum_longitude=lo1, minimum_latitude=la0, maximum_latitude=la1,
                        start_datetime=f"{start}T00:00:00", end_datetime=f"{end}T23:59:59")
                except Exception as e:
                    print(f"{var}: {ds_id} not usable ({str(e)[:120]})")
                    continue
                if "depth" in ds.dims:
                    ds = ds.isel(depth=0)
                ds = ds.sortby("latitude").sortby("longitude")
                days = [str(d) for d in np.datetime_as_string(ds["time"].values, unit="D")]
                if days:
                    print(f"{var}: {ds_id} has {len(days)} days ({days[0]} to {days[-1]})")
                    self.sets.append((ds_id, ds, {d: k for k, d in enumerate(days)}))
                    break   # one dataset per product is enough
        self.var = var

    def day(self, d):
        """(values, latitudes, longitudes, dataset id) for one day, or None."""
        for ds_id, ds, idx in self.sets:
            if d in idx:
                v = ds[self.var].isel(time=idx[d]).values.astype(float)
                if np.isfinite(v).mean() > 0.3:
                    return v, ds["latitude"].values, ds["longitude"].values, ds_id
        return None


def regrid(v, lat, lon, glat, glon):
    L_, O_ = np.meshgrid(lat, lon, indexing="ij")
    return U.to_grid(L_.ravel(), O_.ravel(), v.ravel(), glat, glon)


def mur(d, glat, glon):
    la0, la1, lo0, lo1 = glat[0] - 0.05, glat[-1] + 0.05, glon[0] - 0.05, glon[-1] + 0.05
    txt = U.get(f"{U.ERDDAP}{U.SST_ID}.csv?" + U.q(
        f"{U.SST_VAR}[({d}T09:00:00Z)][({la0:.2f}):2:({la1:.2f})][({lo0:.2f}):2:({lo1:.2f})]"), tries=3)
    return U.to_grid(*U.read_points(txt), glat, glon)


def write_index():
    out = {}
    if os.path.isdir(SEAS):
        for y in sorted(os.listdir(SEAS)):
            p = os.path.join(SEAS, y)
            if os.path.isdir(p):
                days = sorted(n[:10] for n in os.listdir(p) if n.endswith(".json"))
                if days:
                    out[y] = days
    with open(os.path.join(SEAS, "index.json"), "w") as f:
        json.dump(out, f)
    print("Seasons saved:", {y: len(v) for y, v in out.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--max-days", type=int, default=130)
    ap.add_argument("--history", action="store_true", help="save into the saved days (docs/history) instead of a season")
    a = ap.parse_args()
    start = a.start or f"{a.year}-06-01"
    end = a.end or f"{a.year}-09-30"
    glat, glon, land = map_grid()
    sea = ~land
    grid_id = f"{len(glon)}x{len(glat)}"   # days saved on an older, smaller grid are made again
    out_dir = os.path.join(U.DOCS, "history") if a.history else os.path.join(SEAS, str(a.year))
    os.makedirs(out_dir, exist_ok=True)
    box = (float(glon[0]) - 0.2, float(glon[-1]) + 0.2, float(glat[0]) - 0.2, float(glat[-1]) + 0.2)
    chl = Cop(CHL_PRODUCTS, "CHL", ["gapfree", "P1D"], start, end, box)
    ost = Cop(SST_PRODUCTS, "analysed_sst", ["SST"], start, end, box, avoid=("ANOM",))
    ssh = Cop(SSH_PRODUCTS, "adt", ["P1D"], start, end, box)
    noaa_ok = True
    done = 0
    d = date.fromisoformat(start)
    while d <= date.fromisoformat(end) and done < a.max_days:
        day = d.isoformat()
        d += timedelta(days=1)
        path = os.path.join(out_dir, f"{day}.json")
        if os.path.exists(path):
            try:
                old_rec = json.load(open(path))
                if old_rec.get("grid") == grid_id or len(base64.b64decode(old_rec.get("sst", ""))) == sea.size:
                    continue
            except Exception:
                pass
        sst, sst_src = None, None
        if noaa_ok:
            try:
                sst = mur(day, glat, glon)
                sst_src = f"NASA JPL MUR SST v4.1 ({U.SST_ID})"
            except SystemExit as e:
                print(f"{day}: NOAA MUR failed ({e}); using Copernicus OSTIA from now on.")
                noaa_ok = False
        if sst is None or np.isfinite(sst[sea]).mean() < 0.9:
            o = ost.day(day)
            if o is not None:
                v = o[0] - 273.15 if np.nanmean(o[0]) > 100 else o[0]
                sst = regrid(v, o[1], o[2], glat, glon)
                sst_src = f"Met Office OSTIA via Copernicus Marine ({o[3]})"
        if sst is None:
            print(f"{day}: no sea temperature, skipped.")
            continue
        sst[land] = np.nan
        if np.isfinite(sst[sea]).mean() < 0.9:
            print(f"{day}: sea temperature has too many gaps, skipped.")
            continue
        c = chl.day(day)
        if c is not None:
            cg = regrid(c[0], c[1], c[2], glat, glon)
            cg[land] = np.nan
            blended, src, _agree, _off = U.blend_chl(land, None, None, cg, None)
            chl_src = f"Copernicus gap-free daily chlorophyll ({c[3]})"
        else:
            blended = np.full(land.shape, np.nan)
            src = np.zeros(land.shape, np.uint8)
            chl_src = "none"
        s_, c_ = U.encode(sst, blended, land)
        rec = dict(grid=grid_id, sst=s_, chl=c_, chlSrcGrid=U.b64(src), sstDate=day, chlStart=day, chlEnd=day,
                   copDate=day if c is not None else None, sstSrc=sst_src, chlSrc=chl_src,
                   sstBackup=sst_src.startswith("Met Office"))
        h = ssh.day(day)
        if h is not None:
            z, hlat, hlon, hid = h
            rec["ssh"] = dict(dataset=hid, date=day, lon0=round(float(hlon[0]), 5), lat0=round(float(hlat[0]), 5),
                              dlon=round(float(hlon[1] - hlon[0]), 6), dlat=round(float(hlat[1] - hlat[0]), 6),
                              nx=int(len(hlon)), ny=int(len(hlat)), unit="mm", ssh=encode_ssh(z))
        with open(path, "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        done += 1
        print(f"{day}: saved (SST {np.nanmin(sst):.1f}-{np.nanmax(sst):.1f} C, "
              f"chlorophyll {'yes' if c is not None else 'no'}, sea height {'yes' if h is not None else 'no'})")
        if done % 10 == 0 and not a.history:
            write_index()
    if a.history:
        hist = out_dir
        days = sorted(n[:10] for n in os.listdir(hist) if n.endswith(".json") and n != "index.json")
        with open(os.path.join(hist, "index.json"), "w") as f:
            json.dump({"days": days}, f)
        print(f"Saved days now: {days}")
    else:
        write_index()
    print(f"Saved {done} new days for {a.year}.")


if __name__ == "__main__":
    main()
