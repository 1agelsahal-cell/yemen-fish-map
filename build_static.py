"""
Widen the map grid (docs/static.json) to the whole Yemen coast, Socotra and the
Somali side of the Gulf of Aden, then pad the saved days and seasons onto it.

Run once from the "Widen the map" workflow:   python build_static.py

- Keeps the same 0.018 degree step and lines the new grid up with the old one,
  so every old box keeps its exact place and values.
- Depth and land for the new area come from NOAA ETOPO1 (etopo180), same as before.
- Distance from shore and the coast region are worked out again for the whole grid.
  Water is given to the country with the nearest mainland coast (Socotra counts as
  Yemen). This is an approximate median line, not an official border.
"""
import base64, json, glob, os, sys, time, urllib.request
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")
sys.path.insert(0, HERE)
import update as U  # noqa: E402

STEP = 0.018
WEST, SOUTH, EAST = 41.59, 10.18, 55.0   # north edge stays where it was (about 16.99 N)

# Region codes (the page has the matching names)
RED_N, RED_S, LAHJ_ADEN, ABYAN, SHABWA, HADRAMOUT, MAHRAH_W, MAHRAH_E, SOCOTRA, SOMALIA, DJ_ER, SA_OM = range(12)
YEMEN_REGS = 9


def dec(s, ny, nx):
    return np.frombuffer(base64.b64decode(s), np.uint8).reshape(ny, nx)


def etopo(lat0, lat1, lon0, lon1):
    """ETOPO1 altitude (m, sea negative) as lat, lon, value arrays."""
    q = f"altitude%5B({lat0:.3f}):1:({lat1:.3f})%5D%5B({lon0:.3f}):1:({lon1:.3f})%5D"
    # ETOPO1 is a standard dataset on many ERDDAP servers; NOAA's main one refuses GitHub's runners
    sources = [(h, "etopo180") for h in (
        "https://coastwatch.pfeg.noaa.gov/erddap", "https://upwell.pfeg.noaa.gov/erddap",
        "https://polarwatch.noaa.gov/erddap", "https://oceanwatch.pifsc.noaa.gov/erddap",
        "https://coastwatch.noaa.gov/erddap", "https://pae-paha.pacioos.hawaii.edu/erddap",
        "https://apdrc.soest.hawaii.edu/erddap", "https://erddap.marine.ie/erddap",
        "https://www.ncei.noaa.gov/erddap", "https://erddap.ifremer.fr/erddap")]
    for host, ds in sources:
        url = f"{host}/griddap/{ds}.csv?{q}"
        for i in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "yemen-fish-map static builder"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    txt = r.read().decode()
                rows = txt.splitlines()[2:]
                lat = np.array([float(r.split(",")[0]) for r in rows])
                lon = np.array([float(r.split(",")[1]) for r in rows])
                val = np.array([float(r.split(",")[2]) for r in rows])
                print(f"ETOPO1 from {host}: {len(val)} points")
                return lat, lon, val
            except Exception as e:
                print(f"ETOPO1 {host} try {i + 1} failed: {str(e)[:160]}")
                if getattr(e, "code", None) in (403, 404, 400):
                    break
                time.sleep(15)
    raise SystemExit("Could not download ETOPO1 depth from NOAA; nothing changed.")


def main():
    path = os.path.join(DOCS, "static.json")
    old = json.load(open(path))
    if old.get("regVer") == 2:
        raise SystemExit("The map is already widened.")
    ox, oy = old["nx"], old["ny"]
    a = int(round((old["lon0"] - WEST) / STEP))      # new columns to the west
    b = int(round((old["lat0"] - SOUTH) / STEP))     # new rows to the south
    e = int(round((EAST - (old["lon0"] + STEP * ox)) / STEP))
    nx, ny = a + ox + e, b + oy
    lon0 = round(old["lon0"] - a * STEP, 4)
    lat0 = round(old["lat0"] - b * STEP, 4)
    glon = np.round(lon0 + STEP * np.arange(nx), 4)
    glat = np.round(lat0 + STEP * np.arange(ny), 4)
    print(f"New grid {nx} x {ny} from {lon0} E, {lat0} N (old {ox} x {oy}, offset {a}, {b})")

    cache = os.path.join(HERE, "etopo_wide.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        src = (z["lat"], z["lon"], z["alt"].astype(float))
    else:
        src = etopo(glat[0] - 0.05, glat[-1] + 0.05, glon[0] - 0.05, glon[-1] + 0.05)
        np.savez_compressed(cache, lat=src[0], lon=src[1], alt=np.round(src[2]).astype(np.int16))
    print(f"ETOPO lat {src[0].min():.2f}..{src[0].max():.2f}, lon {src[1].min():.2f}..{src[1].max():.2f}, "
          f"alt {np.nanmin(src[2]):.0f}..{np.nanmax(src[2]):.0f}")
    alt = U.to_grid(*src, glat, glon)
    land = alt > 0
    dep = np.where(land, 255, np.clip(np.round(np.nan_to_num(-alt, nan=1020) / 4), 0, 254)).astype(np.uint8)
    # keep the old boxes exactly as they were
    oland = dec(old["land"], oy, ox).astype(bool)
    land[b:b + oy, a:a + ox] = oland
    dep[b:b + oy, a:a + ox] = dec(old["dep"], oy, ox)
    dep[land] = 255

    # land pieces: Arabia, Africa, Socotra islands; other small islands only count for distance
    lab, n = ndimage.label(land, structure=np.ones((3, 3)))
    LON, LAT = np.meshgrid(glon, glat)

    def comp_at(la, lo):
        j, i = int(round((la - lat0) / STEP)), int(round((lo - lon0) / STEP))
        return lab[j, i]
    arabia, africa = comp_at(15.0, 48.0), comp_at(10.3, 44.0)
    assert arabia and africa and arabia != africa, "could not find the two coasts"
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(n + 1))
    socotra_ids = [k for k in range(1, n + 1) if k not in (arabia, africa) and sizes[k] >= 4
                   and np.all((LAT[lab == k] > 11.9) & (LAT[lab == k] < 12.95) & (LON[lab == k] > 52.0))]
    print(f"{n} land pieces; Socotra group: {len(socotra_ids)} islands")

    creg = np.full(land.shape, 255, np.uint8)       # region of each anchor land cell
    A = lab == arabia
    creg[A] = MAHRAH_E
    creg[A & (LON < 52.021)] = MAHRAH_W
    creg[A & (LON < 51.0)] = HADRAMOUT
    creg[A & (LON < 48.655)] = SHABWA
    creg[A & (LON < 46.8)] = ABYAN
    creg[A & (LON < 45.2)] = LAHJ_ADEN
    creg[A & (LON < 43.55)] = RED_S
    creg[A & (LON < 43.55) & (LAT >= 13.6)] = RED_N
    creg[A & (LAT > 16.38) & (LON < 43.8)] = SA_OM      # Saudi Arabia north of Midi
    creg[A & (LON > 53.11)] = SA_OM                      # Oman east of Ras Darbat Ali
    F = lab == africa
    creg[F] = SOMALIA
    creg[F & (LAT >= 11.45) & (LON < 43.45)] = DJ_ER
    for k in socotra_ids:
        creg[lab == k] = SOCOTRA
    # Yemen's Red Sea islands (Kamaran, Zubayr, Zuqar and the Hanish group) count as Yemen coast
    for k in range(1, n + 1):
        if k in (arabia, africa) or k in socotra_ids:
            continue
        m = lab == k
        if np.all((LAT[m] > 13.5) & (LAT[m] < 15.6) & (LON[m] > 42.0) & (LON[m] < 43.0)):
            creg[m] = np.where(LAT[m] >= 13.6, RED_N, RED_S)
    anchor = creg != 255

    ky = 110.57 * STEP
    kx = 111.32 * np.cos(np.radians(13.6)) * STEP
    dist_km, _ = ndimage.distance_transform_edt(~land, sampling=(ky, kx), return_indices=True)
    _, (jj, ii) = ndimage.distance_transform_edt(~anchor, sampling=(ky, kx), return_indices=True)
    reg = creg[jj, ii]
    dist = np.where(land, 0, np.clip(np.round(dist_km), 0, 254)).astype(np.uint8)

    st = dict(lon0=lon0, lat0=lat0, step=STEP, nx=nx, ny=ny, dep=U.b64(dep), dist=U.b64(dist),
              reg=U.b64(reg), land=U.b64(land.astype(np.uint8)), depSrc=old.get("depSrc", "NOAA ETOPO1 (etopo180)"),
              regVer=2, border="approximate median line, nearest mainland coast")
    sea = ~land
    for r in range(12):
        print(f"region {r}: {int((sea & (reg == r)).sum())} sea boxes")

    # pad saved days, seasons and the current map onto the new grid
    fills = dict(sst=255, chl=0, chlSrcGrid=0, chlAgree=255)
    files = [os.path.join(DOCS, "data.json")] + glob.glob(os.path.join(DOCS, "history", "*.json")) \
        + glob.glob(os.path.join(DOCS, "seasons", "*", "*.json"))
    done = 0
    for f in files:
        if f.endswith("index.json"):
            continue
        d = json.load(open(f))
        ch = False
        for key, fill in fills.items():
            v = d.get(key)
            if isinstance(v, str) and len(base64.b64decode(v)) == ox * oy:
                g = np.full((ny, nx), fill, np.uint8)
                g[b:b + oy, a:a + ox] = dec(v, oy, ox)
                d[key] = U.b64(g)
                ch = True
        if ch:
            with open(f, "w") as fh:
                json.dump(d, fh, separators=(",", ":"))
            done += 1
    print(f"Padded {done} saved files onto the new grid.")
    with open(path, "w") as fh:
        json.dump(st, fh, separators=(",", ":"))
    print("Wrote the wider static.json")


if __name__ == "__main__":
    main()
