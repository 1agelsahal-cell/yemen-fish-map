# Yemen small-fish spot map

An Arabic, zoomable map of likely small surface-fish spots (mackerel first) along the Yemen coast from Bir Ali in Shabwa to Al Ghaydah in Al-Mahrah, out to sea. The sea is split into boxes of about 2 × 2 km and scored from satellite data.

- **Sea temperature:** NASA JPL MUR SST v4.1, daily, via NOAA CoastWatch ERDDAP.
- **Chlorophyll:** NASA Aqua MODIS 8-day composite, via NOAA CoastWatch ERDDAP.
- **Seabed depth:** NOAA ETOPO1 (fixed, in `docs/static.json`).

## How it updates

`.github/workflows/update.yml` runs `update.py` twice a day. It checks NOAA for newer images, and when there are any it rewrites `docs/data.json` and adds a day to `docs/history/` (the last 35 days are kept). The web page in `docs/` scores every box in the browser, so the settings on the page change the result straight away.

To run it by hand: Actions → Daily map update → Run workflow.

## The website

Turn on GitHub Pages: Settings → Pages → Deploy from a branch → `main`, folder `/docs`.

## Important

This is a test model. It estimates where fish are likely from satellite images; it is not a sighting of fish and does not include sea state or wind. Always check the weather and sea warnings before going out.

## Wider map (December 2026)
The grid covers the whole Yemen coast (Red Sea, Gulf of Aden, Al-Mahrah), Socotra and the Somali side.
`build_static.py` (workflow "Widen the map") built it once from ETOPO1 and moved saved days onto it.
Water belongs to the country with the nearest mainland coast (approximate median line, not official).
Somali, Djibouti/Eritrea and Saudi/Oman waters are shown but off in the top 20 by default.
