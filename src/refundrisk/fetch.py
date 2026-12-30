"""Download the public inputs, once each, into data/raw."""

import html
import http.cookiejar
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

AGENT = {"User-Agent": "public-data-client/1.0"}
ONTIME = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
T100 = "https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=GEE&QO_fu146_anzr=Nv4%20Pn44vr45"
FARES = "https://data.transportation.gov/resource/{table}.csv?$select={cols}&$where=year>=2023&$limit=400000"
T100_FIELDS = [
    "DEPARTURES_SCHEDULED", "DEPARTURES_PERFORMED", "SEATS", "PASSENGERS",
    "UNIQUE_CARRIER", "ORIGIN", "DEST", "YEAR", "MONTH", "CLASS",
]  # fmt: skip


def _save(response, out):
    part = out.with_suffix(out.suffix + ".part")
    with part.open("wb") as f:
        shutil.copyfileobj(response, f)
    if out.suffix == ".zip" and not zipfile.is_zipfile(part):
        part.unlink()
        raise RuntimeError(f"the server did not return a zip for {out.name}; try again later")
    part.rename(out)


def _get(url, out):
    if not out.exists():
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as r:
            _save(r, out)


def ontime(folder, year, month):
    _get(ONTIME.format(year=year, month=month), Path(folder) / f"ontime_{year}_{month}.zip")


def t100(folder, year):
    """T-100 has no direct link: fill in the public download form instead."""
    out = Path(folder) / f"t100_{year}.zip"
    if out.exists():
        return
    jar = urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    web = urllib.request.build_opener(jar)
    web.addheaders = list(AGENT.items())
    page = web.open(T100, timeout=60).read().decode(errors="ignore")
    form = {}
    for tag in re.findall(r'<input[^>]*type="hidden"[^>]*>', page):
        name, value = re.search(r'name="([^"]*)"', tag), re.search(r'value="([^"]*)"', tag)
        if name:
            form[name[1]] = html.unescape(value[1]) if value else ""
    form |= {"cboGeography": "All", "cboYear": str(year), "cboPeriod": "All", "btnDownload": "Download"}
    form |= dict.fromkeys(T100_FIELDS, "on")
    with web.open(T100, urllib.parse.urlencode(form).encode(), timeout=300) as r:
        _save(r, out)


def fares(folder):
    a = "year,quarter,airport_1,airport_2,nsmiles,passengers,fare"
    b = "year,quarter,citymarketid_1,citymarketid_2,nsmiles,passengers,fare"
    _get(FARES.format(table="tfrh-tu9e", cols=a), Path(folder) / "fares_table1a.csv")
    _get(FARES.format(table="yj5y-b2ir", cols=b), Path(folder) / "fares_table6.csv")
