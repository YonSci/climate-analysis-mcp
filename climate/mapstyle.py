"""Publication style of the Africa map series: page, type, lines, colours, classes and wording, all in one place.

Class limits come from maps.py, so both styles always classify in the same way. Nothing here changes a value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import drought, maps, rainy_season, registry
from .config import BASE as SPAN, BASELINE

# ------------------------------------------------------------------ page, in mm from the top left corner
PAGE = (180.0, 205.0)
MARGIN = 6.0
HEADER = (6.0, 6.0, 168.0, 19.0)            # x, y, width, height
MAP = (6.0, 25.0, 136.0, 125.0)
MAP_REGION = (6.0, 25.0, 136.0, 157.0)      # one country or group: the map also takes the place of the island views
LOCATOR = (146.0, 151.0, 28.0, 31.0)
KEY = (146.0, 25.0, 28.0, 125.0)
STRIP = (6.0, 150.0, 168.0, 32.0)
FOOTER = (6.0, 182.0, 168.0, 17.0)
VIEW = (32.0, 2.0, 11.0, 20.0)              # island views: width, gutter, top inside the strip, height

# Frame in Africa Albers metres: the extent of the existing maps, widened by 0.08 % to the shape of the map panel
FRAME = (-5534323.0, 3661517.0, -4139213.0, 4312825.0)          # x0, x1, y0, y1

DPI = 600
PREVIEW_DPI = 200

# ------------------------------------------------------------------ type (pt at final size) and lines (pt)
FONT = "Source Sans 3"
SIZE = {"series": 8.0, "title": 14.0, "subtitle": 9.0, "key": 8.0, "symbol": 7.5, "label": 7.0, "credit": 7.0}
INK, QUIET, RULE = "#1d1f21", "#54585c", "#c4c8cb"
LINE = {"coast": 0.45, "islet": 0.15, "border": 0.32, "lake": 0.3, "graticule": 0.25, "hatch": 0.28, "frame": 0.25}
OCEAN, EXCLUDED, NO_DATA = "#ffffff", "#ffffff", "#c3c5c6"
COAST, GRATICULE = "#45494c", "#dadee1"
LAKE = {"dark": "#3b688a", "light": "#c9dceb"}
BORDER = {"dark": "#4b4f52", "light": "#d8d3cc"}        # one thin line: the tone that shows on the colours below it
HATCH = {"excluded": "#a4a8ab", "untested": "#94989b", "main": "//////", "island": "/////////"}      # colours, and density on the maps
DOT = {"size": 1.25, "edge": 0.2, "block": 4}           # diameter in pt; one dot for each block of 4 x 4 cells

# ------------------------------------------------------------------ colours: anchors from light to dark, or from negative to positive
RAIN = ["#e2eff9", "#b9d7ef", "#82b6de", "#4c8fc6", "#286ba4", "#174d7e", "#103556"]
DRYNESS = ["#fff4cf", "#fbdf97", "#f3bd5b", "#dd9035", "#b56420", "#844012", "#552408"]
HEAT = ["#fdeee3", "#f9cfb0", "#f1a676", "#dd7a42", "#b45320", "#75330f", "#431a05"]
WETTER = ["#85470f", "#b37a3b", "#d8b27c", "#f0efea", "#9ccfc7", "#4b9f95", "#005c53"]
DRIER = WETTER[::-1]
WARMER = ["#1c5a9c", "#5f98cf", "#a9c9e6", "#f0efea", "#f0b7a2", "#d56a50", "#8f2418"]
BROWN_GREEN = ["#6e380b", "#b37a3b", "#e0c49a", "#f0efea", "#b9d8a6", "#5fa35a", "#0c4f27"]
YEARS = maps.YEARS
ZONES = ["#8c6bb1", "#e0a030", "#238b45", "#d6604d", "#9ecae1", "#1b5e8c", "#a6c85a", "#5a5a5a"]
PALETTE = [(maps.BLUE, RAIN), (maps.DRY, DRYNESS), (maps.DRY[::-1], DRYNESS[::-1]), (maps.ORANGE, HEAT), (maps.WET, WETTER), (maps.DRIER, DRIER),
           (maps.HOT, WARMER), (maps.YEARS, YEARS), (maps.WETNESS, maps.WETNESS), (maps.GREEN, maps.GREEN), (maps.BROWN_GREEN, BROWN_GREEN), (maps.CONDITION, maps.CONDITION),
           (maps.MONTH_RING, maps.MONTH_RING), (maps.SUPPORTED, maps.SUPPORTED), (["#e0a030", "#1b5e8c"], ["#e0a030", "#1b5e8c"])]

ISLANDS = {   # name on the map, west, south, east, north, and what the view leaves out
    "Cabo Verde": ("Cabo Verde", (-25.6, 14.55, -22.4, 17.45), None),
    "São Tomé and Príncipe": ("São Tomé and\nPríncipe", (6.15, -0.2, 7.75, 1.95), None),
    "Comoros": ("Comoros", (42.95, -12.7, 44.85, -11.15), None),
    "Seychelles": ("Seychelles\n(inner islands)", (55.0, -5.0, 56.15, -4.0), "the outer islands (Aldabra, Amirante, Farquhar and others)"),
    "Mauritius": ("Mauritius\n(main island)", (57.1, -20.75, 58.0, -19.75), "Rodrigues, Agalega and the smaller islands"),
}


def register_fonts():
    from pathlib import Path

    import matplotlib as mpl
    from matplotlib import font_manager as fm
    if FONT not in {f.name for f in fm.fontManager.ttflist}:
        for f in (Path(__file__).parent / "fonts").glob("*.ttf"):
            fm.fontManager.addfont(f)
    return {"font.family": FONT, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": LINE["hatch"], "axes.unicode_minus": True,
            "mathtext.fontset": "custom", "svg.fonttype": "none", "path.simplify": False}


# ------------------------------------------------------------------ colour arithmetic (OKLab)
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def linear(hexes):
    v = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in hexes])
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def to_hex(lin):
    v = np.clip(lin, 0, 1)
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return ["#" + "".join(f"{round(c * 255):02x}" for c in row) for row in v]


def oklab(lin):
    return np.cbrt(np.asarray(lin) @ _M1.T) @ _M2.T


def shades(anchors, n: int) -> list[str]:
    """n colours along the anchors with equal steps of perceived difference; the ends are the end anchors."""
    fine = np.linspace(0, len(anchors) - 1, 601)
    a = oklab(linear(anchors))
    lab = np.column_stack([np.interp(fine, range(len(anchors)), a[:, k]) for k in range(3)])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lab, axis=0), axis=1))]
    lab = np.column_stack([np.interp(np.linspace(0, s[-1], n), s, lab[:, k]) for k in range(3)])
    return to_hex((lab @ np.linalg.inv(_M2).T) ** 3 @ np.linalg.inv(_M1).T)


def diverging(anchors, n: int) -> list[str]:
    """Both arms on their own, so the neutral middle is exact; the first step away from it is a clear one."""
    k, mid = n // 2, len(anchors) // 2
    if n % 2 == 0:
        return shades(anchors, n)
    low, high = shades(anchors[:mid + 1], k + 1), shades(anchors[mid:], k + 1)
    return low[:-1] + [anchors[mid]] + high[1:]


# ------------------------------------------------------------------ wording
def number(x, plus=False) -> str:
    t = f"{abs(x):,.10g}"
    return ("−" if x < 0 else "+" if plus and x > 0 else "") + t


def signed(p) -> bool:
    """A plus sign belongs to changes and differences. Percent of normal has two directions, but no negative values."""
    return p.kind == "diverging" and min(p.breaks) < 0


def typeset(t: str) -> str:
    """Year and month ranges with en dashes, real minus signs."""
    t = re.sub(r"(?<=\d{4})-(?=\d{4})", "–", t)
    t = re.sub(r"(?<=[a-z])-(?=(?:January|February|March|April|May|June|July|August|September|October|November|December)\b)", "–", t)
    t = re.sub(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(?=[A-Z])", r"\1–", t)
    return re.sub(r"(?<![\w–])-(?=\d)", "−", t).replace("'", "’")


@dataclass
class Product:
    """Wording, classes and colours of one map. In the key texts, a number never leaves its unit."""
    title: str
    subtitle: str
    key: str
    breaks: list
    colors: list
    period: str
    kind: str                                   # sequential, diverging or categories
    labels: list | None = None                  # one text for each class; None = numbers at the class limits
    up: str = ""                                # direction words of a diverging key
    down: str = ""
    excluded: str = ""                          # why a covered cell has no value
    untested: str = ""
    significance: str | None = None             # name of the flag variable
    names: dict = field(default_factory=dict)
    scale: str = "fixed"                        # fixed classes, or adaptive ones made for this map

    def __setattr__(self, k, v):
        if k in ("excluded", "untested"):
            v = re.sub(r"(?<=\d) (?=mm|wet)", "\u00a0", v)
        super().__setattr__(k, v)


# title of a mean over years, title of one year, what is measured, key
INDEX = {
    "CDD": ("Mean annual longest dry spell", "Longest dry spell", "Daily rainfall < 1 mm · Spells may cross 31 December", "Duration (days)"),
    "CDDcal": ("Mean longest dry spell within the calendar year", "Longest dry spell within the calendar year", "Daily rainfall < 1 mm · Spells split at 31 December", "Duration (days)"),
    "PRCPTOT": ("Mean annual rainfall on wet days", "Annual rainfall on wet days", "Annual totals include days with at least 1 mm of rain", "Rainfall (mm/year)"),
    "R95pTOT": ("Share of annual rainfall from very wet days", "Share of annual rainfall from very wet days", "Very wet: above the 95th percentile of wet days in {b}", "Share (%)"),
    "R95p": ("Mean annual rainfall on very wet days", "Annual rainfall on very wet days", "Very wet: above the 95th percentile of wet days in {b}", "Rainfall (mm/year)"),
    "Rx5day": ("Mean annual wettest five-day period", "Wettest five-day period", "Largest rainfall total over five days in a row", "Rainfall (mm)"),
    "R1mm": ("Mean annual number of wet days", "Number of wet days", "Days with at least 1 mm of rain", "Wet days (days/year)"),
    "R20mm": ("Mean annual number of very heavy rain days", "Number of very heavy rain days", "Days with at least 20 mm of rain", "Days (days/year)"),
    "SDII": ("Mean rainfall per wet day", "Rainfall per wet day", "Wet days: at least 1 mm of rain", "Intensity (mm/day)"),
    "TXx": ("Mean annual hottest day", "Hottest day of the year", "Highest daily maximum temperature of each year", "Temperature (°C)"),
    "TXge35": ("Mean annual number of very hot days", "Number of very hot days", "Days with a maximum temperature of 35 °C or more", "Days (days/year)"),
    "WSDI": ("Mean annual days in warm spells", "Days in warm spells", "At least six days in a row above the 90th percentile of {b}", "Days (days/year)"),
}
INDEX.update({k: (i.map.mean, i.map.one, i.map.what, i.map.key) for k, i in registry.from_registry().items()})
ANOMALY = {"SPI": "rainfall", "SPEI": "water-balance", "SSMI": "soil-moisture"}
SPI = {"SPI12": ("rainfall", "SPI-12"), "SPEI12": ("water-balance", "SPEI-12")}
DROUGHT = {
    "pct_months_le_1": ("Share of months in moderate drought or worse", "Months with SPI-12 of −1 or lower", "Share (% of months)"),
    "pct_months_le_1_5": ("Share of months in severe drought or worse", "Months with SPI-12 of −1.5 or lower", "Share (% of months)"),
    "pct_months_le_2": ("Share of months in extreme drought", "Months with SPI-12 of −2 or lower", "Share (% of months)"),
    "change_pct_months_le_1": ("Change in the share of months in drought", "Months with SPI-12 of −1 or lower", "Change (percentage points)"),
    "mean": ("Mean monthly SPI-12", "All months, relative to {b}", "SPI-12 (standard units)"),
    "minimum": ("Lowest monthly SPI-12", f"{SPAN[1] - SPAN[0] + 1} baseline years cannot grade values below −3", "SPI-12 (standard units)"),
    "minimum_year": ("Year of the lowest monthly SPI-12", "SPI-12 relative to {b}", "Year"),
    "longest_drought": ("Longest run of months in drought", "Months in a row with SPI-12 of −1 or lower", "Duration (months)"),
    "longest_event": ("Longest drought event", "Months in a row with SPI-12 below 0, reaching −1", "Duration (months)"),
    "longest_event_mean": ("Mean SPI-12 of the longest drought event", "Months in a row with SPI-12 below 0, reaching −1", "SPI-12 (standard units)"),
    "longest_event_minimum": ("Lowest SPI-12 of the longest drought event", "Months in a row with SPI-12 below 0, reaching −1", "SPI-12 (standard units)"),
    "max_severity": ("Severity of the most severe drought event", "Sum of monthly SPI-12 below 0, sign reversed", "Severity (sum of SPI-12)"),
    "recovery": ("Mean time to recover from drought", "From the lowest SPI-12 of an event to its end", "Duration (months)"),
    "events": ("Number of drought events", "SPI-12 below 0 without a break, reaching −1", "Drought events"),
    "latest_percentile": ("Soil moisture percentile", "Soil moisture (0–1 m), relative to {b}", "Percentile"),
    "latest": ("12-month rainfall anomaly", "SPI-12 for January–December, relative to {b}", "SPI-12 (standard units)"),
}
SPELL = {
    "longest": ("longest dry spell", "Duration (days)", "Change (days)"),
    "spells_7": ("dry spells of 7 days or more", "Number per season", "Change (number per season)"),
    "spells_10": ("dry spells of 10 days or more", "Number per season", "Change (number per season)"),
    "spells_15": ("dry spells of 15 days or more", "Number per season", "Change (number per season)"),
    "seasons_with_15": ("rainy seasons with a dry spell of 15 days or more", "Share (% of seasons)", "Change (percentage points)"),
}
RAINS = {"main": ("the main rains", "main rainy season"), "second": ("the second rains", "second rainy season")}
QUANTITY = {"rainfall": "rainfall", "tmax": "maximum temperature", "tmin": "minimum temperature", "tmean": "mean temperature", **{k: typeset(v[0]).replace("(0-1", "(0–1") for k, v in maps.STATE.items()}}
DEFINITION = {"rainfall": "", "tmax": "Mean of the daily maximum temperature", "tmin": "Mean of the daily minimum temperature", "tmean": "Mean of all hours", "humidity": "From monthly mean temperature and dew point", "vpd": "From monthly mean temperature and dew point", "soil_moisture": "ERA5 land model, share of the soil volume"}


def describe(ds, da, variable: str, years, scale: str = "auto") -> Product:
    """Wording, classes and colours of one map. Class limits are those of the standard maps."""
    subject, season = ds.attrs.get("variable", variable), ds.attrs.get("season", "annual")
    _, _, lev, ramp, why, _ = maps._style(ds, da, variable, years)
    v = da.values
    base = typeset(f"{BASELINE[0][:4]}-{BASELINE[1][:4]}")
    usual, lev = lev, maps.class_limits(v, lev, ramp, variable, scale)
    anchors = next(new for old, new in PALETTE if old == ramp)
    div = ramp in maps.DIVERGING
    n = len(lev) + 1
    colors = diverging(anchors, n) if div else shades(anchors, n)
    p = Product("", "", "", [float(x) for x in lev], colors, "", "diverging" if div else "sequential")
    p.scale = maps.scale_used(usual, lev)
    arid = "annual mean below 100 mm"
    if why:
        p.excluded = {maps.ARID: arid, maps.SOIL: f"annual mean below {maps.SOIL_MM:.0f} mm (breaks in the soil data)", maps.ARID_SEASON: "mean <100 mm/year or <25 mm/season"}.get(why, why)

    if x := maps.extra(ds, da, variable):
        p.period = x.get("year") or typeset(str(da.attrs.get("period", ""))).replace("_vs_", " minus ")
        p.title, p.key, p.up, p.down, p.significance = typeset(x["title"]), x["key"], x["up"], x["down"], x["sig"]
        p.subtitle = typeset(x["sub"]) if subject in ("return_levels", "one_month", "event") else f"{p.period} · {typeset(x['sub'])}"
        p.excluded = {maps.ARID: arid}.get(x["why"], x["why"] or "")
        p.untested = x.get("untested", "a season without a date") if x["sig"] else ""
        if x["dates"]:
            p.labels = [f"before {maps.day_text(lev[0])}", *(f"from {maps.day_text(q)}" for q in lev)]
        if x.get("labels"):
            p.labels = list(x["labels"])
            p.colors = list(ramp) if len(ramp) == n else p.colors
        return p
    if (variable in INDEX or variable in SPI) and "month" not in ds.attrs:
        a, b = years
        p.period = typeset(f"{a}-{b}") if a != b else str(a)
        if variable in SPI:
            what, short = SPI[variable]
            p.key, p.up, p.down = f"{short} (standard units)", "Wetter", "Drier"
            p.title = f"12-month {what} anomaly in {a}" if a == b else f"Mean 12-month {what} anomaly"
            p.subtitle = f"January–December {a} · {short} relative to {base}" if a == b else f"{p.period} · Mean of the January–December {short} · Relative to {base}"
        else:
            mean, one, what, p.key = INDEX[variable]
            p.title = mean if a != b else f"{one} in {a}"
            p.subtitle = f"{p.period} · {what.format(b=base)}"
            if variable in ("R95p", "R95pTOT"):
                p.excluded = "fewer than 100 wet days in " + base
            elif variable == "SDII":
                p.excluded = "no wet day in any year" if a != b else "no wet day in the year"
            elif variable in registry.from_registry():
                i = registry.get(variable)
                p.excluded, p.up, p.down = (i.excluded or "").format(b=base), i.map.up, i.map.down
        return p

    formula = " · Penman–Monteith" if ds.attrs.get("evaporation") == "penman_monteith" else ""          # two maps of SPEI must not look the same
    n = drought.scale_of(subject)
    if n and variable == subject:                   # one month of every year
        a, b = years
        months = typeset(drought.window(n, ds.attrs["month"]))
        p.period, p.key, p.up, p.down = typeset(f"{a}-{b}") if a != b else str(a), f"{drought.label(subject)} (standard units)", "Wetter", "Drier"
        what = ANOMALY[subject.rstrip("0123456789")]
        name = "Monthly" if n == 1 else f"{n}-month"
        p.title = f"{name} {what} anomaly {'in' if n == 1 else 'to'} {drought.MONTHS[ds.attrs['month'] - 1]} {a}" if a == b else f"Mean {name.lower()} {what} anomaly"
        p.subtitle = f"{months[0].upper()}{months[1:]} {a} · {drought.label(subject)} relative to {base}" if a == b else f"{p.period} · {drought.label(subject)} for {months} · Relative to {base}"
        if n < 12 and "SPI" in subject:
            p.excluded = "dry season, or annual mean below 100 mm"
        p.subtitle += formula
        return p
    if n:
        p.period = typeset(season)
        name, what, p.key = (t.replace("SPI-12", drought.label(subject)).replace("12-month rainfall", f"{n}-month {ANOMALY[subject.rstrip('0123456789')]}") for t in DROUGHT[variable])
        if n < 12 and "SPI" in subject and variable == "latest":
            p.excluded = "dry season, or annual mean below 100 mm"
        p.title, p.subtitle = name, f"{p.period} · {what.format(b=base)}"
        if variable == "change_pct_months_le_1":
            p.subtitle, p.up, p.down = f"{p.period} minus {base} · {what}", "More drought", "Less drought"
        elif variable in ("mean", "latest"):
            p.up, p.down = "Wetter", "Drier"
        if variable == "latest":
            p.period = season[-4:]
            w = typeset(drought.window(n, 12))
            p.title, p.subtitle = f"{name} in {p.period}" if n == 12 else f"{name} {'in' if n == 1 else 'to'} December {p.period}", f"{w[0].upper()}{w[1:]} {p.period} · {drought.label(subject)} relative to {base}"
        elif variable == "latest_percentile":
            p.period, p.up, p.down = season[-4:], "Wetter", "Drier"
            w = typeset(drought.window(n, 12))
            p.subtitle = f"{w[0].upper()}{w[1:]} {p.period} · Relative to {base}"
            p.labels = [f"<{lev[0]:g}", *(f"{a:g}–{b:g}" for a, b in zip(lev, lev[1:])), f"≥{lev[-1]:g}"]
        elif variable == "events":
            p.labels = ["None", *(f"{a + 0.5:.0f}" if b - a == 1 else f"{a + 0.5:.0f}–{b - 0.5:.0f}" for a, b in zip(lev, lev[1:])), f"≥{lev[-1] + 0.5:.0f}"]
        elif variable == "minimum_year":
            p.labels = [f"≤{lev[0] - 1:.0f}", *(f"{a:.0f}–{b - 1:.0f}" for a, b in zip(lev, lev[1:])), f"≥{lev[-1]:.0f}"]
        elif lev[0] == 0.5:
            p.names = {0: "None"}
        p.subtitle += formula
        return p

    if subject == "dry_spells":
        rains, order = RAINS[season]
        p.excluded = f"no {order} in these months, or below 75 mm"
        if variable == "zone":
            found = [int(z) for z in np.unique(v[np.isfinite(v)])]
            k = 1 + (season == "second")
            p.kind, p.colors = "categories", ZONES
            p.labels = [f"{z[0]}\n{typeset(rainy_season.months_name(z[k]))}" if i in found else None for i, z in enumerate(rainy_season.ZONES)]
            p.period, p.key = base, "Region and months"
            p.title, p.subtitle = f"Fixed months of the {order}", "Dry spells are counted in these months only"
            return p
        if variable == "longest_slope_per_decade":
            p.period = typeset(da.attrs["period"])
            p.title, p.key, p.up, p.down = f"Trend in the longest dry spell during {rains}", "Trend (days/decade)", "Longer", "Shorter"
            p.subtitle = f"{p.period} · Sen’s slope · Fixed regional seasons"
            p.significance, p.untested = "significant", "no trend value"
            return p
        change = variable.endswith("_change")
        name, key, ckey = SPELL[variable.removesuffix("_change")]
        a = typeset(da.attrs["period"]).split("_vs_")
        p.period = " minus ".join(a)
        long = variable.startswith("longest")
        if variable.startswith("seasons"):
            p.title = f"{'Change in the share' if change else 'Share'} of {name}"
            if season == "second":
                p.title = p.title.replace("rainy seasons", "second rainy seasons")
        else:
            p.title = (f"Change in the {name} during {rains}" if long else f"Change in {name} during {rains}") if change else f"{'Mean ' if long else 'Mean number of '}{name} during {rains}"
        p.key = ckey if change else key
        p.subtitle = f"{a[0]} mean minus {a[1]} mean · Fixed regional seasons" if change else f"{a[0]} · Daily rainfall < 1 mm · Fixed regional seasons"
        if change:
            p.up, p.down = ("Longer", "Shorter") if long else ("Higher", "Lower") if variable.startswith("seasons") else ("More", "Fewer")
        return p

    q, rain = QUANTITY[subject], subject == "rainfall"
    s = typeset(maps.SEASON.get(season, season))
    b = typeset(ds.attrs.get("baseline", base))
    p.period = typeset(da.attrs.get("period", b)).replace("_vs_", " minus ")
    state = maps.STATE.get(subject)
    unit = "mm" if rain else state[1] if state else "°C"
    per = ("/year" if season == "annual" else "/season") if rain else ""
    what = "Seasonal totals" if season != "annual" else "Annual totals"
    seen = p.period.split(" minus ")[0]
    if variable in ("mean", "mean_recent"):
        p.title, p.key = f"Mean {s} {q.removeprefix('mean ')}", f"{'Rainfall' if rain else 'Mean' if state else 'Temperature'} ({unit}{per})"
        p.subtitle = f"{seen} · {what if rain else DEFINITION[subject]}"
    elif variable == "std":
        p.title, p.key, p.subtitle = f"Year-to-year variation of {s} {q}", f"Standard deviation ({unit})", f"{seen} · Standard deviation of the yearly values"
    elif variable == "cv":
        p.title, p.key, p.subtitle = f"Year-to-year variability of {s} {q}", "Variation (% of mean)", f"{seen} · Coefficient of variation of the yearly totals"
    elif variable == "cv_change":
        p.title, p.key, p.subtitle = f"Change in the variability of {s} {q}", "Change (percentage points)", f"{p.period} · Coefficient of variation"
        p.up, p.down, p.significance = "More variable", "Less variable", "cv_change_significant"
    elif variable in ("change", "change_pct"):
        a = p.period.split(" minus ")
        p.title = f"{'Relative change' if variable == 'change_pct' else 'Change'} in {s} {q}"
        p.key = "Change (% of mean)" if variable == "change_pct" else f"Change ({unit}{per})"
        p.subtitle = f"{a[0]} mean minus {a[1]} mean" + (f" · As a share of the {a[1]} mean" if variable == "change_pct" else "")
        p.up, p.down = ("Wetter", "Drier") if rain else state[7:9] if state else ("Warmer", "Cooler")
    elif variable in ("slope_per_decade", "slope_pct_per_decade"):
        pct = variable == "slope_pct_per_decade"
        p.title = f"{'Relative trend' if pct else 'Trend'} in {s} {q}"
        p.key = "Trend (% of mean per decade)" if pct else f"Trend ({unit}/decade)"
        p.subtitle = f"{p.period} · Sen’s slope of " + (f"{'annual' if season == 'annual' else 'seasonal'} rainfall totals" + (f" · As a share of the {b} mean" if pct else "") if rain else f"the {'annual' if season == 'annual' else 'seasonal'} mean")
        p.up, p.down = ("Increasing", "Decreasing") if rain else ("Increasing", "Decreasing") if state else ("Warming", "Cooling")
        p.significance, p.untested = "significant", "mean <100 mm/year" + ("" if season == "annual" else " or <25 mm/season") if rain else "no trend value"
    else:
        raise ValueError(f"No publication wording for {variable!r}.")
    return p
