"""Heat stress of farm animals: the formula against a published table, the limits against the registry, and days, runs and excess against known answers."""
import numpy as np, pandas as pd, pytest, xarray as xr
from climate import indices, livestock, methods, registry

# temperature-humidity index at 90 degF and a relative humidity of 20, 25 ... 95 %: South Dakota State University Extension, "Heat Stress in Small Ruminants"
PUBLISHED = [76, 77, 78, 79, 79, 80, 81, 82, 83, 84, 85, 86, 86, 87, 88, 89]


def test_formula_matches_a_published_table():
    mine = livestock.thi((90 - 32) / 1.8, np.arange(20, 96, 5)); assert np.abs(mine - PUBLISHED).max() < 1.0
    nrc = lambda t, rh: (1.8 * t + 32) - (.55 - .0055 * rh) * (1.8 * t - 26.8)               # the form of NRC 1971, which the source calls equivalent
    for t in (15, 25, 30, 40): assert abs(livestock.thi(t, 50) - nrc(t, 50)) < .6


def test_every_index_uses_a_limit_of_the_table_and_names_its_animals():
    days = {k: i for k, i in registry.from_registry().items() if i.category == "livestock_heat" and i.parameters["how"] == "count"}; assert len(days) == 8
    for k, i in days.items():
        limit = i.parameters["threshold"]; assert k == livestock.index_of(limit) and str(limit) in i.name
        level = next(q for q in livestock.LEVELS if f" {q} heat stress" in i.name); animals = livestock.species_of(limit, level); assert animals, k
        for a in animals: assert a.split()[-1].lower() in i.name.lower(), (k, a)
    assert all(a < b < c for a, b, c in livestock.LIMITS.values())
    high = {livestock.index_of(q[1]) for q in livestock.LIMITS.values()}; assert high <= set(days)                 # the level "high" exists for every species
    assert not any("heat index" in i.definition.lower() or "wet-bulb" in i.definition.lower() for i in days.values())


def series(tmax, tmin, vp, years=(1981, 2012)):
    t = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31"); one = lambda x: xr.DataArray(np.broadcast_to(np.asarray(x, "float32"), (len(t), 1, 1)).copy() if np.ndim(x) == 0 else np.asarray(x, "float32")[:, None, None], dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.125], "longitude": [30.125]})
    return t, xr.Dataset({"tasmax": one(tmax), "tasmin": one(tmin), "vp": one(vp)})


def test_days_runs_and_excess():
    t = pd.date_range("1981-01-01", "2012-12-31"); hot = np.zeros(len(t), bool); at = lambda a, b: (t >= a) & (t <= b)
    hot |= at("1990-03-01", "1990-03-10") | at("1990-06-01", "1990-06-04") | at("1995-12-20", "1996-01-15")
    _, d = series(np.where(hot, 36., 20.), np.where(hot, 26., 10.), np.where(hot, 30., 8.))
    x = indices.compute_annual_indices(d, ["THIx", "THI79", "THI79L", "THI79I", "THI89"]); get = lambda k, y: float(x[k].sel(time=str(y)).squeeze())
    tm = 31.; rh = 100 * 30 / (6.108 * np.exp(17.27 * tm / (tm + 237.3))); want = .8 * tm + rh / 100 * (tm - 14.3) + 46.4; assert 79 < want < 89
    assert get("THI79", 1990) == 14 and get("THI79L", 1990) == 10 and get("THIx", 1990) == pytest.approx(want, abs=.01) and get("THI79I", 1990) == pytest.approx(want - 79, abs=.01)
    assert get("THI79", 1995) == 12 and get("THI79", 1996) == 15 and get("THI79L", 1995) == 12 and get("THI79L", 1996) == 27                 # a run over the year end counts with the length it has reached
    assert get("THI79", 2000) == 0 and get("THI79L", 2000) == 0 and np.isnan(get("THI79I", 2000)) and float(x["THI89"].max()) == 0


def test_humidity_above_saturation_counts_as_saturated_and_a_gap_gives_no_value():
    t, d = series(22., 18., 60.); assert float(indices.compute_annual_indices(d, ["THIx"])["THIx"][0].squeeze()) == pytest.approx(livestock.thi(20, 100), abs=.01)
    d["vp"][500] = np.nan; assert np.isnan(indices.compute_annual_indices(d, ["THI72"])["THI72"].values).all()
