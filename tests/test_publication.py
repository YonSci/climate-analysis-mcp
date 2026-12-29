"""The publication style: classes, colours, wording, thinning of dots. Small data only."""
import sys
from pathlib import Path
import numpy as np, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import mapstyle as st, maps, publication as pub


def test_page_adds_up_and_the_frame_is_not_stretched():
    assert st.HEADER[3] + st.MAP[3] + st.STRIP[3] + st.FOOTER[3] + 2 * st.MARGIN == st.PAGE[1]
    assert st.MAP[2] + 4 + st.KEY[2] == st.PAGE[0] - 2 * st.MARGIN and 5 * st.VIEW[0] + 4 * st.VIEW[1] == st.STRIP[2]
    x0, x1, y0, y1 = st.FRAME; assert (x1 - x0) / (y1 - y0) == pytest.approx(st.MAP[2] / st.MAP[3], rel=1e-5)


def test_colours_are_distinct_ordered_and_opposite():
    assert st.shades(st.DRYNESS, 12)[0] == "#fff4cf" and st.shades(st.RAIN, 12)[-1] == "#103556"
    for a, n in ((st.WETTER, 11), (st.DRIER, 9)):
        c = st.diverging(a, n); assert len(set(c)) == n and c[n // 2] == "#f0efea"
    assert st.diverging(st.WETTER, 11)[0] == st.diverging(st.DRIER, 9)[-1] == "#85470f"              # drier side brown on both
    assert st.diverging(st.WETTER, 11)[-1] == st.diverging(st.DRIER, 9)[0] == "#005c53"


def test_every_ramp_of_the_standard_maps_has_a_publication_palette():
    ramps = [v[3] for v in maps.INDEX.values()] + [v[1] for v in maps.DROUGHT.values()] + [maps.WET, maps.DRIER, maps.HOT, maps.BLUE, maps.ORANGE]
    assert all(any(old == r for old, _ in st.PALETTE) for r in ramps) and set(st.INDEX) | set(st.SPI) == set(maps.INDEX) and set(st.DROUGHT) == set(maps.DROUGHT)


def test_wording():
    assert st.typeset("Mean 1981-2010") == "Mean 1981–2010" and st.typeset("October-December") == "October–December" and st.typeset("Nov-Mar") == "Nov–Mar" and st.typeset("reaches -1") == "reaches −1"
    assert st.number(-10, True) == "−10" and st.number(3000) == "3,000" and st.number(5, True) == "+5" and st.number(0.5) == "0.5"


def test_no_block_with_a_significant_cell_loses_its_dot():
    s = np.random.default_rng(0).random((40, 60)) < 0.03; s[5, 5] = True; d = pub.thin(s, 4)
    block = lambda m: {(i // 4, j // 4) for i, j in np.argwhere(m)}
    assert not (d & ~s).any() and block(d) == block(s) and d.sum() == len(block(s))


def test_only_the_whole_continent(tmp_path, monkeypatch):
    f = tmp_path / "ken" / "x.nc"; f.parent.mkdir(); xr.Dataset({"mean": ("a", [1.0])}).to_netcdf(f); monkeypatch.setattr(maps, "OUTPUTS", tmp_path)
    with pytest.raises(ValueError, match="whole continent"):
        maps.make_map(str(f), "mean", style="publication")
    with pytest.raises(ValueError, match="style must be"):
        maps.make_map(str(f), "mean", style="fancy")


def test_text_that_does_not_fit_is_an_error_not_a_smaller_text():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update(st.register_fonts()); pg = pub.Page(plt.figure(figsize=(7, 8)))
    with pytest.raises(ValueError, match="does not fit"):
        pg.text(0, 0, "A very long title " * 8, 14, room=168)
