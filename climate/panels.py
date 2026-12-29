"""Several maps on one sheet with one colour key: the same quantity in up to six periods, or in different result files of one region."""
from __future__ import annotations

import json

from . import captions, maps, names as naming, regions
from .config import DISCLAIMER, NOT_MAPPED, OUTPUTS

MOST = 6



def make_panels(path: str | None = None, variable: str | None = None, periods: list | None = None, panels: list[dict] | None = None, title: str | None = None,
                work: str | None = None, scale: str = "auto", pdf: bool = False) -> dict:
    """`path` with `periods` (one yearly file, one map for each period), or `panels`: a list of {path, variable, start_year, end_year, label}.

    All maps have the same region, frame and unit, and one set of classes made from all of them, so equal colours mean equal values."""
    from .report import figures
    if bool(path and periods) == bool(panels):
        raise ValueError("Give either path and periods, or panels.")
    if path:
        panels = [{"path": path, "variable": variable, "start_year": a, "end_year": b} for a, b in (tuple(q) if len(q) == 2 else (q[0], q[0]) for q in periods)]
    if not 2 <= len(panels) <= MOST:
        raise ValueError(f"A sheet holds 2 to {MOST} maps.")
    known, ps, files = {"path", "variable", "start_year", "end_year", "label"}, [], []
    region = None
    for k, q in enumerate(panels):
        if set(q) - known or not q.get("path"):
            raise ValueError(f"A panel needs a path and may have {', '.join(sorted(known - {'path'}))}.")
        p, ds = maps.open_result(q["path"])
        here = p.parent.name
        if region not in (None, here):
            raise ValueError(f"All maps must show the same region; there are {region} and {here}.")
        region = here
        v = q.get("variable") or next(x for x in ds.data_vars if x not in NOT_MAPPED)
        if v not in ds.data_vars or v in NOT_MAPPED:
            raise ValueError(f"{v!r} can not be mapped. Use one of {[x for x in ds.data_vars if x not in NOT_MAPPED]}.")
        years = None
        if "time" in ds[v].dims:
            t = ds[v].time.dt.year.values
            years = q.get("start_year") or int(t[0]), q.get("end_year") or int(t[-1])
            if not t[0] <= years[0] <= years[1] <= t[-1]:
                raise ValueError(f"The years {years[0]}-{years[1]} are not all in {p.name}, which holds {t[0]}-{t[-1]}.")
        elif q.get("start_year") or q.get("end_year"):
            raise ValueError(f"{p.name} holds results for fixed periods, so years can not be chosen.")
        iso = regions.resolve(here)[2]
        L = figures.panel(p, v, years, iso)
        if not L.shown.any():
            raise ValueError(f"Map {k + 1} would be empty: no valid cells.")
        L.letter, L.label = "ABCDEF"[k], q.get("label") or L.product.period
        ps.append(L)
        files.append({"file": str(p), "variable": v, "years": years, "label": L.label, "signature": ds.attrs.get("signature")})
    first = ps[0].product
    if len({(L.product.key, L.product.kind) for L in ps}) > 1:
        raise ValueError("Maps with one colour key must show the same quantity in the same unit; there are: " + ", ".join(dict.fromkeys(L.product.key for L in ps)) + ".")
    if len({L.label for L in ps}) < len(ps):            # the same period: then the quantity or season tells the maps apart
        for L in ps:
            L.label = L.product.title
        if len({L.label for L in ps}) < len(ps):
            raise ValueError("Give every map its own label.")
    label = "Africa" if region == "africa" else regions.resolve(region)[1]
    head = title or (f"{label}: {first.title}" if len({L.product.title for L in ps}) == 1 else label)
    fig = figures.map_figure(ps, iso, True, scale)
    source = list(dict.fromkeys(captions.source_line(L.ds) for L in ps))
    used = maps.scale_used(maps._style(ps[0].ds, ps[0].da, ps[0].variable, ps[0].years)[2], first.breaks)
    foot = ["Source: " + "; ".join(source) + "."] + ["The classes were chosen for this sheet; do not compare its colours with other maps."] * (used == "adaptive") + [f"Boundaries: UN Geospatial. {DISCLAIMER}"]
    figures.frame(fig, head, foot)
    folder = OUTPUTS / "maps" / naming.work_folder(work, label)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{naming.today()}_{naming.slug(label, 40)}_{naming.slug(ps[0].variable, 40)}_{len(ps)}-panels_" + "_".join(dict.fromkeys(naming.slug(L.label, 24) for L in ps))[:110].rstrip("_-")
    if pdf:
        fig.savefig(folder / f"{name}.pdf")
    out = figures.save(fig, folder, name, False)
    meta = {"title": head, "region": label, "key": first.key, "scale": used, "class_limits": first.breaks, "colors": first.colors, "panels": files, "sources": source}
    (folder / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"map": str(folder / out["png"]), "folder": str(folder), "title": head, "panels": [L.label for L in ps], "scale": used, "class_limits": first.breaks, "metadata": str(folder / f"{name}.json"),
            **({"pdf": str(folder / f"{name}.pdf")} if pdf else {})}
