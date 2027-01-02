"""The registry of indicators in indicators.yaml: read once, checked, and used by the calculations, maps, captions, reports and server."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import BASELINE

BASE = f"{BASELINE[0][:4]}-{BASELINE[1][:4]}"


class MapText(BaseModel):
    """Wording and classes of a map: title (standard map), mean and one (publication map of several years, of one year)."""
    model_config = ConfigDict(extra="forbid")
    title: str
    mean: str
    one: str
    what: str
    key: str
    breaks: list[float]
    ramp: Literal["BLUE", "DRY", "ORANGE", "WET", "WETNESS"]
    up: str = ""
    down: str = ""


class Indicator(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    name: str
    category: str
    units: str
    frequency: str
    required_variables: list[str]
    method: str
    parameters: dict[str, Any]
    missing_data_policy: Literal["strict"]
    reference: str
    method_version: int = Field(ge=1)
    engine: Literal["registry", "code", "none"]
    tool: str | None
    year: Literal["calendar", "rainfall"]           # rainfall: rainfall_year_start applies
    calibrated: bool = False
    carries_over: bool = False
    gaps: bool = False                              # a year can have no value although the data are complete
    definition: str = ""
    excluded: str | None = None
    map: MapText | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _complete(self):
        if self.engine == "registry" and not (self.definition and self.map):
            raise ValueError(f"{self.id}: an indicator calculated from the registry needs a definition and a map.")
        if self.map and sorted(self.map.breaks) != self.map.breaks:
            raise ValueError(f"{self.id}: the class limits must rise.")
        return self


def load(path: Path) -> dict[str, Indicator]:
    x = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = {}
    for e in x["indicators"]:
        i = Indicator(**{**x["defaults"], **e})
        if i.id in out:
            raise ValueError(f"The indicator {i.id} is in the registry twice.")
        out[i.id] = i
    return out


@lru_cache(1)
def all_indicators() -> dict[str, Indicator]:
    return load(Path(__file__).with_name("indicators.yaml"))


def get(k: str) -> Indicator:
    return all_indicators()[k]


def annual() -> dict[str, Indicator]:
    """The annual indices of compute_index."""
    return {k: i for k, i in all_indicators().items() if i.tool == "compute_index"}


def from_registry() -> dict[str, Indicator]:
    return {k: i for k, i in annual().items() if i.engine == "registry"}


def dataset_of(variable: str) -> str:
    """The data set (download_data) that holds a variable."""
    from . import analysis
    return "ndvi" if variable == "ndvi" else next(d for d, v in analysis.DATASETS.items() if variable in v)


def catalogue(category: str | None = None, details: bool = False) -> dict:
    """What can be calculated, what is missing for the rest."""
    from . import analysis, vegetation
    every = all_indicators()
    names = sorted({i.category for i in every.values()})
    if category and category not in names:
        raise ValueError(f"Unknown category {category!r}. Use one of {', '.join(names)}.")
    have = {v for v in ("pr", "tasmax", "tasmin", "tas", "tdew", "swvl", "vp") if analysis.years_on_disk(v)} | {"index"} | ({"ndvi"} if vegetation.file().exists() else set())
    out, waiting = {}, {}
    for k, i in every.items():
        if category and i.category != category:
            continue
        lack = [v for v in i.required_variables if v not in have]
        state = "not built" if i.engine == "none" else "ready" if not lack else "needs data: download_data with dataset " + ", ".join(sorted({dataset_of(n) for n in lack}))
        if details or category:
            row = {**i.model_dump(exclude={"map", "engine"}, exclude_none=True, exclude_defaults=False), "status": state}
            out.setdefault(i.category, []).append({a: b for a, b in row.items() if b not in (None, "")})
            continue
        out.setdefault(i.category, {})[k] = f"{i.name} [{i.units}]" + ("" if i.tool in (None, "compute_index") else f"; {i.tool}")
        if state != "ready":
            waiting.setdefault(state, []).append(k)
    return out if details or category else {"categories": out, "not_ready": waiting}
