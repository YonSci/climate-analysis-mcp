"""Kinds of tests, so that each can be run alone: python -m pytest -m scientific. See docs/testing.md."""
import pytest

KIND = {"test_climate": "scientific", "test_indicators": "scientific", "test_quality": "integration", "test_areas": "integration", "test_periods": "integration", "test_risk": "unit", "test_tools": "integration",
        "test_interpretation": "integration", "test_report": "integration", "test_server": "integration", "test_products": "publication", "test_publication": "publication", "test_required": "scientific", "test_cmip6": "integration", "test_projections": "scientific", "test_phase2": "scientific", "test_modules": "unit", "test_review": "integration", "test_livestock": "scientific", "test_described": "integration", "test_catalogue": "integration", "test_vegetation": "scientific", "test_package": "unit", "test_review3": "integration", "test_stations": "scientific"}
KINDS = {"unit": "single rules and functions", "integration": "files, jobs, reports and the server together", "scientific": "results against known answers or an independent calculation", "publication": "maps, sheets and layouts"}


def pytest_configure(config):
    for k, text in KINDS.items():
        config.addinivalue_line("markers", f"{k}: {text}")


def pytest_collection_modifyitems(items):
    for i in items:
        if not any(i.get_closest_marker(k) for k in KINDS):
            i.add_marker(KIND[i.path.stem])
