from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_sources", ROOT / "scripts" / "fetch_sources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def test_api_get_retries_busy_search_errors(monkeypatch):
    module = _load_script()
    calls = []
    responses = [
        {"error": {"code": "cirrussearch-too-busy-error", "info": "Search is currently too busy."}},
        {"error": {"code": "cirrussearch-too-busy-error", "info": "Search is currently too busy."}},
        {"query": {"pages": {"1": {"title": "File:X.jpg"}}}},
    ]

    def fake_urlopen(request, timeout=45):
        calls.append(request.full_url)
        return _FakeResponse(responses.pop(0))

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    data = module.api_get({"action": "query", "gsrsearch": "coffee"})
    assert len(calls) == 3
    assert data["query"]["pages"]["1"]["title"] == "File:X.jpg"


def test_api_get_raises_on_permanent_error(monkeypatch):
    module = _load_script()

    def fake_urlopen(request, timeout=45):
        return _FakeResponse({"error": {"code": "badvalue", "info": "nope"}})

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="badvalue"):
        module.api_get({"action": "query", "titles": "File:Missing.jpg"})
