"""The two ways the optimizers are served: the Flask app (demo mode) and the Pyodide router used by docs/."""
import importlib
import json
import sys

from conftest import DATA, ROOT


def test_flask_app_demo_mode_routes(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    sys.modules.pop("app", None)
    app_module = importlib.import_module("app")
    client = app_module.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    assert "DEN" in client.get("/get_teams").get_json()
    assert client.get("/autocomplete?query=jokic").get_json() == ["Nikola Jokic"]
    assert client.get("/get_available_weeks").get_json()["weeks"][:2] == ["1", "2"]


def test_pyodide_router_returns_valid_json():
    sys.path.insert(0, str(ROOT / "demo" / "web"))
    router_module = importlib.import_module("router")
    router = router_module.Router(str(DATA))
    raw = router.handle("POST", "/compute_result", json.dumps({"option": "best_team", "salary_cap": 100}))
    payload = json.loads(raw)                      # must be strict JSON (no NaN) for JSON.parse in the browser
    assert payload["status"] == 200 and payload["data"]["best_team"]
    assert json.loads(router.handle("GET", "/autocomplete?query=jokic", ""))["data"] == ["Nikola Jokic"]
