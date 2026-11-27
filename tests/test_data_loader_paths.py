"""data_loader must read/write inside the repo's data/ folder regardless of the working directory.

The scraper itself is stubbed (no browser, no network); these tests cover the path handling only.
"""
import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("selenium")
import data_loader as dl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _fake_table(pos):
    names = [f"{pos} Player {i} ATL" for i in range(3)]
    return pd.DataFrame({"Player": names, "$": [5.0, 6.0, 7.0], "Form": ["30", "20", "10"],
                         "TP.": ["1,000", "900", "800"], "Pos": pos})


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point the module at a temp data dir and run from an unrelated cwd."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(dl, "DATA_DIR", str(data))
    monkeypatch.setattr(dl, "PLAYERS_CSV", str(data / "top_update_players_2027.csv"))
    monkeypatch.setattr(dl, "SCHEDULE_CACHE", str(data / "schedule_cache.json"))
    monkeypatch.setattr(dl, "LAST_SEASON_CSV", str(data / "last_season_players.csv"))
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    return data


def test_module_paths_are_anchored_to_the_repo():
    assert Path(dl.DATA_DIR) == ROOT / "data"
    assert Path(dl.PLAYERS_CSV).parent == ROOT / "data"


def test_no_hard_coded_user_paths_in_source():
    src = (ROOT / "data_loader.py").read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:\\\\?Users", src)


def test_load_teams_writes_into_data_dir_from_any_cwd(sandbox, monkeypatch):
    loader = dl.data_loader()
    monkeypatch.setattr(loader, "get_table_for_view", lambda view: _fake_table(view.split()[0]))
    loader.load_teams()
    out = sandbox / "top_update_players_2027.csv"
    assert out.exists()
    df = pd.read_csv(out)
    assert {"Player", "$", "Form", "TP.", "Pos", "team"} <= set(df.columns)
    assert len(df) == 4 and (df["team"] == "ATL").all()   # Form >= 15 keeps 2 per court
    stamp = json.loads((sandbox / "teams_scrape_timestamp.json").read_text())
    assert stamp["sort"] == dl.SORT_OPTION
    assert not (Path.cwd() / "data").exists()               # nothing leaked into the cwd


def test_load_teams_skips_when_cache_is_fresh(sandbox, monkeypatch):
    loader = dl.data_loader()
    monkeypatch.setattr(loader, "get_table_for_view", lambda view: _fake_table(view.split()[0]))
    loader.load_teams()
    monkeypatch.setattr(loader, "get_table_for_view", lambda view: pytest.fail("should not scrape"))
    loader.load_teams()


def test_schedule_cache_is_found_from_any_cwd(sandbox):
    payload = {"last_updated": pd.Timestamp.now().isoformat(), "weeks": {"1": {"Mon": ["ATL"]}}}
    (sandbox / "schedule_cache.json").write_text(json.dumps(payload))
    got = dl.data_loader().get_or_update_schedule()
    assert got["weeks"] == payload["weeks"]
