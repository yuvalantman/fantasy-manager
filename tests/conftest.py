"""Shared fixtures. The tests run on the frozen demo data (demo/data), so they need no network, Chrome or scraping."""
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "demo" / "data"
sys.path.insert(0, str(ROOT))
logging.disable(logging.CRITICAL)          # the optimizers are chatty

from services import FantasyService  # noqa: E402


@pytest.fixture(scope="session")
def sample_team():
    return json.loads((DATA / "sample_team.json").read_text(encoding="utf-8"))


@pytest.fixture()
def svc():
    return FantasyService(
        base_players_df=pd.read_csv(DATA / "players.csv"),
        added_players_df=pd.read_csv(DATA / "added_players.csv"),
        last_season_df=pd.read_csv(DATA / "last_season_players.csv"),
        schedule_weeks=json.loads((DATA / "schedule_cache.json").read_text(encoding="utf-8"))["weeks"],
        log=lambda *a, **k: None,
        reduced_search=True,
    )


@pytest.fixture()
def session(svc, sample_team):
    """A session with the sample team saved and gameweeks 1 and 2 selected."""
    s = {}
    svc.set_user_team(s, {"user_team": [dict(p) for p in sample_team], "extra_salary": 2})
    svc.set_week(s, {"current_week": 1, "next_week": 2})
    return s
