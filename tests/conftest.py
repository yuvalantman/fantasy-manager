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
    """The UI's sample team (names only) priced from the dataset, like the dashboard's Sample button does."""
    names = [p["Player"] for p in json.loads((ROOT / "templates" / "static" / "sample_team.json").read_text(encoding="utf-8"))]
    prices = pd.read_csv(DATA / "players.csv").set_index("Player")["$"]
    return [{"Player": n, "$": float(prices[n])} for n in names]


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
    """A session with the sample team saved and the first two gameweeks selected."""
    s = {}
    svc.set_user_team(s, {"user_team": [dict(p) for p in sample_team], "extra_salary": 2})
    first, second = svc.available_weeks()["weeks"][:2]
    svc.set_week(s, {"current_week": first, "next_week": second})
    return s
