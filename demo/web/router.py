"""Maps the UI's HTTP-style calls onto services.FantasyService, inside Pyodide (no Flask, no server)."""
import json
import multiprocessing
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

import concurrent.futures as _cf

# Pyodide has no process pool (no _multiprocessing); the optimizers only import it, so alias it.
_cf.ProcessPoolExecutor = _cf.ThreadPoolExecutor

try:                                    # Pyodide is single threaded and may not report a CPU count
    multiprocessing.cpu_count()
except Exception:
    multiprocessing.cpu_count = lambda: 2

from services import FantasyService, replace_nan_with_none  # noqa: E402


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Router:
    def __init__(self, data_dir="data"):
        with open(f"{data_dir}/schedule_cache.json", encoding="utf-8") as fh:
            schedule = json.load(fh)["weeks"]
        self.svc = FantasyService(
            base_players_df=pd.read_csv(f"{data_dir}/players.csv"),
            added_players_df=pd.read_csv(f"{data_dir}/added_players.csv"),
            last_season_df=pd.read_csv(f"{data_dir}/last_season_players.csv"),
            schedule_weeks=schedule,
            persist_added=None,          # hand-added players live in memory only
            log=lambda *a, **k: None,
            reduced_search=True,         # narrower search for the two slowest optimizers
        )
        self.session = {}

    def handle(self, method, path, body_json):
        u = urlparse(path)
        body = json.loads(body_json) if body_json else {}
        s, svc, route = self.session, self.svc, u.path
        status = 200
        if route == "/autocomplete":
            out = svc.autocomplete(parse_qs(u.query).get("query", [""])[0])
        elif route == "/get_teams":
            out = svc.teams()
        elif route == "/players":
            out = svc.players_table(s)
        elif route == "/team_matrix":
            out, status = svc.team_matrix(s)
        elif route == "/get_available_weeks":
            out = svc.available_weeks()
        elif route == "/score_weights":
            out = svc.get_score_weights_payload(s)
        elif route == "/added_players":
            out = svc.list_added_players()
        elif route == "/set_user_team":
            out, status = svc.set_user_team(s, body)
        elif route == "/set_score_weights":
            out, status = svc.set_score_weights(s, body)
        elif route == "/set_week":
            out, status = svc.set_week(s, body)
        elif route == "/add_player":
            out, status = svc.add_player(body)
        elif route == "/remove_added_player":
            out, status = svc.remove_added_player(body)
        elif route == "/compute_result":
            out, status = svc.compute_result(s, body)
        elif route == "/compute_wildcard":
            out, status = svc.compute_wildcard(s, body)
        elif route == "/print_weekly_schedule":
            out, status = svc.print_weekly_schedule(s)
        else:
            out, status = {"error": f"Unknown route {route}"}, 404
        return json.dumps({"status": status, "data": replace_nan_with_none(out)}, default=_default)
