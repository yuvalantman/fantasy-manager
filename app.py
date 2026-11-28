"""Flask front end of Fantasy Manager. All logic lives in services.py (shared with the browser demo).

Run normally:   python app.py          (scrapes fresh data with Selenium when the 6h cache is stale)
Run the demo:   python demo/run_demo.py (frozen data in demo/data, no scraping, nothing written to disk)
"""
import os

import pandas as pd
from flask import Flask, render_template, request, jsonify, session
from flask_session import Session

from services import FantasyService, ADDED_COLUMNS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_MODE = os.environ.get("DEMO_MODE") == "1"
DATA_DIR = os.path.join(BASE_DIR, "demo", "data") if DEMO_MODE else os.path.join(BASE_DIR, "data")

app = Flask(__name__, template_folder="templates", static_folder="templates/static")
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
app.config["SESSION_FILE_DIR"] = os.path.join(BASE_DIR, ".flask_session_demo" if DEMO_MODE else ".flask_session")
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-secret-key")
Session(app)

PLAYERS_CSV = os.path.join(DATA_DIR, "players.csv" if DEMO_MODE else "top_update_players_2027.csv")
ADDED_PLAYERS_CSV = os.path.join(DATA_DIR, "added_players.csv")
LAST_SEASON_CSV = os.path.join(DATA_DIR, "last_season_players.csv")

if DEMO_MODE:
    import json
    with open(os.path.join(DATA_DIR, "schedule_cache.json"), encoding="utf-8") as fh:
        schedule_weeks = json.load(fh)["weeks"]
else:
    from data_loader import data_loader  # imports selenium; not needed (or installed) for the demo
    data_load = data_loader()
    data_load.load_teams()
    schedule_weeks = data_load.get_or_update_schedule(num_weeks=4)["weeks"]

added_df = pd.read_csv(ADDED_PLAYERS_CSV) if os.path.exists(ADDED_PLAYERS_CSV) else pd.DataFrame(columns=ADDED_COLUMNS)
last_season_df = pd.read_csv(LAST_SEASON_CSV) if os.path.exists(LAST_SEASON_CSV) else None
if last_season_df is None:
    print(f"⚠️ {LAST_SEASON_CSV} not found - scores will use this season's Form only")

service = FantasyService(
    base_players_df=pd.read_csv(PLAYERS_CSV),
    added_players_df=added_df,
    last_season_df=last_season_df,
    schedule_weeks=schedule_weeks,
    # In demo mode hand-added players only live in memory, so the repo's data is never modified
    reduced_search=DEMO_MODE,   # demo: narrower search for the two slowest optimizers (see README)
    persist_added=None if DEMO_MODE else (lambda df: df.to_csv(ADDED_PLAYERS_CSV, index=False)),
)


def reply(result):
    body, status = result
    return jsonify(body), status


@app.route("/")
def home():
    return render_template("index.html", demo_mode=DEMO_MODE)


@app.route("/autocomplete")
def autocomplete():
    return jsonify(service.autocomplete(request.args.get("query", "")))


@app.before_request
def reset_session_if_needed():
    if "user_team" not in session:
        session.pop("updated_players_df", None)


@app.route("/set_user_team", methods=["POST"])
def set_user_team():
    result = service.set_user_team(session, request.get_json())
    session.modified = True
    return reply(result)


@app.route("/score_weights")
def read_score_weights():
    return jsonify(service.get_score_weights_payload(session))


@app.route("/set_score_weights", methods=["POST"])
def set_score_weights():
    result = service.set_score_weights(session, request.get_json())
    session.modified = True
    return reply(result)


@app.route("/get_teams")
def get_teams():
    return jsonify(service.teams())


@app.route("/players")
def players():
    return jsonify(service.players_table(session))


@app.route("/team_matrix")
def team_matrix():
    return reply(service.team_matrix(session))


@app.route("/add_player", methods=["POST"])
def add_player():
    return reply(service.add_player(request.get_json()))


@app.route("/added_players")
def list_added_players():
    return jsonify(service.list_added_players())


@app.route("/remove_added_player", methods=["POST"])
def remove_added_player():
    return reply(service.remove_added_player(request.get_json()))


@app.route("/set_week", methods=["POST"])
def set_week():
    result = service.set_week(session, request.get_json())
    session.modified = True
    return reply(result)


@app.route("/get_available_weeks")
def get_available_weeks():
    return jsonify(service.available_weeks())


@app.route("/compute_result", methods=["POST"])
def compute_result():
    return reply(service.compute_result(session, request.get_json()))


@app.route("/compute_wildcard", methods=["POST"])
def compute_wildcard():
    return reply(service.compute_wildcard(session, request.get_json()))


@app.route("/print_weekly_schedule", methods=["POST"])
def print_weekly_schedule():
    return reply(service.print_weekly_schedule(session))


if __name__ == "__main__":
    from waitress import serve
    port = int(os.environ.get("PORT", 5000))
    print(f"Fantasy Manager running on http://localhost:{port}" + ("  (DEMO MODE)" if DEMO_MODE else ""))
    serve(app, host="127.0.0.1" if DEMO_MODE else "0.0.0.0", port=port, threads=4)
