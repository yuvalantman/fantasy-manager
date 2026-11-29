"""Framework-free application logic of Fantasy Manager.

Used by BOTH the Flask app (app.py) and the in-browser demo (docs/, run with Pyodide), so the two
can never drift apart. Every public method takes the per-user ``session`` (any dict-like object)
and the request ``payload`` and returns ``(json_serialisable, http_status)``.
"""
import gc
import json
import threading
import time

import numpy as np
import pandas as pd

from best_team_finder import BestTeamFinder
from optimizer import FantasyOptimizer
from optimizer_prefix_suffix import FantasyOptimizerPrefixSuffix
from wildcard import WildcardOptimizer

NBA_TEAMS = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW", "HOU", "IND", "LAC", "LAL", "MEM",
    "MIA", "MIL", "MIN", "NOP", "NYK", "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
}
ADDED_COLUMNS = ["Player", "$", "Form", "TP.", "MP", "Pos", "team"]
MP_REF_MINUTES = 32      # TP/MP is points per minute; x32 turns it into a per-game-scale number like Form
DEFAULT_W_FORM = 1.0     # weight of this season's Form (default: this season only)
DEFAULT_W_LAST = 0.0     # weight of last season's TP/MP x 32


# ----------------------------------------------------------------------------- helpers
def replace_nan_with_none(obj):
    if isinstance(obj, dict):
        return {k: replace_nan_with_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_nan_with_none(i) for i in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def clean_dict_keys(data):
    """Remove tuple keys from a dictionary."""
    if isinstance(data, list):
        return [clean_dict_keys(item) for item in data]
    if isinstance(data, dict):
        return {str(key) if isinstance(key, tuple) else key: clean_dict_keys(value) for key, value in data.items()}
    return data


def convert_floats(obj):
    """Recursively convert numpy numbers to plain python numbers."""
    if isinstance(obj, dict):
        return {key: convert_floats(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [convert_floats(value) for value in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def to_records(df):
    """DataFrame -> list of dicts with NaN turned into None (valid JSON)."""
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


def apply_exclusions(players_df, excluded_players, excluded_teams):
    if excluded_players:
        players_df = players_df[~players_df["Player"].isin(excluded_players)]
    if excluded_teams:
        players_df = players_df[~players_df["team"].isin(excluded_teams)]
    return players_df.reset_index(drop=True)


def _rate(tp, mp):
    """Fantasy points per minute x 32, or NaN when minutes are missing / too few to trust."""
    tp = pd.to_numeric(tp, errors="coerce")
    mp = pd.to_numeric(mp, errors="coerce")
    return (tp / mp.where(mp >= 100)) * MP_REF_MINUTES


def _clean_number(value, name, minimum=0.0, required=True):
    if value is None or str(value).strip() == "":
        if required:
            raise ValueError(f"{name} is required.")
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a number.")
    if number < minimum:
        raise ValueError(f"{name} can't be below {minimum:g}.")
    return number


def _int_keys(schedule):
    """JSON gives string day keys; the optimizers want ints."""
    if schedule and isinstance(next(iter(schedule.keys())), str):
        return {int(k): v for k, v in schedule.items()}
    return schedule


def _err(message, status=200):
    return {"error": message}, status


# ----------------------------------------------------------------------------- service
class FantasyService:
    """Holds the (shared) player pool + schedule and implements every endpoint."""

    def __init__(self, base_players_df, added_players_df=None, last_season_df=None, schedule_weeks=None,
                 persist_added=None, log=print, reduced_search=False):
        self.base_players_df = base_players_df
        self.added_players_df = (added_players_df if added_players_df is not None
                                 else pd.DataFrame(columns=ADDED_COLUMNS))
        self.schedule = schedule_weeks or {}
        self.persist_added = persist_added      # callable(df) or None (demo: nothing is written to disk)
        self.log = log
        # Browser/offline demo: narrower (faster) search for the two slowest optimizers
        self.reduced_search = reduced_search
        self.lock = threading.Lock()
        self.last_season_rates = {}
        if last_season_df is not None and "MP" in last_season_df.columns:
            self.last_season_rates = dict(zip(last_season_df["Player"].str.lower(),
                                              _rate(last_season_df["TP."], last_season_df["MP"])))
        self.full_players_df = self.merge_added_players(self.base_players_df)

    # ---- player pool -------------------------------------------------------------------------
    def merge_added_players(self, base_df):
        """Players of base_df + hand-added players (a scraped version of a player always wins)."""
        scraped_names = set(self.base_players_df["Player"].str.lower())
        added = self.added_players_df[~self.added_players_df["Player"].str.lower().isin(scraped_names)]
        if added.empty:
            return base_df.copy()
        base = base_df[~base_df["Player"].str.lower().isin(added["Player"].str.lower())]
        added = added.reindex(columns=base_df.columns)
        if "**" in added.columns:
            added["**"] = added["Form"]
        id_col = base_df.columns[0]
        if id_col not in ("Player", "$", "Form", "TP.", "MP", "Pos", "team", "**"):
            first_id = int(pd.to_numeric(base_df[id_col], errors="coerce").max() or 0) + 1000
            added[id_col] = range(first_id, first_id + len(added))
        return pd.concat([base, added], ignore_index=True)

    def get_score_weights(self, session):
        w_form = float(session.get("score_w_form", DEFAULT_W_FORM))
        w_last = float(session.get("score_w_last", DEFAULT_W_LAST))
        total = w_form + w_last
        if total <= 0:
            return 1.0, 0.0
        return w_form / total, w_last / total

    def apply_score_blend(self, session, players_df, extras=False):
        """Replace Form by score = w_form * Form + w_last * (last season TP/MP x 32)."""
        w_form, w_last = self.get_score_weights(session)
        df = players_df.copy()
        form = pd.to_numeric(df["Form"], errors="coerce").fillna(0).astype(float)
        rates = dict(self.last_season_rates)
        if not self.added_players_df.empty and "MP" in self.added_players_df.columns:
            own = self.added_players_df[~self.added_players_df["Player"].str.lower()
                                        .isin(set(self.base_players_df["Player"].str.lower()))]
            rates.update(zip(own["Player"].str.lower(), _rate(own["TP."], own["MP"])))
        rate = df["Player"].str.lower().map(rates).astype(float)
        score = (w_form * form + w_last * rate).where(rate.notna(), form)
        if extras:
            df["FormOrig"] = form
            df["LastRate"] = rate.round(1)
        df["Form"] = score.round(2)
        return df

    # ---- simple endpoints --------------------------------------------------------------------
    def autocomplete(self, query):
        query = (query or "").lower()
        if not query:
            return []
        hits = self.full_players_df[self.full_players_df["Player"].str.lower().str.contains(query, na=False, regex=False)]
        return hits["Player"].tolist()

    def teams(self):
        return sorted(self.full_players_df["team"].dropna().unique().tolist())

    def players_table(self, session):
        """Every player in the pool (scraped + hand-added) for the team picker: price, raw Form and blended score."""
        df = self.apply_score_blend(session, self.full_players_df, extras=True)
        out = pd.DataFrame({
            "Player": df["Player"], "Pos": df["Pos"].astype(str).str.lower(), "team": df["team"],
            "$": pd.to_numeric(df["$"], errors="coerce"), "Form": df["FormOrig"].round(1), "Score": df["Form"].round(1),
        }).dropna(subset=["Player", "$"])
        return out.sort_values("Score", ascending=False).to_dict(orient="records")

    def team_matrix(self, session):
        """Which NBA team plays on which day, for the two selected gameweeks (teams x days)."""
        weeks = sorted(self.schedule.keys(), key=lambda x: int(x))
        if not weeks:
            return _err("⚠️ No schedule data available.")
        gws = [session.get("selected_gw1"), session.get("selected_gw2")]
        if gws[0] is None or str(gws[0]) not in self.schedule:
            gws = weeks[:2]
        gws = [str(g) for g in gws if g is not None and str(g) in self.schedule]
        per_week = {g: _int_keys(self.schedule[g]) for g in gws}
        names = set(self.full_players_df["team"].dropna()) | {t for s in per_week.values() for ts in s.values() for t in ts}
        teams = [{"team": t, "plays": [[t in per_week[g].get(d, []) for d in range(1, 8)] for g in gws]}
                 for t in sorted(names)]
        return {"weeks": gws, "teams": teams}, 200

    def available_weeks(self):
        return {"weeks": sorted(self.schedule.keys(), key=lambda x: int(x))}

    def get_score_weights_payload(self, session):
        return {"w_form": float(session.get("score_w_form", DEFAULT_W_FORM)),
                "w_last": float(session.get("score_w_last", DEFAULT_W_LAST))}

    def set_score_weights(self, session, data):
        data = data or {}
        try:
            w_form = _clean_number(data.get("w_form"), "This season's Form weight")
            w_last = _clean_number(data.get("w_last"), "Last season's TP/MP weight")
        except ValueError as e:
            return _err(f"⚠️ {e}", 400)
        if w_form + w_last <= 0:
            return _err("⚠️ At least one weight must be above 0.", 400)
        session["score_w_form"] = w_form
        session["score_w_last"] = w_last
        nf, nl = self.get_score_weights(session)
        return {"message": f"✅ Weights saved: {nf:.0%} this season's Form / {nl:.0%} last season's TP/MP.",
                "w_form": w_form, "w_last": w_last}, 200

    def set_user_team(self, session, data):
        user_team = data.get("user_team", [])
        extra_salary = float(data.get("extra_salary", 0))
        updated = self.full_players_df.copy()
        for player in user_team:
            match = updated.loc[updated["Player"] == player.get("Player")]
            if match.empty:
                self.log(f"⚠️ Player {player.get('Player')} not found in updated dataset.")
                continue
            row = match.iloc[0]
            player["Unnamed: 0"] = row.get("Unnamed: 0", "unknown")
            player["Pos"] = row.get("Pos", "unknown")
            player["Form"] = row.get("Form", "unknown")
            player["TP."] = row.get("TP.", "unknown")
            player["team"] = row.get("team", "unknown")
            # '$' stays the user's own price for the player
        session["updated_players_df"] = updated
        session["user_team"] = user_team
        session["extra_salary"] = extra_salary
        return {"message": "✅ User team saved successfully!"}, 200

    def set_week(self, session, data):
        gw1, gw2 = str(data["current_week"]), str(data["next_week"])
        if gw1 not in self.schedule or gw2 not in self.schedule:
            return _err(f"Selected week not available. Available weeks: {list(self.schedule.keys())}", 400)
        session["schedule_week1"] = self.schedule[gw1]
        session["schedule_week2"] = self.schedule[gw2]
        session["selected_gw1"] = gw1
        session["selected_gw2"] = gw2
        return {"message": f"✅ Week selection saved: GW{gw1} and GW{gw2}"}, 200

    # ---- added players -----------------------------------------------------------------------
    def add_player(self, data):
        data = data or {}
        try:
            name = " ".join(str(data.get("Player", "")).split())
            if not name:
                raise ValueError("Player name is required.")
            price = _clean_number(data.get("$"), "$ (price)", minimum=0.1)
            form = _clean_number(data.get("Form"), "Form")
            tp = _clean_number(data.get("TP."), "TP.")
            mp = _clean_number(data.get("MP"), "MP", required=False)
            pos = str(data.get("Pos", "")).strip().lower()
            if pos not in ("front", "back"):
                raise ValueError("Pos must be front or back.")
            team = str(data.get("team", "")).strip().upper()
            known = NBA_TEAMS | set(self.base_players_df["team"].dropna().unique())
            if team not in known:
                raise ValueError(f"Team must be a 3-letter abbreviation: {', '.join(sorted(known))}.")
        except ValueError as e:
            return _err(f"⚠️ {e}", 400)

        with self.lock:
            if name.lower() in set(self.base_players_df["Player"].str.lower()):
                return _err(f"⚠️ {name} is already in the pool from the scrape - the scraped data is used for him.", 400)
            original = str(data.get("original", "") or "").strip().lower()
            previous = self.added_players_df["Player"].str.lower()
            replaced = bool(original) or name.lower() in set(previous)
            row = {"Player": name, "$": price, "Form": form, "TP.": tp, "MP": mp, "Pos": pos, "team": team}
            kept = self.added_players_df[~previous.isin({original, name.lower()})]
            self.added_players_df = pd.concat([kept, pd.DataFrame([row])], ignore_index=True)
            if self.persist_added:
                self.persist_added(self.added_players_df)
            self.full_players_df = self.merge_added_players(self.base_players_df)
        verb = "updated in" if replaced else "added to"
        self.log(f"➕ {name} {verb} the pool: {row}")
        return {"message": f"✅ {name} {verb} the pool.", "replaced": replaced}, 200

    def list_added_players(self):
        scraped = set(self.base_players_df["Player"].str.lower())
        records = to_records(self.added_players_df)
        for r in records:
            r["in_scrape"] = r["Player"].lower() in scraped
        return records

    def remove_added_player(self, data):
        name = (data or {}).get("Player", "")
        with self.lock:
            self.added_players_df = self.added_players_df[self.added_players_df["Player"].str.lower() != str(name).lower()]
            if self.persist_added:
                self.persist_added(self.added_players_df)
            self.full_players_df = self.merge_added_players(self.base_players_df)
        return {"message": f"✅ {name} removed from your added players."}, 200

    # ---- schedule resolution helpers -----------------------------------------------------------
    def _two_weeks(self, session):
        """(schedule_week1, schedule_week2, weeks_used) from the session, else the first two cached weeks."""
        w1, w2 = session.get("schedule_week1"), session.get("schedule_week2")
        used = [session.get("selected_gw1"), session.get("selected_gw2")]
        if w1 is None or w2 is None:
            weeks = sorted(self.schedule.keys(), key=lambda x: int(x))
            if len(weeks) < 2:
                return None, None, None
            used = weeks[:2]
            w1, w2 = self.schedule[used[0]], self.schedule[used[1]]
        return w1, w2, used

    # ---- compute_result ----------------------------------------------------------------------
    def compute_result(self, session, data):
        gc.collect()
        option = data.get("option")
        sub_type = data.get("sub_type", "weekly")
        salary_cap = float(data.get("salary_cap", 100))
        top_n = int(data.get("top_n", 5))
        self.log(f"📢 Compute Request: {data}")

        user_team_data = session.get("user_team")
        extra_salary = float(session.get("extra_salary", 0))
        if "user_team" in session and session.get("updated_players_df") is not None:
            snapshot = pd.DataFrame(session["updated_players_df"])
            snapshot = snapshot[snapshot["Player"].isin(self.full_players_df["Player"])]
            players_data = self.merge_added_players(snapshot)
        else:
            players_data = self.full_players_df.copy()
        if players_data.empty:
            players_data = self.full_players_df.copy()

        extras = option in ("best_team", "best_biweekly_team")
        players_data = self.apply_score_blend(session, players_data, extras=extras)
        if user_team_data:
            user_team_data = self.apply_score_blend(session, pd.DataFrame(user_team_data)).to_dict(orient="records")

        excluded_players = data.get("excluded_players", []) or []
        excluded_teams = data.get("excluded_teams", []) or []

        if option == "best_team":
            pool = apply_exclusions(pd.DataFrame(players_data), excluded_players, excluded_teams)
            best_team = BestTeamFinder(pool, salary_cap).find_best_team()
            if best_team is None or best_team.empty:
                return _err("⚠️ No valid team found.")
            return {"best_team": to_records(best_team),
                    "total_form": round(float(best_team["Form"].sum()), 1),
                    "total_price": round(float(best_team["$"].sum()), 1)}, 200

        if option == "best_biweekly_team":
            return self._best_biweekly(session, data, salary_cap, excluded_players, excluded_teams)

        if option == "best_substitutions":
            return self._best_substitutions(session, data, sub_type, top_n, extra_salary,
                                            user_team_data, players_data)
        return _err("⚠️ Invalid option selected.")

    def _best_biweekly(self, session, data, salary_cap, excluded_players, excluded_teams):
        w1, w2, weeks_used = self._two_weeks(session)
        if w1 is None:
            return _err("⚠️ Need at least 2 weeks of schedule data.")
        excluded_days = {int(d) for d in (data.get("excluded_days", []) or [])}
        day_schedule = {}
        for offset, week_sched in ((0, w1), (7, w2)):
            for day, teams in week_sched.items():
                day_num = int(day) + offset
                if day_num not in excluded_days:
                    day_schedule[day_num] = teams

        included = data.get("included_players", []) or []
        all_players = self.apply_score_blend(session, self.full_players_df, extras=True)
        pool = apply_exclusions(all_players, excluded_players, excluded_teams)
        missing = all_players[all_players["Player"].isin(included) & ~all_players["Player"].isin(pool["Player"])]
        pool = pd.concat([pool, missing], ignore_index=True)

        forced = pool[pool["Player"].isin(included)]
        problems = []
        if len(forced) > 10:
            problems.append("more than 10 players")
        if (forced["Pos"].str.lower() == "front").sum() > 5 or (forced["Pos"].str.lower() == "back").sum() > 5:
            problems.append("more than 5 front court or 5 back court players")
        if (forced["team"].value_counts().max() > 2) if not forced.empty else False:
            problems.append("more than 2 players from the same NBA team")
        if forced["$"].sum() > salary_cap:
            problems.append("their combined price is above the max salary")
        if problems:
            return _err("⚠️ The players you chose to include can't fit in one team: " + "; ".join(problems) + ".")

        top_teams = BestTeamFinder(pool, salary_cap).find_best_biweekly_team(
            top_n=5, day_schedule=day_schedule, included_players=included)
        if not top_teams:
            return _err("⚠️ Could not generate any bi-weekly teams.")
        return {"top_teams": [{"score": round(float(it["score"]), 2),
                               "team": to_records(it["team"]),
                               "total_price": round(float(it["team"]["$"].sum()), 1)} for it in top_teams],
                "weeks_used": weeks_used}, 200

    def _best_substitutions(self, session, data, sub_type, top_n, extra_salary, user_team_data, players_data):
        if not user_team_data:
            return _err("⚠️ Please enter your team first!")
        start = time.time()
        untradable = data.get("untradable_players", [])
        must_trade = data.get("must_trade_players", [])
        injured_pool = data.get("injured_pool_players", [])
        sub_day = data.get("sub_day")
        sub_day = int(sub_day) if sub_day else None
        injured_on_team = []
        if injured_pool:
            players_data = players_data[~players_data["Player"].isin(injured_pool)]
            # An injured player on YOUR team scores 0 on every day, so the optimizer prefers to move him out
            # (without forcing it, unlike "must trade").
            injured_set = set(injured_pool)
            injured_on_team = [p["Player"] for p in user_team_data if p["Player"] in injured_set]
            if injured_on_team:
                user_team_data = [dict(p, Form=0.0) if p["Player"] in injured_set else p for p in user_team_data]

        sched1, sched2 = session.get("schedule_week1"), session.get("schedule_week2")
        if sched1 is None or sched2 is None:
            weeks = sorted(self.schedule.keys(), key=lambda x: int(x))
            if len(weeks) < 2:
                return _err("⚠️ No schedule data available. Please refresh the page.")
            sched1 = sched1 if sched1 is not None else self.schedule[weeks[0]]
            sched2 = sched2 if sched2 is not None else self.schedule[weeks[1]]
        sched1, sched2 = _int_keys(sched1), _int_keys(sched2)

        team_df = pd.DataFrame(user_team_data)
        pool_df = pd.DataFrame(players_data)
        optimizer = FantasyOptimizer(team_df, pool_df, sched1, sched2)
        # Week weights (score = w1 * week 1 + w2 * week 2). Defaults when not sent: bi-weekly 1/1, any-day and
        # late-week 1/0 (the dashboard always sends them).
        try:
            w1 = float(data.get("week1_weight", 1.0))
            w2 = float(data.get("week2_weight", 1.0 if sub_type == "biweekly" else 0.0))
        except (TypeError, ValueError):
            return _err("⚠️ Week weights must be numbers.")
        if w1 < 0 or w2 < 0 or w1 + w2 <= 0:
            return _err("⚠️ Week weights must be non-negative and not both 0.")

        if sub_type == "weekly":
            best = optimizer.find_best_weekly_substitutions(extra_salary, top_n, untradable_players=untradable,
                                                            must_trade_players=must_trade, sub_day=sub_day)
        elif sub_type == "weekly_anyday":
            ps = FantasyOptimizerPrefixSuffix(pd.DataFrame(user_team_data), pd.DataFrame(players_data), sched1, sched2)
            best = ps.find_best_weekly_substitutions_any_day(
                extra_salary=extra_salary, top_n=top_n, untradable_players=untradable,
                must_trade_players=must_trade, w1=w1, w2=w2, allow_domination_prune=True, shortlist_k=60)
        elif sub_type == "late_week_sub":
            late_day = int(data.get("late_week_day") or 7)
            max_subs = int(data.get("subs_remaining", 2))
            weeks = sorted(self.schedule.keys(), key=lambda x: int(x))
            gw1, gw2 = session.get("selected_gw1"), session.get("selected_gw2")
            if gw1 is None or gw2 is None:
                if len(weeks) < 3:
                    return _err("⚠️ Need at least 3 weeks of schedule data for late week sub.")
                partial_key, next_key, after_key = weeks[0], weeks[1], weeks[2]
            else:
                partial_key, next_key = str(gw1), str(gw2)
                try:
                    idx = weeks.index(next_key)
                except ValueError:
                    return _err(f"⚠️ Selected week {next_key} not found in schedule.")
                after_key = weeks[idx + 1] if idx + 1 < len(weeks) else next_key
            partial_sched = self.schedule.get(partial_key, {})
            next_sched = self.schedule.get(next_key, {})
            after_sched = self.schedule.get(after_key, {})
            ps = FantasyOptimizerPrefixSuffix(pd.DataFrame(user_team_data), pd.DataFrame(players_data),
                                              next_sched, after_sched)
            best = ps.find_best_late_week_substitutions(
                partial_week_schedule=partial_sched, next_week_schedule=next_sched,
                week_after_schedule=after_sched, late_week_day=late_day, max_subs=max_subs,
                extra_salary=extra_salary, top_n=top_n, untradable_players=untradable,
                must_trade_players=must_trade, w1=w1, w2=w2, allow_domination_prune=True, shortlist_k=60)
        elif sub_type == "biweekly":
            best = optimizer.find_best_Biweekly_substitutions(extra_salary, top_n, untradable_players=untradable,
                                                              must_trade_players=must_trade, sub_day=sub_day,
                                                              week1_candidates=2 if self.reduced_search else None,
                                                              week1_weight=w1, week2_weight=w2)
        else:
            return _err("⚠️ Invalid substitution type.")

        self.log(f"optimizer runtime: {time.time() - start:.2f} seconds")
        gc.collect()
        if not best:
            return _err("⚠️ No valid substitutions found.")

        out = []
        if sub_type == "weekly":
            for s in best:
                out.append({"new_form": s[0], "current_form": s[1], "new_salary": s[2],
                            "substitutions_out": list(s[3]), "substitutions_in": list(s[4]),
                            "new_team": clean_dict_keys(s[5]),
                            "weekly_sched": json.dumps(convert_floats(s[6]))})
        elif sub_type in ("weekly_anyday", "late_week_sub"):
            for r in best:
                subs = r["substitution_plan"]["subs"]
                item = {"total_score": r["total_score"], "week1_score": r["week1_score"],
                        "week2_score": r["week2_score"], "num_subs": r["num_subs"],
                        "substitution_plan": r["substitution_plan"],
                        "substitutions_out": [s["out"] for s in subs],
                        "substitutions_in": [s["in"] for s in subs],
                        "new_salary": round(sum(p["Salary"] for p in r["final_team"]), 1),
                        "new_team": clean_dict_keys(r["final_team"]),
                        "weekly_sched": json.dumps(convert_floats(r["weekly_schedule"])),
                        "legal": r["legal"]}
                if sub_type == "late_week_sub":
                    item["partial_week_score"] = r["partial_week_score"]
                    item["next_week_score"] = r["next_week_score"]
                out.append(item)
        else:  # biweekly
            for plan in best:
                def week(w):
                    return {"new_form": w["new_form"], "current_form": w["current_form"], "salary": w["salary"],
                            "substitutions_out": w["out"], "substitutions_in": w["in"],
                            "new_team": clean_dict_keys(w["team"]),
                            "weekly_sched": json.dumps(convert_floats(w["weekly_sched"])),
                            "subs": w.get("subs")}   # week 2: [{day, out, in, out_salary, in_salary}]
                out.append({"total_biweekly_form": plan["total_biweekly_form"],
                            "weighted_total": plan["weighted_total"],
                            "week1": week(plan["week1"]), "week2": week(plan["week2"])})
        body = {"top_substitutions": out, "injured_on_team": injured_on_team}
        if sub_type != "weekly":
            body["week_weights"] = [w1, w2]
        return body, 200

    # ---- wildcard ----------------------------------------------------------------------------
    def _wildcard_effort(self):
        if self.reduced_search:
            return {"num_perturbations": 10, "num_exclusion_runs": 6, "local_search_top_k": 10}
        return {}

    def compute_wildcard(self, session, data):
        gc.collect()
        budget = float(data.get("budget", 100))
        top_n = int(data.get("top_n", 5))
        must_include = data.get("must_include", [])
        must_exclude = data.get("must_exclude", [])
        injured = data.get("injured", [])
        w1 = float(data.get("w1", 0.5))
        w2 = float(data.get("w2", 0.3))
        w3 = float(data.get("w3", 0.2))
        selected = data.get("selected_weeks", [])

        user_team_data = session.get("user_team")
        user_team_df = self.apply_score_blend(session, pd.DataFrame(user_team_data)) if user_team_data else None

        schedules = self.schedule
        weeks = sorted(schedules.keys(), key=lambda x: int(x))
        if len(weeks) < 3:
            return _err(f"⚠️ Need at least 3 weeks of schedule data. Only {len(weeks)} available.")
        if selected and len(selected) == 3:
            k1, k2, k3 = (str(s) for s in selected)
            for wk in (k1, k2, k3):
                if wk not in schedules:
                    return _err(f"⚠️ Week {wk} not available. Available weeks: {weeks}")
        else:
            gw1 = session.get("selected_gw1", weeks[0])
            try:
                start = weeks.index(gw1)
            except ValueError:
                start = 0
            if start + 2 >= len(weeks):
                start = max(0, len(weeks) - 3)
            k1 = weeks[start]
            k2 = weeks[start + 1] if start + 1 < len(weeks) else weeks[-1]
            k3 = weeks[start + 2] if start + 2 < len(weeks) else weeks[-1]
        s1, s2, s3 = (_int_keys(schedules.get(k, {})) for k in (k1, k2, k3))

        try:
            start_t = time.time()
            optimizer = WildcardOptimizer(all_players_df=self.apply_score_blend(session, self.full_players_df),
                                          schedule_week1=s1, schedule_week2=s2, schedule_week3=s3,
                                          user_team_df=user_team_df)
            results = optimizer.find_best_wildcard_teams(budget=budget, top_n=top_n, must_include=must_include,
                                                         must_exclude=must_exclude, injured=injured,
                                                         w1=w1, w2=w2, w3=w3, **self._wildcard_effort())
            self.log(f"✅ Wildcard optimization completed in {time.time() - start_t:.2f}s")
            if not results:
                return _err("⚠️ No valid teams found with the given constraints.")
            teams = []
            for r in results:
                teams.append({"weighted_score": r["weighted_score"], "week1_score": r["week1_score"],
                              "week2_score": r["week2_score"], "week3_score": r["week3_score"],
                              "team_price": r["team_price"], "wallet_remaining": r["wallet_remaining"],
                              "team": r["team"],
                              "week1_schedule": convert_floats(r["week1_schedule"]),
                              "week2_schedule": convert_floats(r["week2_schedule"]),
                              "week3_schedule": convert_floats(r["week3_schedule"])})
            gc.collect()
            return {"top_teams": teams, "weeks_used": [k1, k2, k3],
                    "weights_used": {"w1": w1, "w2": w2, "w3": w3}}, 200
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return _err(f"⚠️ Error during wildcard optimization: {e}")

    # ---- weekly schedule ---------------------------------------------------------------------
    def print_weekly_schedule(self, session):
        user_team_data = session.get("user_team")
        if not user_team_data:
            return _err("⚠️ No team has been entered yet!")
        sched1 = session.get("schedule_week1")
        gw1 = session.get("selected_gw1")
        if sched1 is None:
            weeks = sorted(self.schedule.keys(), key=lambda x: int(x))
            if not weeks:
                return _err("⚠️ No schedule data available.")
            sched1, gw1 = self.schedule[weeks[0]], weeks[0]
        sched1 = _int_keys(sched1)
        user_team = self.apply_score_blend(session, pd.DataFrame(user_team_data))
        optimizer = FantasyOptimizer(user_team, self.apply_score_blend(session, self.full_players_df), sched1, sched1)
        return {"weekly_schedule": optimizer.print_weekly_form(), "week_number": gw1 or "N/A"}, 200
