"""Smoke / invariant tests for the optimizers, run through services.FantasyService on the frozen demo data.

They check the game rules (budget, roster shape, NBA-team cap, legal swaps), not exact scores, so they keep
passing when the data snapshot is refreshed.
"""
import pytest


def _best_team(svc, session, cap=100):
    body, status = svc.compute_result(session, {"option": "best_team", "salary_cap": cap})
    assert status == 200 and "best_team" in body, body
    return body


def test_best_team_respects_budget_and_team_caps(svc):
    body = _best_team(svc, {})
    team = body["best_team"]
    assert body["total_price"] <= 100 + 1e-6
    assert len({p["Player"] for p in team}) == len(team), "duplicate player"
    assert max(sum(p["team"] == t for p in team) for t in {p["team"] for p in team}) <= 2, "more than 2 per NBA team"
    assert sum(p["Pos"] == "front" for p in team) <= 5 and sum(p["Pos"] == "back" for p in team) <= 5


@pytest.mark.xfail(strict=False, reason="Known limitation: BestTeamFinder._repair_team_constraint can drop a player "
                                         "without finding a replacement, so the result may have 9 players.")
def test_best_team_has_ten_players(svc):
    assert len(_best_team(svc, {})["best_team"]) == 10


@pytest.mark.slow
def test_weekly_substitutions_are_legal(svc, session):
    start_salary = sum(p["$"] for p in session["user_team"])
    body, status = svc.compute_result(session, {"option": "best_substitutions", "sub_type": "weekly", "top_n": 3})
    assert status == 200 and body["top_substitutions"], body
    names = {p["Player"] for p in session["user_team"]}
    for plan in body["top_substitutions"]:
        assert len(plan["substitutions_out"]) == len(plan["substitutions_in"]) <= 2
        assert set(plan["substitutions_out"]) <= names
        assert not set(plan["substitutions_in"]) & names
        assert plan["new_salary"] <= start_salary + session["extra_salary"] + 1e-6
        assert plan["new_form"] >= plan["current_form"] - 1e-6
        assert len(plan["new_team"]) == 10


@pytest.mark.slow
def test_untradable_player_is_never_traded(svc, session):
    keep = session["user_team"][0]["Player"]
    body, _ = svc.compute_result(session, {"option": "best_substitutions", "sub_type": "weekly", "top_n": 3,
                                           "untradable_players": [keep]})
    assert all(keep not in plan["substitutions_out"] for plan in body["top_substitutions"])


@pytest.mark.slow
def test_anyday_plan_is_legal_and_within_wallet(svc, session):
    body, status = svc.compute_result(session, {"option": "best_substitutions", "sub_type": "weekly_anyday", "top_n": 2})
    assert status == 200 and body["top_substitutions"], body
    for plan in body["top_substitutions"]:
        assert plan["legal"] is True
        assert plan["substitution_plan"]["final_wallet"] >= -1e-6
        assert plan["num_subs"] <= 2


def test_substitutions_require_a_saved_team(svc):
    body, _ = svc.compute_result({}, {"option": "best_substitutions", "sub_type": "weekly"})
    assert "error" in body


def test_score_weights_validation(svc):
    s = {}
    assert svc.set_score_weights(s, {"w_form": 0, "w_last": 0})[1] == 400
    body, status = svc.set_score_weights(s, {"w_form": 7, "w_last": 3})
    assert status == 200 and svc.get_score_weights(s) == pytest.approx((0.7, 0.3))


def test_add_player_rejects_players_already_in_the_pool(svc):
    existing = svc.base_players_df.iloc[0]["Player"]
    _, status = svc.add_player({"Player": existing, "$": 5, "Form": 10, "TP.": 100, "Pos": "front", "team": "DEN"})
    assert status == 400


def test_default_score_blend_is_this_season_only(svc):
    assert svc.get_score_weights({}) == (1.0, 0.0)
    assert svc.get_score_weights_payload({}) == {"w_form": 1.0, "w_last": 0.0}


@pytest.mark.slow
@pytest.mark.parametrize("sub_type", ["weekly_anyday", "late_week_sub", "weekly"])
def test_team_salary_keeps_the_price_you_hold_players_at(svc, sample_team, sub_type):
    """A player you hold at a price different from the data keeps YOUR price in the new team; only incoming players
    use the data price. So new team salary + wallet left == old team salary + extra salary (money is conserved)."""
    team = [dict(p) for p in sample_team]
    team[0]["$"] = round(team[0]["$"] + 1.5, 1)          # held 1.5 above the data price
    team[1]["$"] = round(team[1]["$"] - 0.7, 1)          # held 0.7 below
    extra = 2.0
    s = {}
    svc.set_user_team(s, {"user_team": team, "extra_salary": extra})
    first, second = svc.available_weeks()["weeks"][:2]
    svc.set_week(s, {"current_week": first, "next_week": second})
    body, status = svc.compute_result(s, {"option": "best_substitutions", "sub_type": sub_type, "top_n": 2})
    assert status == 200 and body["top_substitutions"], body
    old_total = sum(p["$"] for p in team)
    for plan in body["top_substitutions"]:
        new_total = sum(p["Salary"] for p in plan["new_team"])
        if sub_type == "weekly":
            assert plan["new_salary"] == pytest.approx(new_total, abs=0.11)
            assert new_total - old_total <= extra + 1e-6
        else:
            wallet = plan["substitution_plan"]["final_wallet"]
            assert new_total + wallet == pytest.approx(old_total + extra, abs=0.11)
            assert plan["new_salary"] == pytest.approx(new_total, abs=0.11)


def test_players_table_lists_prices_form_and_score(svc):
    rows = svc.players_table({})
    assert len(rows) >= 100
    first = rows[0]
    assert {"Player", "Pos", "team", "$", "Form", "Score"} <= set(first)
    assert {r["Pos"] for r in rows} <= {"front", "back"}
    assert all(r["Score"] == r["Form"] for r in rows[:20])           # default blend = this season only
    s = {}
    svc.set_score_weights(s, {"w_form": 0, "w_last": 100})
    assert any(r["Score"] != r["Form"] for r in svc.players_table(s))


def test_team_matrix_covers_every_team_and_both_weeks(svc, session):
    body, status = svc.team_matrix(session)
    assert status == 200 and len(body["weeks"]) == 2
    teams = {t["team"] for t in body["teams"]}
    assert set(svc.teams()) <= teams
    for t in body["teams"]:
        assert len(t["plays"]) == 2 and all(len(w) == 7 for w in t["plays"])
    assert any(any(w) for t in body["teams"] for w in t["plays"])


@pytest.mark.slow
@pytest.mark.parametrize("sub_type", ["weekly", "weekly_anyday"])
def test_injured_player_on_my_team_scores_zero(svc, session, sub_type):
    """A player of my team listed as injured scores 0 in the daily team form (he is not forced out like 'must trade').
    The optimizer then moves him out whenever that is a good use of the subs; if he stays he must count as 0."""
    star = max(session["user_team"], key=lambda p: p["Form"])["Player"]   # the most valuable player on the team
    req = {"option": "best_substitutions", "sub_type": sub_type, "top_n": 3}
    healthy, _ = svc.compute_result(session, dict(req))
    assert healthy["injured_on_team"] == []
    kept = [p for plan in healthy["top_substitutions"] for p in plan["new_team"] if p["Player"] == star]
    assert kept and all(p["Form"] > 0 for p in kept)
    injured, status = svc.compute_result(session, dict(req, injured_pool_players=[star]))
    assert status == 200 and injured["injured_on_team"] == [star]
    for plan in injured["top_substitutions"]:
        assert star not in plan["substitutions_in"]
        assert all(p["Form"] == 0 for p in plan["new_team"] if p["Player"] == star)
    if sub_type == "weekly":     # with the weekly search the best plans move him out
        assert any(star in plan["substitutions_out"] for plan in injured["top_substitutions"])
