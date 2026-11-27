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
