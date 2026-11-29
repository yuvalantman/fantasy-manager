# Fantasy Manager: project guide for AI assistants

Read this file first; it is meant to replace exploring the repository. It describes what the project is, how the code is
laid out, how a request flows through the app, and exactly how each optimizer works. Facts below were checked against the
code (state: `main`, November 2026). Items marked **Gotcha** are traps; **Known issue** items are unfixed bugs.

## 1. What it is

A Flask web app plus Python optimizers for the **NBA Fantasy "Fantasy 5"** game (nbafantasy.nba.com). The owner (Yuval, a
solo author) uses it to pick a team and decide weekly trades. Repo: `github.com/yuvalantman/fantasy-manager`, default branch
`main`. Live demo (runs the same Python in the browser via Pyodide): `https://yuvalantman.github.io/fantasy-manager/`.

### Game rules the optimizers encode
- Roster = **10 players: 5 front court + 5 back court** (`Pos` is `front` or `back`).
- **Daily lineup**: each day only the **5 best-scoring players whose NBA team plays that day** count, with **at most 3 from
  one court**. A player's daily score is his `Form` on days his NBA team plays, else 0. Lineup = top 3 playing fronts +
  top 3 playing backs, then the best 5 of those 6.
- **Salary cap** (default 100). Prices have 1 decimal. Selling returns the price **you hold the player at** (can differ
  from the market price); buying costs the **market (data) price**. The wallet may never go negative.
- **At most 2 players from the same NBA team.**
- A gameweek (GW) has up to 7 days (day 1 = Monday). A trade takes effect from a chosen day; days before use the old team.
- A weekly allowance of **0-2 substitutions** is the unit the substitution tools optimize.

### Score of a player ("Form")
Everywhere in the app the number called `Form` is a blended score (`FantasyService.apply_score_blend`):

    score = w_form * Form + w_last * (last_season_TP / last_season_MP * 32)

Weights are normalised; **default 1.0 / 0.0 (this season only)**; per-session slider 100/0 ... 0/100. A player without
last-season data (or with MP < 100) uses `Form` alone. `Form` in the CSV = NBA Fantasy "points per game, last 30 days".
Raw `Form` is kept as `FormOrig` where the UI needs it. Last season's table is `data/last_season_players.csv` (cols incl.
`TP.`, `MP`).

## 2. Repository map

```
app.py                     Flask routes: one thin route per FantasyService method; waitress server in __main__
services.py                FantasyService: ALL app logic, framework-free (shared by Flask and the Pyodide demo)
best_team_finder.py        BestTeamFinder: best team (knapsack DP) and bi-weekly team (MILP)
optimizer.py               FantasyOptimizer: weekly + bi-weekly substitutions, daily-lineup helpers
optimizer_prefix_suffix.py FantasyOptimizerPrefixSuffix: any-day and late-week substitutions (prefix/suffix sums)
wildcard.py                WildcardOptimizer: best complete team from scratch over 3 weeks
data_loader.py             Selenium + BeautifulSoup scraper with 6 h cache (imported only by the full app)
templates/index.html       The whole dashboard markup (Jinja); templates/static/{css/app.css, js/{api,ui,app}.js, logo, sample_team.json}
data/                      Full app's live data (5 files, see sec. 3)
demo/                      Frozen data (demo/data/), run_demo.py, build_docs.py, web/{router.py,pyodide-worker.js,pyodide-backend.js}
docs/                      GitHub Pages site (GENERATED: index.html, js/, py/, static/) + hand-written *.md (this guide, OPTIMIZER_ALGORITHM.md = author's prefix/suffix write-up) + portfolio-metadata.json
tests/                     pytest suite on demo data (no network)
archive/                   Unused legacy data/code (nothing imports it)
research/injury-prediction/  git-ignored local experiment (only its README is tracked)
```
`__init__.py` at the root re-exports `FantasyOptimizer`/`BestTeamFinder` (relative imports; mostly irrelevant). Other docs:
`docs/architecture.md`, `docs/algorithms.md`, `docs/technical-overview.md` (older long-form notes), `README.md`.

### Three ways it runs (same `services.py` in all)
| Runtime | Start | Data | Notes |
|---|---|---|---|
| Full app | `python app.py` (port 5000, or `PORT`) | `data/` (live scrape) | **Startup blocks** on `load_teams()` + `get_or_update_schedule(4)` when the 6 h cache is stale (headless Chrome). Writes hand-added players to `data/added_players.csv` |
| Local demo | `python demo/run_demo.py` (`DEMO_MODE=1`) | `demo/data/` | no scraping; nothing written; `reduced_search=True` |
| Browser demo | `docs/index.html` on GitHub Pages | same frozen files | Pyodide 0.26.4 in a Web Worker; `router.py` replaces Flask; `ProcessPoolExecutor` aliased to `ThreadPoolExecutor` |

Install: `pip install -r requirements.txt` (full) or `demo/requirements.txt` (no selenium). Python 3.11, Windows is the dev OS.

## 3. Data

`data/` (full app) holds only: `top_update_players_2027.csv` (scraper output = player table), `last_season_players.csv`,
`added_players.csv` (hand-added), `schedule_cache.json`, `teams_scrape_timestamp.json`. `demo/data/` is the frozen copy
(`players.csv`, `added_players.csv`, `last_season_players.csv`, `schedule_cache.json`); it is what tests, the local demo
and Pages use. Currently a **gameweek 6-9 snapshot, 299 players**.

- Player table columns: `(unnamed index), Player, $, Form, TP., Pos, team`. `$` = market price, `team` = 3-letter code.
- `schedule_cache.json`: `{"last_updated": iso, "weeks": {"6": {"1": ["ATL","BOS",...], "2": [...], ...}, ...}}`: for each
  gameweek, day number -> list of NBA teams playing. JSON keys are strings; code converts with `_int_keys`. GW6 has only 6
  days in the scrape.
- `added_players.csv`: `Player,$,Form,TP.,MP,Pos,team`. A hand-added player is ignored if the scrape already has him
  (the scrape wins). In demo/Pyodide mode additions live in memory only.
- Scraper (`data_loader.py`): headless Chrome via Selenium, "Front Court" and "Back Court" views of the NBA Fantasy player
  page sorted by "Fantasy points per game (last 30)"; keeps players with Form >= 15 plus everyone in last season's table;
  schedule from `nbafantasy.nba.com/fixtures`. All paths are anchored to `DATA_DIR` (repo `data/`). Cache valid 6 h
  (same sort option). Selectors are generated CSS class names, so they break when the site changes.
- **Gotcha**: refreshing demo data = copy `data/top_update_players_2027.csv` -> `demo/data/players.csv` and
  `data/schedule_cache.json` -> `demo/data/schedule_cache.json`, then `python demo/build_docs.py`.
- The scraped NBA Fantasy data is third-party; do not assume redistribution rights.

## 4. Request flow

Browser UI -> `API` (`templates/static/js/api.js`) -> transport:
- Flask: `fetch(path)` -> `app.py` route -> `FantasyService.<method>(session, payload)` -> JSON.
- Pyodide demo: `API.transport` is replaced (`demo/web/pyodide-backend.js`) to `postMessage` into the worker, which calls
  `Router.handle(method, path, body)` (`demo/web/router.py`) -> the same service method.

Every service method returns `(body, status)`; errors are `{"error": "..."}`. Per-user state is a dict-like `session`
(Flask-Session on disk under `.flask_session/`; a plain dict in the worker).

### Endpoints
| Route | Method | Purpose |
|---|---|---|
| `/` | GET | dashboard HTML |
| `/autocomplete?query=` | GET | player names containing the text (the UI waits for >= 2 chars) |
| `/get_teams` | GET | sorted NBA team codes in the pool |
| `/players` | GET | all players: `Player, Pos, team, $, Form (raw), Score (blended)`, sorted by Score; feeds the picker table, data prices, roster rules |
| `/team_matrix` | GET | `{weeks:[gw,gw], teams:[{team, plays:[[7 bools],[7 bools]]}]}` for the two selected GWs |
| `/get_available_weeks` | GET | `{weeks:[...]}` |
| `/score_weights` | GET | `{w_form, w_last}` |
| `/set_score_weights` | POST | `{w_form, w_last}` (any non-negative numbers, not both 0) |
| `/set_week` | POST | `{current_week, next_week}` -> session `schedule_week1/2`, `selected_gw1/2` |
| `/set_user_team` | POST | `{user_team:[{Player,$}...], extra_salary}`; `$` = the price you hold him at; server fills Pos/Form/TP./team from the pool |
| `/compute_result` | POST | see below |
| `/compute_wildcard` | POST | `{budget, top_n, must_include, must_exclude, injured, w1,w2,w3, selected_weeks:[3 GWs]}` |
| `/print_weekly_schedule` | POST | the saved team's daily lineups for the first selected week |
| `/added_players`, `/add_player`, `/remove_added_player` | GET/POST/POST | manage hand-added players (add_player with `original` renames/edits) |

`/compute_result` body: `option` in {`best_team`, `best_biweekly_team`, `best_substitutions`}.
- `best_team`: `salary_cap, excluded_players, excluded_teams` -> `{best_team, total_form, total_price}`.
- `best_biweekly_team`: `salary_cap, excluded_days` (1-14; 8-14 = week 2), `included_players` (forced), `excluded_players,
  excluded_teams` -> `{top_teams:[{score, team, total_price}], weeks_used}` (5 options). Validates that forced players can
  fit (<=5 per court, <=2 per NBA team, price <= cap).
- `best_substitutions`: `sub_type` in {`weekly`, `weekly_anyday`, `late_week_sub`, `biweekly`}, `top_n`,
  `untradable_players`, `must_trade_players` (1-2 players that must leave), `injured_pool_players`, `sub_day` (weekly and
  biweekly only), `late_week_day` (5-7), `subs_remaining` (1-2), `week1_weight/week2_weight` (non-negative, not both 0;
  the dashboard always sends them; defaults when missing: biweekly 1/1, any-day and late-week 1/0)
  -> `{top_substitutions:[...], injured_on_team:[names], week_weights:[w1, w2]}` (`week_weights` for all but weekly).

### Session keys
`user_team` (list of dicts), `extra_salary`, `updated_players_df` (pool snapshot at save time), `schedule_week1/2`,
`selected_gw1/2`, `score_w_form`, `score_w_last`. Without `/set_week` the first two cached weeks are used.
The subs tools need a saved team ("Save Team" in the UI); Best Team, Bi-Weekly Team, Wildcard do not.
A session cookie persists server-side state (e.g. a saved blend) across restarts of the browser tab.

### Pool handling in `compute_result`
Pool = scraped players + hand-added players (`merge_added_players`), then the score blend is applied. For substitutions the
user's team rows keep **their** `$` (held price) and blended `Form`; the pool rows use the market price. Injured pool
players are removed from the candidate pool. **Injured players that are on your own team get `Form = 0.0`** so the daily
lineups stop counting them (a soft preference to trade them out, not forced like must-trade). They are reported in
`injured_on_team`; the UI shows a notice.

## 5. The optimizers (how each one works)

Shared building block: **daily lineup score**. For a roster and a day: take players whose NBA team plays, keep the top 3
fronts and top 3 backs by `Form`, then the top 5 of those six; sum their forms. A **weekly score** = sum over days 1-7.
(`FantasyOptimizer.build_day_lineup`, `BestTeamFinder._calculate_true_biweekly_score`, `wildcard._compute_weekly_lineup_score`,
`prefix_suffix._compute_daily_score` all implement this.)

### 5.1 Best team: `BestTeamFinder.find_best_team` (best_team_finder.py)
Ignores the schedule; maximizes the sum of `Form` of 10 players under the cap.
1. Prices become integers in tenths (`int(price*10)`). Fronts and backs are separate pools.
2. `_knapsack_dp`: `dp[k][w]` = best score using exactly `k` players of that court with total cost `w` (k up to 5). Standard
   0/1 knapsack with a `choices` table for backtracking.
3. Combine: for every budget split `w_front + w_back = cap`, total = `dp_front[5][w_front] + dp_back[5][w_back]`; take the max.
4. Backtrack both sides to get 5+5 players.
5. `_repair_team_constraint`: the DP ignores "max 2 per NBA team". If some team has > 2 players, remove that team's
   lowest-Form extras and, for each removed player, add the best-Form available player of the same court that fits the
   remaining money and whose NBA team still has < 2 players. Loops until no team exceeds 2.
- **Known issue**: if no replacement fits, the player is simply dropped, so the result can have **9 players**. A test
  (`test_best_team_has_ten_players`) is marked `xfail(strict=False)`; it currently passes on the demo data (XPASS).
- Not optimal when step 5 triggers (heuristic).

### 5.2 Bi-weekly team: `find_best_biweekly_team` -> `_find_best_biweekly_teams_milp`
Exact optimization of the true two-week score with a mixed-integer LP (`scipy.optimize.milp`, HiGHS).
- Variables: `x[i]` binary (player i on the team), `y[i,d]` in [0,1] (player i counts in day d's lineup) only for days his
  team plays; `day_schedule` maps day number (1-14) -> playing teams; `excluded_days` are simply absent.
- Objective: maximize `sum(Form[i] * y[i,d])`.
- Constraints: `y[i,d] <= x[i]`; per day `sum y <= 5`, `<= 3` front, `<= 3` back; exactly 5 front and 5 back picked; total
  price <= cap; at most 2 per NBA team; forced players fixed to 1. For fixed `x` the lineup subproblem is totally
  unimodular, so `y` can stay continuous.
- Top 5 distinct teams: after each solve add a no-good cut so the next team differs from every previous one by >= 2 players.
  60 s time limit per solve. Score re-reported with `_calculate_true_biweekly_score`.
- A pre-MILP candidate-pool method still exists below it as a fallback if scipy is missing.

### 5.3 Weekly substitutions: `FantasyOptimizer.find_best_weekly_substitutions` (optimizer.py)
Finds the best 1-2 swaps for the saved team for one gameweek (`sub_type=weekly`).
1. Build a player x day matrix `Day1..Day7` (Form if the NBA team plays that day else 0) for the team and the pool (the pool
   excludes your players).
2. `base_lineup` = per-day lineups of the current team (`build_day_lineup`); baseline = current weekly form.
3. Pre-generate every IN option (`InOptions`): single players keyed by court (`F`/`B`) and **pairs** keyed `FF`/`BB`/`FB`
   (numpy index arrays, same order as `itertools.combinations`), each sorted by total market price (stable sort).
4. For each OUT set (1 or 2 players of the team), skipping `untradable` players and applying `must_trade` (the OUT set must
   include a must-trade player; with 2 must-trades only 2-player swaps count): the budget is `out_held_price_sum +
   extra_salary`; use `bisect` on the price list to take all IN options of the **same court composition** that fit.
5. Remove the OUT players from a clone of the lineup once (`update_day_lineup_remove`; lineups keep every playing player
   per court in `all_front`/`all_back`, so the best bench player steps in). **Exact bound pruning**: compute every pool
   player's single gain over the removed lineup in one numpy pass (`InOptions.single_gains`); the daily lineup value is
   the weighted rank of a laminar matroid (<=3F, <=3B, <=5), hence submodular, so `gain(p1) + gain(p2)` bounds a pair's
   gain. IN options whose bound cannot beat the current heap minimum are skipped (the threshold only rises, so the result
   is identical to evaluating everything). The rest are evaluated in the original order: add the IN players
   (`update_day_lineup_add`) and sum the days (`evaluate_swap_fast`). Keep a min-heap of the top N (`top_n`) that beat
   the no-sub baseline. Typically < 0.1% of the affordable swaps are evaluated.
6. The winners are re-scored with `print_weekly_form` (ground truth daily schedule) and re-sorted. `sub_day` > 1 means days
   before it use the old team and the rest the new team; optimization then only counts days `sub_day..7`.
- Courts are preserved by construction (F-for-F, B-for-B, FF/BB/FB). **The per-NBA-team cap (max 2) is NOT checked in this
  weekly search.**
- Money: new total = held total - out held prices + in market prices. Returns tuples
  `(new_form, current_form, new_salary, out_names, in_names, new_team_records, weekly_schedule)`.

### 5.4 Bi-weekly substitutions: `find_best_Biweekly_substitutions` (optimizer.py)
Plan = 0-2 subs before week 1 and 0-2 more before week 2, maximizing `weighted_total = week1_weight * week1_form +
week2_weight * week2_form` (default 1/1; plans also carry the plain `total_biweekly_form`); one global budget
(`start_total + extra_salary`). Week-1 candidates are still chosen by week-1 score alone, whatever the weights.
Both weeks use the **any-day search** (5.5) through `_any_day_options(team, schedule, wallet, untradable, must_trade,
n_options, min_sub_day)`: it runs `find_best_weekly_substitutions_any_day(w1=1, w2=0)` and keeps one plan per distinct
final roster (the same trades on other days collapse; equal scores prefer the roster with more total form).
1. Week 1: schedule 1, wallet = `extra_salary`, untradable and must-trade apply, subs only on days >= `sub_day`
   (`min_sub_day`; days before are played by the current team). The best `max(50, 4*top_n)` distinct rosters (or
   `week1_candidates` when reduced) are the candidates, the no-sub roster included when it ranks.
2. Week 2 from each candidate: schedule 2, wallet = `max_total_salary - week1_salary`, untradable kept; kept players
   sell at the held price, week-1 arrivals at the price paid. Up to 4 week-2 options per candidate are combined.
   Both weeks' `subs` carry `day`. (`find_best_weekly_substitutions` / `_second` are no longer called by this mode.)
3. Keep a heap of the best `top_n` weighted totals. A `⏱️ Bi-weekly timing` log line splits the time.
- Speed (demo data, full search, 50 candidates): about 2-3 s. Before the Nov 2026 work it took ~230 s with 20
  candidates and one fixed sub day per week (94% of that was the 20 week-2 searches, ~11 M lineup evaluations).
  Any-day subs find better plans (demo data: 1623.4 vs 1611.2; with `sub_day=3`, 1537.0 vs 1526.5).
- It is still a heuristic: only the top week-1 candidates (by week-1 score) are extended. The default was raised from
  20 to 50 because on the demo data with `sub_day=3` 20 candidates missed a better plan (1520.7 vs 1526.5; 50, 100 and
  200 all give 1526.5). Cost is about 0.05-0.1 s per candidate.

### 5.5 Any-day substitutions: `FantasyOptimizerPrefixSuffix.find_best_weekly_substitutions_any_day`
(optimizer_prefix_suffix.py, about 2200 lines; also `docs/OPTIMIZER_ALGORITHM.md`)
Like 5.3 but a swap can happen on **any day 1-7** (or from `min_sub_day` on) and the two subs can be on different days.
- Data model: `PlayerData` (name, pos, nba_team, form, `salary_my_team` = what selling brings, `salary_market` = what buying
  costs, `day_bitmask`, `day_forms`). For your own players `salary_my_team` = the price you typed; for pool players both
  equal the market price. `TeamState` holds per-day sorted front/back forms, daily scores and prefix sums.
- Candidate reduction: `_apply_domination_pruning` removes a candidate if another player of the **same NBA team and court**
  has form >= and price <= (one strictly). `_build_shortlist` scores each remaining candidate by how much it beats the
  team's current 3rd-best player of its court per day (`_compute_shortlist_score`) and keeps the top `shortlist_k` (60).
- Scenarios: no sub; single sub (out, in, day); double sub on the **same day** (pairs); double sub on **different days**
  `d1 < d2`. The week splits into segments played by rosters T0 (days < d1), T1 (d1..d2-1), T2 (d2..7). With prefix sums of
  T0 and T1 and suffix sums of T2, each `(d1,d2)` is O(1): `seg1 = T0_prefix[d1-1]`, `seg2 = T1_prefix[d2-1] - T1_prefix[d1-1]`,
  `seg3 = T2_suffix[d2]`. T1/T2 daily scores are computed once per (out,in) choice instead of 21 times.
- Feasibility per step: wallet starts at `extra_salary`; each sub does `wallet += out.salary_my_team; wallet -= in.salary_market`
  and must stay >= 0 (a player bought then sold again is sold at market price); `_check_team_constraints` requires 10
  players, 5F+5B and **max 2 per NBA team**; untradable/must-trade rules apply.
- Objective: `weighted = w1 * week1_score + w2 * week2_baseline` (week-2 baseline = the resulting roster with no further subs
  on the second schedule, cached per roster). Weights come from the dashboard (default 1/0; then the "Week 2 baseline"
  stat is informational and is computed only for the returned plans).
- Speed details (Nov 2026, results identical to before): feasibility and the 7 daily scores of a new roster are computed
  once per (out, in) choice and reused for every sub day (summed in the same order, so floats are identical); results go
  into a top-N heap (ties keep evaluation order, like the old stable sort) instead of a ~500k-dict list; final rosters are
  only re-validated one by one when the starting roster itself breaks a rule (the loops keep 5F+5B and the NBA cap).
- Exact bound pruning when `w2 == 0 and w1 > 0`: same-day pairs use `score(R + a + b) <= R + gain(a) + gain(b)` per day
  (R = team minus the sold pair; one numpy pass per sold pair, then a per-day vector filter against the heap threshold);
  different-day second subs use `score(T1 - out2 + in2) <= T1 + gain_T1(in2)` (independent of out2; one pass per T1).
  Skipped options could never enter the top N, the rest are evaluated exactly in the original order: identical output.
- The 60-player shortlist is a heuristic, but on the demo data the top 5 plans equal an exhaustive search (whole pool, no
  domination pruning; 36-80 s) in 5 scenarios.
- Output per plan: `substitution_plan` {subs:[{day,out,in,out_salary,in_salary}], starting_wallet, final_wallet}, `final_team`
  (each row's `Salary` = the held price for kept players, market price for incoming), `weekly_schedule`, `legal`.
- `PerformanceStats` prints a timing table; about 0.1 s on the demo data (0.7 s with a week-2 weight, where the bound pruning is off; was 8 s). The module also defines a module-level
  `_evaluate_scenario_worker` meant for multiprocessing (the service does not use it).

### 5.6 Late-week substitutions: `find_best_late_week_substitutions` (same class)
Scenario: it is day X of the current week (Fri/Sat/Sun) with N subs left. Subs happen on day X and the new team carries
through the rest of this week **and** the next full week. Score A = partial week (days X..7 on the current week's schedule)
+ next week (full); Score B = the week after. Objective `w1*A + w2*B`; same shortlist, pruning and wallet rules as 5.5 with
at most `subs_remaining` (1-2) subs on that single day.
- Weights come from the dashboard's Week weights box (default 0.8 / 0.2). About 0.4 s on the demo data.

### 5.7 Wildcard: `WildcardOptimizer.find_best_wildcard_teams` (wildcard.py)
Builds the best complete 10-player team from scratch for three consecutive gameweeks, objective
`w1*W1 + w2*W2 + w3*W3` (UI default 0.5/0.3/0.2, normalised) where `Wk` is the week's daily-lineup score of the whole team.
It is a **heuristic** (diverse good teams), not a proof of optimality.
1. `_build_player_data`: drop must-exclude and injured players; price = the price you hold if he is on your saved team, else
   market; per-week bitmasks, daily forms and per-player weekly scores; `weighted_score`.
2. `_generate_candidate_teams` (budget = `budget`, must-includes are pre-placed):
   - Phase 1: run the **front/back knapsack DP** (same split-combination idea as 5.1, top 30 budget splits each) under ~17
     different scoring functions (weighted, each week, form, total games, form x games, value per price, week-biased and
     "pure week" variants) plus `num_perturbations` (60) noisy copies of the weighted score.
   - Phase 2: `num_exclusion_runs` (40) runs that randomly drop 2-4 of the top 15 fronts and backs, with the weighted and a
     perturbed score.
   - Phase 3: up to ~100 random score-weighted valid teams.
   - Every candidate goes through `_repair_team_constraint` (NBA-team cap, budget, must-includes) and is de-duplicated.
3. `_local_search_batch`: hill-climbing on the top `local_search_top_k` (100) candidates using the true weighted team score
   (`_local_search_improve_team`: swap one non-must-include player for a same-court candidate that fits price and NBA-team
   cap; accept if the score rises by > 0.1; up to 50 iterations, stops after 15 without improvement).
4. Re-score every candidate exactly, sort, return `top_n` with team rows (`Salary` = effective price, `MarketPrice`, `Form`)
   and the three weekly schedules, `team_price`, `wallet_remaining`.
- Reduced search (demo only): 10 perturbations, 6 exclusion runs, local search on 10 (about 23 s vs 182 s native).

### 5.8 Reduced search
`FantasyService(reduced_search=True)` (demo/Pyodide): wildcard as above; bi-weekly substitutions `week1_candidates=2`.
Single native timings on the demo data (not a benchmark): any-day about 0.1 s (was 8 s), late-week 0.4 s, weekly under
1 s (was ~16 s), bi-weekly subs 2-3 s full (was ~230 s), wildcard 182 s full. In the browser the reduced runs take 1-2 minutes.

## 6. Frontend (`templates/index.html`, `templates/static/`)

Vanilla JS, no build step, no framework. `api.js` (`window.API`: `get/post`, replaceable `transport`), `ui.js` (`window.UI`:
`$`, `$$`, `esc`, `num`, `money`, `icon` (inline SVG paths), `toast`, `withLoader` (spinner + progress bar), `Autocomplete`
(ignores untrusted/programmatic input events so a pick never reopens the list), `ChipPicker` (search + removable chips),
`pickFromList` (modal checklist)), `app.js` (everything else, one IIFE, state object `S`).

Layout: top bar (brand, Current/Next GW + Apply, Score blend slider popover, theme toggle) + navigation + `main` (six
`section`s: Best Team, Bi-Weekly Team, Substitutions, Wildcard, Weekly Schedule, Add Player) + **My Team** panel. Navigation
is a left sidebar at >= 1700 px and a tab strip below that. Each tool section = `.workspace` (settings card + results) and
the settings **collapse** once results are shown (a "Show/Hide settings" button). A CSS container query on `main` stacks
the settings above the results when `main` is narrower than 1000 px. Tables fit their card (no sideways scroll).
Colors: brand navy/gold + Okabe-Ito colour-blind-safe palette, light/dark theme (CSS variables, `localStorage` `fm-theme`).
Meaning is never colour-only: IN/OUT use arrows and words, courts F/B badges, schedule matrix uses check and cross marks.

My Team behaviour: 10 rows of name + held price. Picking a name (autocomplete, **Browse players** dialog, or Sample) fills
the **data price**; the price can be edited; rows whose price differs from the data get a dashed border + tooltip.
**Browse players** = modal with front/back tables, filters (name, NBA team, max salary, min form), sortable columns; a click
adds to the first free row unless it breaks 10 players / 5 per court / 2 per NBA team (reason shown inline). Sample loads
names from `sample_team.json` and prices from the data, and sets extra salary so the total is 100.
Weekly Schedule page also shows the team x day **matrix** (both selected GWs, your teams starred).

Substitution UI: modes weekly / any-day / late-week / bi-weekly; untradable and must-trade pickers; injured-pool chips;
optional substitution day; **Week weights** box (w1/w2 inputs, shown for any-day, late-week and bi-weekly, defaults reset
per mode by `WEEK_WEIGHTS`/`onSubTypeChange` in app.js: 1/0, 0.8/0.2, 1/1); paging between plans; per-plan courts, trades,
schedule accordion.
Pyodide demo specifics: `index.html` is rendered with `static_demo=True` (boot overlay + `js/pyodide-backend.js`), assets
resolve to `static/...`, `window.STATIC_DEMO` makes loaders say "can take 1-2 minutes".

## 7. Tests and workflows

- `python -m pytest` (~2-3 min; needs only pandas/numpy/scipy/flask/flask-session; selenium optional). Runs on `demo/data`,
  asserts rules and invariants, not exact scores: best-team caps, legal weekly and any-day plans, untradable rule, held
  price conserved (`new total + wallet == old total + extra`), injured player scores 0, lineup removal promotes the bench,
  bi-weekly plans consistent (week-2 score = its displayed daily totals) and within budget, players table, matrix, Flask demo
  routes, Pyodide router JSON, `data_loader` path handling (scraper stubbed). Slow tests are marked `slow`.
- After changing `templates/`, `services.py`, `router.py` or any optimizer: **`python demo/build_docs.py`** and commit `docs/`
  (it deletes and regenerates only index.html, js/, py/, static/, .nojekyll).
- Flask caches templates: restart the server to see template/Python edits; hard-refresh (Ctrl+Shift+R) for CSS/JS.
- Preview servers for a built-in browser: `.claude/launch.json` (git-ignored) has `demo` (port 5000) and `pages`
  (`python -m http.server 8000 --directory docs`).

## 8. Gotchas for editing

- **Most `.py/.js/.css/.html` files use CRLF line endings.** Use exact-string edits that preserve them; whole-file
  rewrites create noisy diffs. Git has `autocrlf` warnings (harmless).
- Windows console is cp1252: the optimizers print emoji, so set `PYTHONUTF8=1` for scripts (`run_demo.py` does it itself).
- `FantasyOptimizer` methods rename `$` -> `Salary` on their DataFrames in place; results carry `Salary`, not `$`.
- Day keys are strings in JSON and ints inside the optimizers (`_int_keys`).
- Keep `services.py` free of Flask imports (it also runs inside Pyodide); only `app.py` may import Flask.
- Prices are held to one decimal; DP code multiplies by 10 and truncates with `int()`.
- Players are keyed by exact `Player` string; names with accents/suffixes (e.g. "Jabari Smith Jr.") must match the data.
- `data/` files change whenever the full app runs (live scrape), so they often show as modified in git; they are not part of
  feature commits.

## 9. Known issues and open questions

1. `BestTeamFinder.find_best_team` can return 9 players (repair drops a player when no replacement fits).
2. (Resolved Nov 2026) Week weights are now set in the dashboard; late-week defaults to the documented 0.8/0.2.
3. Weekly substitutions (5.3) do not enforce the max-2-per-NBA-team rule (bi-weekly now uses the any-day search in
   both weeks, which does).
4. The injured-on-my-team rule is only "form = 0"; the optimizer keeps him when removing him is not the best use of the two
   subs (an optional stronger ranking penalty was offered but not implemented).
5. Scraper is fragile (generated class names) and needs Chrome; no CI; no LICENSE file (all rights reserved by default);
   scraped third-party data is republished in `data/` and `docs/py/data/`.
6. `docs/` generated files must be rebuilt manually after code changes (no automation).

## 10. Repo/git conventions

Single author. History was rewritten once to purge a large injury dataset (commit hashes changed; local backup of the old
history lived in `../fantasy_manager_pre-purge-backup.git`). `main` is pushed to `origin`. **Do not commit, push or change
remote settings unless the owner asks.** Commit trailer used in this repo: `Co-Authored-By: Claude Sonnet 5.5
<noreply@anthropic.com>`.
