# Fantasy Basketball Manager & Optimizer

A full-stack web application that automates decision-making for a fantasy basketball league (Euroleague/NBA-style "Fantasy 5" format). It scrapes live player and schedule data, models the game's scoring and budget rules, and runs custom combinatorial-optimization algorithms to tell the user the mathematically best transfers, substitutions, and full-team builds to make each gameweek — under real constraints like salary cap, NBA-team caps, and position quotas.

This document is written to explain what was built, why, and how, at both a system and algorithmic level, so it can be turned into a technical narrative (e.g. for an interview pitch).

---

## Try it

**Live demo (nothing to install):** https://yuvalantman.github.io/fantasy-manager/

It runs the *real* Python optimizers (pandas / numpy / scipy) inside your browser using [Pyodide](https://pyodide.org) on a frozen snapshot of the data. Nothing is uploaded, no server is involved. The first load downloads the Python runtime (~10-30 s), later visits are cached. Click **Sample** in the *My Team* panel, then **Save Team**, and every tool works.

> To keep the browser demo responsive, the two slowest optimizers (*Wildcard* and *Bi-Weekly substitutions*) use a narrower search than the full app, so their top results can differ slightly from the full version.

**Run the demo locally** (same frozen data, no scraping, no Chrome needed, never writes to `data/`):

```bash
pip install -r demo/requirements.txt
python demo/run_demo.py          # opens http://localhost:5000
```

**Run the full app** (scrapes fresh data with Selenium, needs Chrome):

```bash
pip install -r requirements.txt
python app.py
```

**Project layout:** `services.py` holds all the application logic and is shared by `app.py` (Flask) and the in-browser demo; `templates/` + `templates/static/` is the dashboard UI; `docs/` is the GitHub Pages build of the demo (regenerate with `python demo/build_docs.py`).

---

## 1. The Problem Being Solved

In this fantasy format:

- A manager owns a roster of **10 players** (mix of "front" positions: F/G/C, and "back" positions).
- Each day, only the **top 5 scoring players who are actually playing that day** count toward the score, with a **max of 3 players from either position group** in that lineup.
- Managers can **substitute players mid-week** (sell one, buy another) subject to:
  - A **salary cap / budget** (sell price frees budget, buy price consumes it, budget can't go negative),
  - A **max of 2 players from the same NBA team**,
  - Position-for-position swap legality,
  - A substitution takes effect starting a specific day, so a week can be split into "before" and "after" segments.
- There's also a periodic **"Wildcard"**: a full roster rebuild with no history constraint, just budget + team + position rules.

Manually reasoning about which 1 or 2 transfers (across which days, from thousands of candidate players) maximizes points over the current and next gameweek is intractable by hand — this is a **combinatorial search problem** with millions of raw possibilities, and the project's core contribution is making that search fast enough to run interactively in a browser.

---

## 2. What Was Built

A **Flask web application** with:

1. **Automated data acquisition** — Selenium + BeautifulSoup scrapers that pull live player stats (form, price, position, NBA team) and the multi-week game schedule from the fantasy provider's website, with JSON-based caching (schedule cache refreshed every N hours instead of re-scraped every request).
2. **A rules engine** modeling the game's daily lineup selection, salary cap, and team-count constraints in pure Python/NumPy/pandas.
3. **Multiple custom optimizers**, each targeting a different decision the user needs to make:
   - `BestTeamFinder` — construct a full 10-player team from scratch under budget/position/team constraints.
   - `FantasyOptimizer` / `FantasyOptimizerPrefixSuffix` — given an existing team, find the best 0, 1, or 2 substitutions across the week (the hardest part; see Section 4).
   - `WildcardOptimizer` — full-team optimization for wildcard periods, using dynamic programming (knapsack) plus local search and randomized "strategy" perturbations to escape local optima and produce a diverse shortlist of near-optimal teams.
4. **A browser front end** (`templates/index.html`, ~1,900 lines of HTML/CSS/JS) where the user enters their current team (with autocomplete), selects the gameweek, and gets back ranked substitution/team suggestions with explanations (points gained, cost, days affected).
5. **Session-based state** (Flask-Session, filesystem-backed) so a user's current roster and selected week persist across requests without needing a database or login system.

### Tech stack
- **Backend:** Python, Flask, Flask-Session
- **Data/compute:** pandas, NumPy (vectorized scoring), Numba (available for JIT-accelerated hot loops)
- **Scraping:** Selenium (headless Chrome) + BeautifulSoup + lxml/html5lib for parsing HTML tables
- **Frontend:** server-rendered HTML template + vanilla JS/CSS for interactivity (autocomplete, dynamic forms, results display)
- **Deployment-ready:** `gunicorn`/`waitress` included as WSGI servers

---

## 3. High-Level Architecture

```
                         ┌─────────────────────────────┐
                         │   Fantasy Provider Website   │
                         │ (player stats + gameweek     │
                         │  schedule, rendered HTML)    │
                         └───────────────┬──────────────┘
                                         │ headless Selenium + BeautifulSoup
                                         ▼
                         ┌─────────────────────────────┐
                         │        data_loader.py         │
                         │  - scrape_table()              │
                         │  - scrape_single_gameweek()     │
                         │  - schedule cache (JSON, TTL)   │
                         └───────────────┬──────────────┘
                                         │ pandas DataFrame + cached JSON
                                         ▼
┌───────────────┐        ┌─────────────────────────────┐        ┌────────────────────┐
│ Browser (UI)  │◄──────►│           app.py (Flask)       │◄─────►│  Flask-Session      │
│ index.html    │  JSON  │  routes: /set_user_team,       │        │ (per-user roster,   │
│ autocomplete, │        │  /compute_result,               │        │  selected weeks)    │
│ results view  │        │  /compute_wildcard,             │        └────────────────────┘
└───────────────┘        │  /print_weekly_schedule         │
                          └───────────────┬───────────────┘
                                          │ delegates optimization work
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
        ┌────────────────────┐ ┌───────────────────────┐ ┌────────────────────┐
        │  BestTeamFinder      │ │ FantasyOptimizer       │ │ WildcardOptimizer    │
        │  (fresh team build,  │ │ PrefixSuffix            │ │ (full rebuild via    │
        │   knapsack-style)     │ │ (best 0/1/2 subs via    │ │  knapsack DP + local │
        └────────────────────┘ │  prefix/suffix sums)    │ │  search + randomized  │
                                └───────────────────────┘ │  scoring strategies)  │
                                                            └────────────────────┘
```

**Request flow example (the main use case):**
1. User types their team into the UI → autocompleted against the scraped player list (`/autocomplete`).
2. `/set_user_team` stores the roster in the server-side session.
3. `/set_week` picks the current + next gameweek (drives the two-week lookahead weighting).
4. `/compute_result` runs `FantasyOptimizerPrefixSuffix` against the session's team + cached schedule + player forms, returns ranked substitution plans as JSON.
5. Front end renders the top plans (players in/out, day of substitution, projected score gain, salary impact).

---

## 4. The Core Algorithmic Contribution: Prefix/Suffix Substitution Optimizer

This is the most technically interesting part of the project (documented in detail in [`OPTIMIZER_ALGORITHM.md`](OPTIMIZER_ALGORITHM.md)).

### The naive search space
For a 10-player team with ~25–50 viable candidate players per position over a 7-day week:

| Scenario | Approx. count |
|---|---|
| 0 subs | 1 |
| 1 sub (any player, any day) | ~3,500 |
| 2 subs, same day | ~385,000 |
| 2 subs, different days | **~5,250,000** |

The expensive part isn't just enumerating combinations — for *each* candidate scenario, you must simulate a full 7-day week: pick the top-5-scoring, position-capped lineup for each day and sum it. Naively, that's millions of scenarios × 7 day-simulations each — far too slow for an interactive web request.

### The insight: decompose the week into segments
For a two-substitution scenario where sub #1 happens on `day1` and sub #2 on `day2` (`day1 < day2`), the week splits into exactly 3 contiguous segments, each scored by a *different, fixed* team:
- Days `1..day1-1` → original team (T0)
- Days `day1..day2-1` → team after sub 1 (T1)
- Days `day2..7` → team after sub 2 (T2)

### The optimization: prefix and suffix sums
Instead of recomputing each segment's score per `(day1, day2)` pair (21 pairs per candidate combo), the algorithm:
1. Computes **T0's prefix sums** once (`prefix[k]` = cumulative score through day `k`).
2. For each candidate first substitution, builds **T1's prefix sums** once.
3. For each candidate second substitution, builds **T2's suffix sums** once, and computes T2's full week-2 score once (not once per day pair).
4. Then evaluates all 21 `(day1, day2)` combinations using **O(1) array lookups** instead of resimulating the week:
   ```
   segment1 = T0_prefix[day1 - 1]
   segment2 = T1_prefix[day2 - 1] - T1_prefix[day1 - 1]
   segment3 = T2_suffix[day2]
   ```

This collapses the per-combination cost from **21 × 7 = 147 daily-lineup computations** down to roughly **14** (7 for T1 + 7 for T2), turning an O(D²) inner loop into O(D) with O(1) lookups replacing repeated O(D) resimulation — reported as a **~10–20x speedup** on the dominant (different-day double-substitution) branch of the search.

Additional pruning layered on top:
- **Candidate filtering** by form threshold and position compatibility before entering the combinatorial loop.
- **Domination pruning** — discard candidates strictly worse (lower score, higher price) than another available candidate.
- **Shortlist capping** per position to bound the candidate pool size.
- **Two-week weighted scoring** (`w1 × week1_score + w2 × week2_score`) so suggestions balance immediate gains against next-week value, not just a greedy single-week view.

### The Wildcard optimizer (full rebuild)
For full-team rebuilds, brute force over all valid 10-player combinations is infeasible, so `WildcardOptimizer` uses:
- A **knapsack-style dynamic program** (`_knapsack_dp_with_team_constraint`) to build near-optimal position groups under the budget/NBA-team constraints.
- **Repair/backtracking** steps to fix constraint violations found after DP construction (e.g. too many players from one NBA team).
- **Multiple scoring strategies** run in parallel (pure week-1 focus, pure week-2/3 focus, value-per-price, randomized/perturbed variants of each) to generate a *diverse* set of candidate teams rather than a single greedy answer — because "best" is subjective across risk/timing tradeoffs.
- **Local search** (`_local_search_improve_team`, `_local_search_batch`) as a post-DP refinement pass, swapping individual players to climb out of DP's discretization artifacts.

---

## 5. Data Layer

`data_loader.py` handles all external data acquisition:
- **Headless Chrome via Selenium** (`setup_driver`) navigates the fantasy provider's site, applies view filters, and paginates through player tables (`scrape_table`).
- **BeautifulSoup/lxml/html5lib** parse the resulting HTML into pandas DataFrames.
- **Gameweek schedule scraping** (`scrape_single_gameweek`, `scrape_and_save_weeks`) walks the provider's calendar UI (next/previous navigation) to extract which NBA teams play on which day of each gameweek — this schedule is what determines which players are even eligible to score on a given day.
- **Caching layer**: schedule data is serialized to `data/schedule_cache.json` with a timestamp; `is_schedule_cache_valid` avoids re-scraping (and the associated Selenium/browser overhead) unless the cache is stale (default 6-hour TTL), matched by `get_or_update_schedule` at app startup.
- Player pricing/form data is loaded from a periodically-updated CSV snapshot (`data/top_update_players_2026.csv`) rather than scraped on every request, since it's read far more often than it changes.

---

## 6. Application Layer (`app.py`)

Flask routes tie the optimizers to the UI:

| Route | Purpose |
|---|---|
| `/` | Serves the main UI |
| `/autocomplete` | Player-name search-as-you-type against the loaded player DataFrame |
| `/set_user_team` | Persists the user's current 10-player roster to the session |
| `/set_week` | Selects current/next gameweek, drives schedule lookups |
| `/get_available_weeks` | Lists which gameweeks have schedule data available |
| `/compute_result` | Runs the prefix/suffix substitution optimizer and returns ranked plans |
| `/compute_wildcard` | Runs the wildcard full-team optimizer |
| `/print_weekly_schedule` | Returns the per-day schedule (which teams play) for display |

State is kept server-side in **Flask-Session** (filesystem-backed, not client cookies) so the roster and computed intermediate DataFrames don't need to round-trip through the browser on every request, and NaN values from pandas are sanitized (`replace_nan_with_none`) before JSON serialization since JSON has no native NaN representation.

---

## 7. Development Process (as reflected in the codebase)

1. **Prototyping in notebooks** (`model_creation.ipynb`, `injury_table.ipynb`, `form_pipe.ipynb`) — early exploration of scoring models, injury data, and the data pipeline before productionizing into `.py` modules.
2. **First working optimizer** (`optimizer.py`, later `unused_optimizer.txt` as it was superseded) — a straightforward/brute-force substitution search to validate correctness of the scoring rules.
3. **Performance rewrite** (`optimizer_prefix_suffix.py`) — once correctness was established, the substitution search was rewritten around the prefix/suffix-sum decomposition described above to make it fast enough for interactive use, with the reasoning formally written up in `OPTIMIZER_ALGORITHM.md`.
4. **Wildcard/full-team mode** (`wildcard.py`) — a separate, more complex optimizer added for the periodic full-roster-rebuild case, using knapsack DP + local search + multi-strategy candidate generation to give the user options rather than one "optimal" answer that may not match their risk preference.
5. **Web UI + session/state wiring** (`app.py`, `templates/index.html`) — exposing the optimizers behind a Flask API with autocomplete, week selection, and results rendering, backed by server-side sessions.
6. **Automated data layer** (`data_loader.py`) — replacing manual CSV updates with Selenium-based scraping and a TTL cache for the schedule, so the app stays current without manual intervention.
7. **Iterative tuning** — ongoing adjustments visible in `app.py` (commented-out manual data overrides, temporary form adjustments) reflecting real usage: patching data gaps/edge cases (e.g., a player missing from the scraped dataset) directly against a live fantasy league during the season.

---

## 8. Why This Is Interesting Technically

- It's a **real combinatorial optimization problem** (not a toy) with a naive search space in the millions, solved with a **custom algorithmic technique** (prefix/suffix segment decomposition) rather than a generic solver — designed, analyzed (with explicit complexity/speedup accounting), and documented.
- It combines **multiple optimization paradigms** appropriately: exact prefix/suffix decomposition for the substitution problem (where the structure allows an exact O(1)-lookup trick), and dynamic programming + local search + randomized multi-strategy sampling for the full-team-build problem (where exact DP alone gets stuck in constraint-repair issues and doesn't capture "good but different" alternatives).
- It's a **full-stack, end-to-end system**: live web scraping → data modeling → constrained optimization → interactive web UI, built and used against a real, live fantasy league (not a synthetic benchmark).
- Performance work was **measured and reasoned about explicitly** (documented complexity tables, before/after computation counts), not just "made it faster and moved on."
