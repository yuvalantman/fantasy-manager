# Fantasy Basketball Optimizer

Constrained optimization for a fantasy basketball league ("Fantasy 5" format): the best 10-player team, the best substitutions for an existing team, and a full wildcard rebuild, under salary, roster and NBA-team rules.

![Python](https://img.shields.io/badge/python-3.11-blue) ![Flask](https://img.shields.io/badge/flask-app-lightgrey) ![SciPy](https://img.shields.io/badge/scipy-MILP-blue)

**Live demo:** https://yuvalantman.github.io/fantasy-manager/ (runs in your browser on a frozen data snapshot, nothing to install)

## Overview

In this fantasy format a manager owns 10 players (5 front court, 5 back court). Each day only the 5 best-scoring players who actually play that day count, with at most 3 from either court. Players can be swapped during the week within a salary cap, and no more than 2 players may come from the same NBA team. Finding the best one or two swaps across days, or the best team for the next three weeks, is a combinatorial search with millions of raw candidates. This project implements dedicated optimizers for each decision and a dashboard to use them.

It is a personal project. Player and schedule data come from the NBA Fantasy website (see [Data](#data)).

## Features

Implemented and exercised in the dashboard:

| Tool | What it does |
|---|---|
| Best Team | Highest-scoring 5F + 5B team under a salary cap, with player and NBA-team exclusions |
| Bi-Weekly Team | Top 5 teams for a two-week schedule; forced players, excluded players/teams and skipped days |
| Substitutions | Best 0-2 swaps for your saved team: weekly, any-day, late-week and bi-weekly modes; untradable, must-trade and injured-pool players; substitution day |
| Wildcard | Best full teams over three weighted gameweeks, with include/exclude/injured lists |
| Weekly Schedule | Who plays on which day for your saved team, with daily totals |
| Add Player | Add or edit players missing from the scraped data |

Every player's score blends this season's form with last season's per-minute rate (default 100/0, i.e. this season only; a slider in the top bar blends in last season). The interface has light and dark themes and uses an Okabe-Ito based palette chosen for color-vision deficiency (not formally simulated); trades are marked with arrows and words, not color alone.

## Architecture

`services.py` holds all application logic and is shared by the Flask app and the in-browser demo. The optimizers are plain pandas/numpy/scipy modules.

```mermaid
flowchart LR
    UI[Dashboard] --> API{API.transport}
    API -->|fetch| F[app.py - Flask]
    API -->|Web Worker| P[Pyodide router]
    F --> S[services.py]
    P --> S
    S --> O[best_team_finder / optimizer /<br/>optimizer_prefix_suffix / wildcard]
    D[data_loader.py - Selenium] --> C[(data/)] --> S
```

Details: [docs/architecture.md](docs/architecture.md). Algorithms (objective, constraints, techniques): [docs/algorithms.md](docs/algorithms.md) and [docs/OPTIMIZER_ALGORITHM.md](docs/OPTIMIZER_ALGORITHM.md). The original long-form design notes are in [docs/technical-overview.md](docs/technical-overview.md).

## Technical approach

- **Best team:** knapsack dynamic programming per court, combined over budget splits, with a heuristic repair for the NBA-team cap.
- **Bi-weekly team:** mixed-integer linear program (`scipy.optimize.milp`).
- **Any-day substitutions:** the week is split into segments played by fixed rosters, so prefix/suffix sums replace repeated 7-day simulations; candidates are shortlisted and dominated ones pruned. Objective: `w1 * week1 + w2 * week2`.
- **Wildcard:** multi-strategy knapsack DP, constraint repair, randomized perturbations and hill-climbing local search; a heuristic that returns diverse good teams, not a proof of optimality.

## Results

No benchmark suite exists, so there are no formal accuracy or speed claims. Single timings on the demo data (Windows, native Python): the any-day substitution search finished in about 9 s and the weekly search in about 7-12 s. Wildcard took 182 s with the full search and about 23 s with the reduced search used in the demo; bi-weekly substitutions took 225 s full. See [docs/algorithms.md](docs/algorithms.md).

## Technology stack

- **Core:** Python, pandas, NumPy, SciPy
- **Web:** Flask, Flask-Session, waitress; vanilla JavaScript and CSS (no build step)
- **Data acquisition:** Selenium (headless Chrome), BeautifulSoup, lxml, html5lib
- **Browser demo:** Pyodide in a Web Worker, hosted on GitHub Pages
- **Testing:** pytest

## Repository structure

```
app.py                      Flask routes (thin layer over services.py)
services.py                 Application logic, shared by Flask and the browser demo
best_team_finder.py         Best team (DP) and bi-weekly team (MILP)
optimizer.py                Weekly and bi-weekly substitutions
optimizer_prefix_suffix.py  Any-day and late-week substitutions
wildcard.py                 Wildcard optimizer
data_loader.py              Selenium scraper and cache
templates/                  Dashboard (HTML) and static CSS/JS
data/                       Scraped and historical data
demo/                       Frozen data, local demo runner, browser-demo sources and build script
docs/                       Documentation (incl. PROJECT_GUIDE.md, OPTIMIZER_ALGORITHM.md), plus the generated GitHub Pages site (index.html, js/, py/, static/)
tests/                      Smoke and invariant tests (run on the demo data)
archive/                    Legacy data, scratch files and the old CLI; not used by the app
```

`data/` holds only the files the full app reads or writes (scraped player table, schedule cache, last season's table, hand-added players). `demo/data/` is a small frozen snapshot that the demo, the browser demo and the tests use, so they never depend on `data/` or the network. `archive/` keeps unused legacy data, scratch files and the old CLI (`main.py`). `research/injury-prediction/` is a local-only, git-ignored folder for an unrelated early injury-prediction experiment (its notebooks and data are not in the repository).

## Getting started

**Demo, no scraping or Chrome needed** (frozen data, never writes to `data/`):

```bash
pip install -r demo/requirements.txt
python demo/run_demo.py        # http://localhost:5000
```

In the dashboard press **Sample** in the My Team panel, then **Save Team**.

**Full app** (scrapes current data with Selenium, requires Chrome and a matching chromedriver when the 6-hour cache is stale):

```bash
pip install -r requirements.txt
python app.py
```

Optional environment variables (the app has working defaults; there is no `.env` loader, set them in your shell, e.g. `$env:PORT=5001` in PowerShell):

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `5000` | Port of `python app.py` and `python demo/run_demo.py` |
| `SECRET_KEY` | dev-only value | Signs Flask sessions; set a long random value if the app is ever exposed beyond localhost |
| `DEMO_MODE` | unset | `1` runs on the frozen data in `demo/data` with no scraping (`demo/run_demo.py` sets it for you) |

**Tests** (about 30 seconds, no network):

```bash
pip install pytest
python -m pytest
```

Regenerate the GitHub Pages site after changing the UI, `services.py` or an optimizer, then commit `docs/`:

```bash
python demo/build_docs.py
```

## Data

Player statistics and schedules are scraped from the NBA Fantasy website; `demo/data/` is a frozen snapshot used by the demo and tests. Check the source's terms before redistributing the data.

## Limitations

- `BestTeamFinder.find_best_team` can return 9 players when its heuristic repair of the NBA-team cap finds no replacement (marked `xfail` in the tests).
- The scraper depends on the provider's generated CSS class names and will break when the site changes.
- In the browser demo, Wildcard and bi-weekly substitutions use a narrower search and take 1-2 minutes.
- No continuous integration yet.

## License

No license file is present. All rights are reserved by default until one is added.
