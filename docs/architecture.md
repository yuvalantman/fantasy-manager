# Architecture

The application is a small Flask service in front of four optimizers. All application logic lives in
[`services.py`](../services.py), which has no web-framework dependency. That is what lets the same code run
in three places:

| Runtime | Entry point | Data | Notes |
|---|---|---|---|
| Full app | `python app.py` | Live scrape (Selenium) cached in `data/` | Writes hand-added players to `data/added_players.csv` |
| Local demo | `python demo/run_demo.py` | Frozen snapshot in `demo/data/` | `DEMO_MODE=1`, no scraping, nothing written to disk |
| Browser demo (GitHub Pages) | `docs/index.html` | Same frozen snapshot | Same Python, run by Pyodide in a Web Worker |

```mermaid
flowchart LR
    subgraph Data
        S[NBA Fantasy site] -->|Selenium + BeautifulSoup| DL[data_loader.py]
        DL --> C[(data/*.csv, schedule_cache.json)]
        F[(demo/data snapshot)]
    end

    UI[Dashboard<br/>templates/ + static/js] -->|API.transport| T{transport}
    T -->|fetch| A[app.py<br/>Flask routes]
    T -->|postMessage| W[Pyodide worker<br/>demo/web/router.py]
    A --> SV[services.py<br/>FantasyService]
    W --> SV
    C --> SV
    F --> SV

    SV --> BT[best_team_finder.py<br/>knapsack DP + MILP]
    SV --> WK[optimizer.py<br/>weekly / bi-weekly subs]
    SV --> PS[optimizer_prefix_suffix.py<br/>any-day / late-week subs]
    SV --> WC[wildcard.py<br/>DP + local search]
```

## Components

**Dashboard (`templates/index.html`, `templates/static/`).** Vanilla JS, no build step. `api.js` is the only place
that talks to the backend: by default it uses `fetch`, and the browser demo replaces `API.transport` with a call
into the Pyodide worker. `ui.js` holds shared helpers (autocomplete, chip pickers, dialogs, loaders) and `app.js`
wires the six sections (Best Team, Bi-Weekly Team, Substitutions, Wildcard, Weekly Schedule, Add Player).

**`app.py`.** One thin route per `services.FantasyService` method. Per-user state (saved team, selected weeks,
score weights) lives in a server-side Flask-Session; in the browser demo it is a plain dict in the worker.

**`services.py`.** Request handling and validation: player pool merging (scraped + hand-added players),
the score blend, and one method per endpoint (`compute_result`, `compute_wildcard`, `set_user_team`, ...).
`reduced_search=True` narrows the search of the two slowest optimizers (see below).

**Optimizers.** See [algorithms.md](algorithms.md).

**`data_loader.py`.** Headless-Chrome scraper for player stats and the gameweek schedule, with a 6-hour cache
(`teams_scrape_timestamp.json`, `schedule_cache.json`). It is imported only in the full app.

## Score used by every feature

Each player's score is a blend, computed in `FantasyService.apply_score_blend`:

```
score = w_form * Form  +  w_last * (last-season TP / MP * 32)
```

The default is 1.0 / 0.0 (this season's Form only); the top-bar slider changes it per session, from 100/0 to 0/100. Players without last-season data (or with fewer than
100 minutes) use `Form` alone.

## Browser demo

`python demo/build_docs.py` copies `templates/` (rendered with Jinja), the Python modules and the demo data into
`docs/`. At runtime the worker loads Pyodide, installs numpy / pandas / scipy, writes the Python files into its
virtual file system, and routes UI calls to `demo/web/router.py`. `ProcessPoolExecutor` is aliased to a thread
pool there because Pyodide has no `_multiprocessing`; the optimizers only import it.

## Known limitations

- `BestTeamFinder.find_best_team` repairs the "max 2 per NBA team" rule heuristically and can return 9 players
  when no replacement fits (covered by an `xfail` test in `tests/test_optimizers_smoke.py`).
- Scraper selectors target the provider's generated CSS class names and will break when the site changes.
- In the demo, Wildcard and Bi-Weekly substitutions use a narrower search than the full app.
