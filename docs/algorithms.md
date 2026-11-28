# Algorithms

The game rules shared by every optimizer (verified against `optimizer.py`, `optimizer_prefix_suffix.py` and
`best_team_finder.py`):

- A roster has 10 players: 5 front-court and 5 back-court.
- Each day only the 5 best-scoring players **who play that day** count, with at most 3 from either court.
- Salary cap on the team; selling frees budget, buying consumes it, the wallet may not go negative.
- At most 2 players from the same NBA team.
- A substitution takes effect from a given day, so a week splits into segments played by different rosters.

The score of a roster over a gameweek is the sum of its daily lineup scores; `Form` is the blended player score
described in [architecture.md](architecture.md).

| Feature | Class | Technique | Objective |
|---|---|---|---|
| Best Team | `BestTeamFinder.find_best_team` | Knapsack DP per court, combined over budget splits; heuristic repair of the NBA-team cap | Max sum of `Form` under the cap |
| Bi-Weekly Team | `BestTeamFinder.find_best_biweekly_team` | MILP (`scipy.optimize.milp`), top-5 solutions, optional forced players and skipped days | Max two-week daily-lineup score |
| Weekly substitutions | `FantasyOptimizer.find_best_weekly_substitutions` | Enumerates 0-2 swaps with salary-sorted candidate lookup | Max one-week score |
| Bi-Weekly substitutions | `FantasyOptimizer.find_best_Biweekly_substitutions` | Week-1 candidates, then a week-2 search from each resulting roster | Max week 1 + week 2 |
| Any-day / late-week substitutions | `FantasyOptimizerPrefixSuffix` | Exact prefix/suffix-sum decomposition, shortlist and domination pruning | `w1 * week1 + w2 * week2` (late-week: `w1 * (partial week + next week) + w2 * week after`; the app calls it with w1=1, w2=0 although the UI text says 0.8/0.2) |
| Wildcard | `WildcardOptimizer.find_best_wildcard_teams` | Multi-strategy knapsack DP, constraint repair, perturbations, local search | `w1 * W1 + w2 * W2 + w3 * W3` over three gameweeks |

## Injured players (substitutions)

Players listed as injured are removed from the pool of possible targets. If such a player is on your own team, his
`Form` is set to 0 for every day, so the daily lineups no longer count him and the optimizer is free to move him out.
This is a soft preference, not a rule like *must trade*: a plan only removes him when that is a good use of the two
subs.

## Prefix/suffix decomposition (any-day substitutions)

With two substitutions on days `d1 < d2` the week splits into three segments, each played by a fixed roster
(T0, T1, T2). Prefix sums of T0 and T1 and suffix sums of T2 make each `(d1, d2)` pair an O(1) lookup instead of
a fresh 7-day simulation. The full derivation, pseudocode and complexity accounting are in
[`OPTIMIZER_ALGORITHM.md`](OPTIMIZER_ALGORITHM.md). The 10-20x speedup stated there is the author's earlier
measurement and has not been re-measured as part of this documentation pass.

## Wildcard

Candidate teams come from several knapsack runs with different scoring objectives (weighted, per-week, value for
price) plus random perturbations and random exclusion runs. Each candidate is repaired if it breaks the NBA-team
cap, the best ones are improved by hill-climbing swaps (`_local_search_improve_team`), and the final teams are
re-scored with the exact three-week schedule. It is a heuristic: it returns good, diverse teams, not a proof of
optimality.

## Reduced search (demo only)

When `FantasyService(reduced_search=True)`:

| Optimizer | Full app | Reduced |
|---|---|---|
| Bi-Weekly substitutions | week-1 candidates = max(4 * top_n, top_n + 10) | 2 candidates |
| Wildcard | 60 perturbations, 40 exclusion runs, local search on top 100 | 10 / 6 / top 10 |

Single runs on the demo data (Windows, native Python), not a benchmark suite: bi-weekly substitutions took 225 s
with the full search and 52 s with 3 week-1 candidates (the setting was then lowered to 2 and not re-timed);
wildcard took 182 s full and 23 s reduced. In the browser (Pyodide) the reduced runs took roughly 1-2 minutes
each (not timed precisely).
