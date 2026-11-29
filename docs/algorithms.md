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
| Weekly substitutions | `FantasyOptimizer.find_best_weekly_substitutions` | All 0-2 swaps over the whole pool, salary-sorted lookup, exact submodular bound pruning | Max one-week score |
| Bi-Weekly substitutions | `FantasyOptimizer.find_best_Biweekly_substitutions` | Any-day search in both weeks: the best 50 distinct week-1 rosters (subs from the chosen day on), each extended with an any-day week-2 search | `w1 * week1 + w2 * week2` (default 1 / 1) |
| Any-day / late-week substitutions | `FantasyOptimizerPrefixSuffix` | Exact prefix/suffix-sum decomposition, shortlist and domination pruning | `w1 * week1 + w2 * week2` (late-week: `w1 * (partial week + next week) + w2 * week after`); weights set in the dashboard (defaults any-day 1 / 0, late-week 0.8 / 0.2) |
| Wildcard | `WildcardOptimizer.find_best_wildcard_teams` | Multi-strategy knapsack DP, constraint repair, perturbations, local search | `w1 * W1 + w2 * W2 + w3 * W3` over three gameweeks |

## Injured players (substitutions)

Players listed as injured are removed from the pool of possible targets. If such a player is on your own team, his
`Form` is set to 0 for every day, so the daily lineups no longer count him and the optimizer is free to move him out.
This is a soft preference, not a rule like *must trade*: a plan only removes him when that is a good use of the two
subs.

## Exact bound pruning (weekly and bi-weekly substitutions)

For one set of sold players the remaining roster `R` is fixed, and every IN option (one player or a pair) that fits
the budget is a candidate. A day's lineup value (best 5, at most 3 per court) is the weighted rank function of a
laminar matroid, so it is submodular: adding `p2` after `p1` never gains more than adding `p2` alone. Hence
`score(R + p1 + p2) <= score(R) + gain(p1) + gain(p2)`. The single gains of the whole pool come from one numpy pass,
every affordable pair gets its bound in one vector operation, and only options whose bound beats the current
top-N threshold are evaluated exactly, in the original order. The result is identical to evaluating everything; on
the demo data fewer than 0.1% of the ~11 million swaps of a bi-weekly run are evaluated. Removing a starter lets the
best bench player step in (lineups keep every playing player per court).

Bi-weekly plans are still a heuristic in one respect: only the best 50 week-1 plans (by week-1 score) get a week-2
search. With 20 candidates a better plan was missed on the demo data; 50, 100 and 200 gave the same best plan.
Both weeks of a bi-weekly plan use the any-day search below (each sub on its own day, wallet checked after every
sub, max 2 per NBA team; week-1 subs only from the chosen substitution day on). Plans that reach the same roster are
collapsed, and equal scores prefer the final roster with more total form.

## Prefix/suffix decomposition (any-day substitutions)

With two substitutions on days `d1 < d2` the week splits into three segments, each played by a fixed roster
(T0, T1, T2). Prefix sums of T0 and T1 and suffix sums of T2 make each `(d1, d2)` pair an O(1) lookup instead of
a fresh 7-day simulation. The full derivation, pseudocode and complexity accounting are in
[`OPTIMIZER_ALGORITHM.md`](OPTIMIZER_ALGORITHM.md). The 10-20x speedup stated there is the author's earlier
measurement and has not been re-measured as part of this documentation pass.

Implementation details that keep it fast without changing results: feasibility and the daily scores of a new
roster are computed once per (out, in) choice and reused for all seven sub days; the week-2 baseline is cached per
roster (and only computed for the returned plans when `w2 = 0`); results go into a top-N heap whose tie order
matches a stable sort, instead of a list of ~500k dicts. When the score is `w1 * week1` (`w2 = 0`), double subs are
bound-pruned: for a sold pair, `score(R + a + b) <= R + gain(a) + gain(b)` per day (submodular); for a second sub on a
later day, `score(T1 - out2 + in2) <= T1 + gain_T1(in2)` (a lineup never improves by losing a player), which does
not depend on `out2`. Options whose bound cannot beat the current top-N threshold are skipped; the rest are
evaluated exactly in the original order, so results are identical (0.1 s instead of 8 s). Candidates are limited to a shortlist of 60 after
domination pruning; on the demo data the top 5 plans equal those of an exhaustive search over the whole pool
(5 scenarios checked), but that is not a proof.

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
| Bi-Weekly substitutions | week-1 candidates = max(50, 4 * top_n) | 2 candidates |
| Wildcard | 60 perturbations, 40 exclusion runs, local search on top 100 | 10 / 6 / top 10 |

Single runs on the demo data (Windows, native Python), not a benchmark suite: bi-weekly substitutions take about
2-3 s with the full search and any-day subs in both weeks (about 230 s with 20 candidates and one fixed sub day per
week before the November 2026 work);
wildcard took 182 s full and 23 s reduced. In the browser (Pyodide) the reduced runs took roughly 1-2 minutes
each (not timed precisely).
