import pandas as pd
import itertools
from itertools import combinations
import heapq
import copy
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import time
from multiprocessing import Pool
import logging
import bisect
import numpy as np

# Margin for float noise when comparing an upper bound with the heap threshold (forms have one decimal).
_UB_EPS = 1e-6


def _court_key(pos_a, pos_b=None):
    if pos_b is None:
        return "F" if pos_a == "front" else "B"
    pos_tuple = tuple(sorted([pos_a, pos_b]))
    return "FF" if pos_tuple == ("front", "front") else "BB" if pos_tuple == ("back", "back") else "FB"


class InOptions:
    """Every IN option (single players and pairs) of a pool, grouped by court key and sorted by price.

    Same order as the original list-of-dicts build (itertools.combinations over the pool rows, then a stable
    sort by total salary), but pairs are stored as numpy index arrays instead of 40k+ dict pairs.
    """

    def __init__(self, pool_matrix):
        rows = list(pool_matrix.itertuples(index=False))
        self.dicts = [r._asdict() for r in rows]
        n = len(rows)
        self.n = n
        salary = np.array([float(r.Salary) for r in rows], dtype=float)
        is_front = np.array([r.Pos == "front" for r in rows], dtype=bool)
        self.is_front = is_front
        self.forms = np.array([[float(getattr(r, f"Day{d}")) for d in range(1, 8)] for r in rows],
                              dtype=float).reshape(n, 7)
        self.idx = {}      # key -> int array (singles) or (I, J) arrays (pairs), sorted by salary
        self.salary = {}   # key -> sorted python list of salaries (for bisect, identical to the original)
        for key, mask in (("F", is_front), ("B", ~is_front)):
            ids = np.flatnonzero(mask)
            order = np.argsort(salary[ids], kind="stable")
            self.idx[key] = ids[order]
            self.salary[key] = salary[ids][order].tolist()
        I, J = np.triu_indices(n, 1)            # same order as itertools.combinations
        pair_sal = salary[I] + salary[J]
        fi, fj = is_front[I], is_front[J]
        for key, mask in (("FF", fi & fj), ("BB", ~fi & ~fj), ("FB", fi != fj)):
            ids = np.flatnonzero(mask)
            order = np.argsort(pair_sal[ids], kind="stable")
            ids = ids[order]
            self.idx[key] = (I[ids], J[ids])
            self.salary[key] = pair_sal[ids].tolist()

    def single_gains(self, removed_lineup, day_range):
        """Exact weekly gain of adding each pool player alone to `removed_lineup` (summed over day_range).

        Per day the lineup value is the weighted rank of a laminar matroid (<=3 front, <=3 back, <=5 total), which
        is submodular, so gain(p1) + gain(p2) is an upper bound on the gain of adding the pair {p1, p2}.
        """
        gains = np.zeros(self.n)
        for day in day_range:
            f = self.forms[:, day - 1]
            if not f.any():
                continue
            data = removed_lineup[day]
            fr = sorted((p[0] for p in data["front"]), reverse=True)[:3]
            bk = sorted((p[0] for p in data["back"]), reverse=True)[:3]
            fr = np.array(fr + [0.0] * (3 - len(fr)))
            bk = np.array(bk + [0.0] * (3 - len(bk)))
            base = data["form_total"]
            own = np.where(self.is_front[:, None], fr[None, :], bk[None, :])
            oth = np.where(self.is_front[:, None], bk[None, :], fr[None, :])
            top_own = np.sort(np.concatenate([f[:, None], own], axis=1), axis=1)[:, 1:]
            top5 = np.sort(np.concatenate([top_own, oth], axis=1), axis=1)[:, 1:].sum(axis=1)
            gains += np.where(f > 0, top5 - base, 0.0)
        return gains

    def candidates(self, key, max_salary, gains, base_form, threshold):
        """IN options of `key` that fit `max_salary` and whose upper bound can beat `threshold`, in original order."""
        cut = bisect.bisect_right(self.salary[key], max_salary)
        if cut == 0:
            return []
        if len(key) == 1:
            ids = self.idx[key][:cut]
            ub = base_form + gains[ids]
            keep = np.flatnonzero(ub > threshold - _UB_EPS)
            return [(self.dicts[ids[k]], self.salary[key][k]) for k in keep]
        I, J = self.idx[key]
        I, J = I[:cut], J[:cut]
        ub = base_form + gains[I] + gains[J]
        keep = np.flatnonzero(ub > threshold - _UB_EPS)
        return [([self.dicts[I[k]], self.dicts[J[k]]], self.salary[key][k]) for k in keep]

    def count(self, key, max_salary):
        return bisect.bisect_right(self.salary[key], max_salary)

class FantasyOptimizer:
    def __init__(self, my_team, best_filter_path, schedule_week1: dict, schedule_week2: dict | None = None,
                 pool_matrices=None):
        """Initialize and load all required data.

        pool_matrices: optional (week1, week2) pool matrices already built for the same pool and schedules
        (the bi-weekly search passes its own so each week-2 optimizer does not rebuild them).
        """
        if isinstance(my_team, str):  # If given a file path, read the file
            self.my_team = pd.read_csv(my_team)
        else:  # If given a DataFrame, use it directly
            self.my_team = my_team.copy()

        self.best_filter = best_filter_path.copy()
        self.schedule_second = schedule_week2.copy()
        self.schedule = schedule_week1.copy()
        # Standardize position names (to avoid issues with capitalization)
        self.my_team["Pos"] = self.my_team["Pos"].str.lower()
        self.best_filter["Pos"] = self.best_filter["Pos"].str.lower()
        self.playing_teams_dict = {
            day: schedule_week1.get(day, [])
            for day in range(1, 8)
        }

        self.playing_teams_second_dict = (
            {day: schedule_week2.get(day, []) for day in range(1, 8)}
            if schedule_week2 is not None
            else {}
        )
        
        self.playing_players_dict = {
            day : self.best_filter[self.best_filter["team"].isin(self.playing_teams_dict[day])]["Player"].tolist()
            for day in range(1,8)
        }
        # second week
        self.playing_players_second_dict = {
            day: self.best_filter[self.best_filter["team"].isin(self.playing_teams_second_dict.get(day, []))]["Player"].tolist()
            for day in range(1, 8)
        } if self.playing_teams_second_dict else {}

        self.playing_players_lookup = {
            (player, day): True
            for day, players in self.playing_players_dict.items()
            for player in players
        }

        self.playing_players_second_lookup = {
            (player, day): True
            for day, players in self.playing_players_second_dict.items()
            for player in players
        }

        self.form_lookup = {
            (p, t): f for p, t, f in zip(self.best_filter["Player"], self.best_filter["team"], self.best_filter["Form"])
        }
        self.best_filter_front = self.best_filter[self.best_filter["Pos"] == "front"]
        self.best_filter_back = self.best_filter[self.best_filter["Pos"] == "back"]

        if pool_matrices is not None:
            self.pool_matrix_week1, self.pool_matrix_week2 = pool_matrices
            return

        # 🔧 Build pool matrices on copies that already have 'Salary'
        bf_for_pool = self.best_filter.copy()
        if "$" in bf_for_pool.columns and "Salary" not in bf_for_pool.columns:
            bf_for_pool = bf_for_pool.rename(columns={"$": "Salary"})
        bf_for_pool["Salary"] = bf_for_pool["Salary"].astype(float)

        self.pool_matrix_week1 = self.build_player_day_matrix(bf_for_pool)

        if schedule_week2 is not None:
            bf_for_pool2 = bf_for_pool.copy()
            self.pool_matrix_week2 = self.build_player_day_matrix_second(bf_for_pool2)
        else:
            self.pool_matrix_week2 = None

    
    def build_player_day_matrix(self, df=None):
        """
        Adds columns Day1–Day7 to the given DataFrame (default: full pool),
        where each column represents the player's form if they're playing that day.
        """
        if df is None:
            df = self.best_filter.copy()

        df["Form"] = df["Form"].astype(float)
        df["Pos"] = df["Pos"].str.lower()

        for day in range(1, 8):
            playing_teams = self.playing_teams_dict.get(day, [])
            df[f"Day{day}"] = np.where(df["team"].isin(playing_teams), df["Form"], 0.0)
        print("✅ Player-day matrix built with Day1–Day7 columns.")
        return df
    
    def build_day_lineup(self, team_matrix):
        day_lineup = {}

        for day in range(1, 8):
            day_col = f"Day{day}"
            lineup = {
                "players": set(),
                "form_total": 0.0,
                "front": [],
                "back": [],
                "total": []
            }
            df_day = team_matrix[team_matrix[day_col] > 0.0]
            for form, player, pos in zip(df_day[day_col].tolist(), df_day["Player"].tolist(), df_day["Pos"].tolist()):
                entry = (form, player, pos)
                lineup[pos].append(entry)
                lineup["total"].append(entry)
                lineup["players"].add(player)

            top_front = heapq.nlargest(3, lineup["front"], key=lambda x: x[0])
            top_back = heapq.nlargest(3, lineup["back"], key=lambda x: x[0])
            top_all = heapq.nlargest(5, top_front + top_back, key=lambda x: x[0])

            # Keep every playing player per court (not only the starters) so a removal can promote a bench player.
            lineup["all_front"] = lineup["front"]
            lineup["all_back"] = lineup["back"]
            lineup["front"] = [p for p in top_all if p[2] == "front"]
            lineup["back"] = [p for p in top_all if p[2] == "back"]
            lineup["total"] = top_all
            lineup["form_total"] = sum(p[0] for p in top_all)
            day_lineup[day] = lineup

        print("✅ Initial daily lineups built.")
        return day_lineup
    
    def update_day_lineup_remove(self, day_lineup, player_row):
        name = player_row["Player"]
        pos = player_row["Pos"]
        #print(f"🔻 Removing {name} from lineup")
        for day in range(1, 8):
            day_col = f"Day{day}"
            form = player_row[day_col]
            if form == 0:
                continue

            day_data = day_lineup[day]
            if name not in day_data["players"]:
                continue

            
            day_data["players"].remove(name)
            day_data[pos] = [p for p in day_data[pos] if p[1] != name]
            day_data["total"] = [p for p in day_data["total"] if p[1] != name]
            if "all_front" in day_data:
                # Re-pick from everyone still playing that day, so the best bench player steps in.
                day_data["all_" + pos] = [p for p in day_data["all_" + pos] if p[1] != name]
                cand_front, cand_back = day_data["all_front"], day_data["all_back"]
            else:
                cand_front, cand_back = day_data["front"], day_data["back"]

            top_front = heapq.nlargest(3, cand_front, key=lambda x: x[0])
            top_back = heapq.nlargest(3, cand_back, key=lambda x: x[0])
            top_all = heapq.nlargest(5, top_front + top_back, key=lambda x: x[0])

            day_data["front"] = [p for p in top_all if p[2] == "front"]
            day_data["back"] = [p for p in top_all if p[2] == "back"]
            day_data["total"] = top_all
            day_data["form_total"] = sum(p[0] for p in top_all)
    
    def update_day_lineup_add(self, day_lineup, player_row):
        name = player_row["Player"]
        pos = player_row["Pos"]
        #print(f"🔺 Adding {name} to lineup")
        for day in range(1, 8):
            day_col = f"Day{day}"
            form = player_row[day_col]
            if form == 0:
                continue

            day_data = day_lineup[day]
            # Add the new player to the existing pool
            updated_front = day_data["front"] + [(form, name, pos)] if pos == "front" else day_data["front"]
            updated_back = day_data["back"] + [(form, name, pos)] if pos == "back" else day_data["back"]

            # Get top 3 from each
            top_front = heapq.nlargest(3, updated_front, key=lambda x: x[0])
            top_back = heapq.nlargest(3, updated_back, key=lambda x: x[0])

            # From the top 3 front and back, get top 5 overall
            top_all = heapq.nlargest(5, top_front + top_back, key=lambda x: x[0])

            day_data["players"].add(name)
            if "all_" + pos in day_data:
                day_data["all_" + pos] = day_data["all_" + pos] + [(form, name, pos)]
            day_data["front"] = [p for p in top_all if p[2] == "front"]
            day_data["back"] = [p for p in top_all if p[2] == "back"]
            day_data["total"] = top_all
            day_data["form_total"] = sum(p[0] for p in top_all)
            
        return day_lineup
    
    def clone_lineup(self, lineup):
        cloned = {}
        for day, data in lineup.items():
            c = {
                "players": set(data["players"]),
                "form_total": data["form_total"],
                "front": list(data["front"]),
                "back": list(data["back"]),
                "total": list(data["total"])
            }
            if "all_front" in data:
                c["all_front"] = list(data["all_front"])
                c["all_back"] = list(data["all_back"])
            cloned[day] = c
        return cloned
    
    def evaluate_swap_fast(self, in_players, base_lineup, day_range=None):
        """
        Evaluate swap and return total form.
        If day_range is provided, only sum those days. Otherwise sum all days (1-7).
        """
        if day_range is None:
            day_range = range(1, 8)
        
        team_lineup = self.clone_lineup(base_lineup)
        # Only add in_players now — out_players are assumed already removed
        for row in in_players:
            day_lineup = self.update_day_lineup_add(team_lineup, row)

        total_form = sum(day_lineup[day]["form_total"] for day in day_range)
        #print(f"📊 Weekly form after swap: {total_form:.2f}")
        return total_form

    def calculate_split_form(self, new_team_df, old_team_df, sub_day):
        """
        Calculate weekly form split by substitution day.
        Returns: (total_form_with_split, old_team_form, new_team_form)
        where total_form_with_split = form_before_sub_day + form_from_sub_day_onwards
        """
        if sub_day is None or sub_day <= 1:
            # No split, use new team for full week
            new_team_matrix = self.build_player_day_matrix(new_team_df.copy())
            day_lineups = self.build_day_lineup(new_team_matrix)
            new_form = sum(day_lineups[day]["form_total"] for day in range(1, 8))
            return round(new_form, 2), 0, round(new_form, 2)
        
        # Build lineups for both teams
        old_team_matrix = self.build_player_day_matrix(old_team_df.copy())
        new_team_matrix = self.build_player_day_matrix(new_team_df.copy())
        
        old_day_lineups = self.build_day_lineup(old_team_matrix)
        new_day_lineups = self.build_day_lineup(new_team_matrix)
        
        # Calculate form before sub_day using old team
        old_form = sum(old_day_lineups[day]["form_total"] for day in range(1, sub_day))
        
        # Calculate form from sub_day onwards using new team
        new_form = sum(new_day_lineups[day]["form_total"] for day in range(sub_day, 8))
        
        # Total split form
        total_split_form = old_form + new_form
        
        return round(total_split_form, 2), round(old_form, 2), round(new_form, 2)

    def print_weekly_form(self, team_df=None, old_team=None, sub_day=None):
        if team_df is None:
            team_df = self.my_team  # Default to current team if not provided

        # Default sub_day to 1 if not provided (no split)
        if sub_day is None:
            sub_day = 1

        # Create player-day matrix (adds Day1 to Day7 columns)
        team_matrix = self.build_player_day_matrix(team_df)
        
        # If old_team is provided, create its matrix too (for split calculation)
        old_team_matrix = None
        if old_team is not None:
            old_team_matrix = self.build_player_day_matrix(old_team.copy())

        # Build daily best lineups (5 best players per day with max 3 front and 3 back)
        day_lineups = self.build_day_lineup(team_matrix)
        
        # If old_team exists, build its lineups too
        old_day_lineups = None
        if old_team_matrix is not None:
            old_day_lineups = self.build_day_lineup(old_team_matrix)

        weekly_sched = {}

        for day in range(1, 8):
            # Determine which team/lineup to use based on sub_day
            if old_day_lineups is not None and day < sub_day:
                # Use old team before sub_day
                players = old_day_lineups[day]["total"]
                form_sum = old_day_lineups[day]["form_total"]
                day_marker = None  # No marker for old team days
            else:
                # Use new team from sub_day onwards
                players = day_lineups[day]["total"]
                form_sum = day_lineups[day]["form_total"]
                day_marker = "SUB" if (old_day_lineups is not None and day == sub_day) else None

            # Format each player as a dict {"Player": name, "Form": value}
            players_data = [{"Player": name, "Form": round(form, 1)} for form, name, pos in players]
            
            # Add day marker if it's the substitution day
            if day_marker:
                players_data.append({"SubstitutionDay": day_marker})
            
            players_data.append({"Daily Total": round(form_sum, 1)})

            weekly_sched[day] = players_data

        return weekly_sched

    
    # def find_best_weekly_substitutions(self, extra_salary=0, top_n=5):
    #     print("🚀 Fast weekly substitution starting...")
    #     print(self.my_team.columns)
    #     print(self.best_filter.columns)
    #     extra_salary = float(extra_salary)
    #     self.my_team = self.my_team.rename(columns={"$": "Salary"})
    #     self.best_filter = self.best_filter.rename(columns={"$": "Salary"})
    #     available_players = self.best_filter[~self.best_filter["Player"].isin(self.my_team["Player"])].copy()
    #     available_players = available_players.sort_values(by="Form", ascending=False)

    #     team_matrix = self.build_player_day_matrix(copy.deepcopy(self.my_team))
    #     pool_matrix = self.build_player_day_matrix(available_players)

    #     base_lineup = self.build_day_lineup(team_matrix)
    #     current_form = sum(base_lineup[day]["form_total"] for day in range(1, 8))
    #     current_salary = self.my_team["Salary"].sum()
    #     count = 0
    #     top_swaps = []
    #     heapq.heapify(top_swaps)
    #     min_top_form = float("-inf")

    #     valid_in_combos = defaultdict(list)

    #     for player in pool_matrix.itertuples(index=False):
    #         key = "F" if player.Pos == "front" else "B"
    #         valid_in_combos[key].append((
    #             #pd.DataFrame([player._asdict()]),
    #             player._asdict(),
    #             player.Salary
    #         ))


    #     for p1, p2 in itertools.combinations(pool_matrix.itertuples(index=False), 2):
    #         pos_tuple = tuple(sorted([p1.Pos, p2.Pos]))
    #         key = (
    #             "FF" if pos_tuple == ("front", "front") else
    #             "BB" if pos_tuple == ("back", "back") else "FB"
    #         )
    #         valid_in_combos[key].append((
    #             [p1._asdict(), p2._asdict()],
    #             p1.Salary + p2.Salary
    #         ))
    #     salary_list = {}
    #     for key in valid_in_combos:
    #         valid_in_combos[key].sort(key=lambda x: x[1])
    #         salary_list[key] = [salary for (_, salary) in valid_in_combos[key]]

    #     for num_swaps in [1, 2]:
    #         for out_players in itertools.combinations(team_matrix.itertuples(index=False, name="Row"), num_swaps):
    #             #out_df = pd.DataFrame(out_players)
    #             #out_df.columns = team_matrix.columns
    #             #out_salary = out_df["Salary"].sum()
    #             out_list = [p._asdict() for p in out_players]
    #             out_salary = sum(p["Salary"] for p in out_list)


    #             if num_swaps == 1:
    #                 pos = out_list[0]["Pos"]
    #                 key = "F" if pos == "front" else "B"
    #                 #in_pool = valid_in_combos[key]
    #             else:
    #                 #pos_tuple = tuple(sorted(p["Pos"].str.lower() for p in out_list))
    #                 pos_tuple = tuple(sorted(p["Pos"].lower() for p in out_list))
    #                 key = (
    #                     "FF" if pos_tuple == ("front", "front") else
    #                     "BB" if pos_tuple == ("back", "back") else "FB"
    #                 )
    #                 #in_pool = valid_in_combos[key]
    #             #valid_swaps = [(in_players, salary) for (in_players, salary) in in_pool if salary <= (out_salary + extra_salary)]
    #             max_salary = out_salary + extra_salary
    #             idx = bisect.bisect_right(salary_list[key], max_salary)
    #             valid_swaps = valid_in_combos[key][:idx]
    #             if not valid_swaps:
    #                 continue

    #             #removed_lineup = copy.deepcopy(base_lineup)
    #             removed_lineup = self.clone_lineup(base_lineup)
    #             for row in out_list:
    #                 self.update_day_lineup_remove(removed_lineup, row)
                
    #             for in_players, salary in valid_swaps:
    #                 count+=1
    #                 in_list = in_players if isinstance(in_players, list) else [in_players]
    #                 new_form = self.evaluate_swap_fast(in_list, removed_lineup)
    #                 if new_form > min_top_form:
    #                     new_salary = current_salary - out_salary + salary
    #                     if len(top_swaps) < top_n:
    #                         heapq.heappush(top_swaps, (new_form,new_salary, [p["Player"] for p in out_list], [p["Player"] for p in in_list]))
    #                     else:
    #                         heapq.heappushpop(top_swaps, (new_form, new_salary, [p["Player"] for p in out_list], [p["Player"] for p in in_list]))
    #                     min_top_form = top_swaps[0][0]

    #     top_swaps.sort(reverse=True)
    #     print(f"total swaps optionable {count}")
    #     # Now attach the weekly schedule for the final top swaps
    #     final_results = []
    #     for score, salary, out_players, in_players in top_swaps:
    #         #new_team_df = self.my_team[~self.my_team["Player"].isin(out_players)].copy()
    #         #in_df = self.best_filter[self.best_filter["Player"].isin(in_players)]
    #         #final_team = pd.concat([new_team_df, in_df], ignore_index=True)
    #         new_team_dicts = [p for p in self.my_team.to_dict(orient="records") if p["Player"] not in out_players]
    #         in_dicts = [p for p in self.best_filter.to_dict(orient="records") if p["Player"] in in_players]
    #         final_team = pd.DataFrame(new_team_dicts + in_dicts)
    #         start_sched = time.perf_counter()
    #         weekly_sched = self.print_weekly_form(final_team)
    #         print(f"🕒 Weekly form took: {time.perf_counter() - start_sched:.2f} sec")
    #         final_results.append((
    #             round(score, 2),
    #             round(current_form, 2),
    #             round(salary,1),
    #             out_players,
    #             in_players,
    #             final_team.reset_index(drop=True).to_dict(orient="records"),
    #             weekly_sched
    #         ))
    #     print("subs")
    #     for swap in final_results:
    #         print("DEBUG: Swap Structure")
    #         for i, item in enumerate(swap):
    #             print(f" - swap[{i}] ({type(item)}): {item}")
    #     print("🏁 Substitution search completed.")
    #     return final_results
    
    
    
    
    
    
    
    
    
    
    
    







    
    
    
    





















    # second week functions
    def build_player_day_matrix_second(self, df=None):
        """
        Adds columns Day1–Day7 to the given DataFrame (default: full pool),
        where each column represents the player's form if they're playing that day.
        """
        if df is None:
            df = self.best_filter.copy()

        df["Form"] = df["Form"].astype(float)
        df["Pos"] = df["Pos"].str.lower()

        for day in range(1, 8):
            playing_teams = self.playing_teams_second_dict.get(day, [])
            df[f"Day{day}"] = np.where(df["team"].isin(playing_teams), df["Form"], 0.0)
        print("✅ Player-day matrix built with Day1–Day7 columns.")
        return df
    
    def print_weekly_form_second(self, team_df=None, old_team=None, sub_day=None):
        if team_df is None:
            team_df = self.my_team  # Default to current team if not provided

        # Default sub_day to 1 if not provided (no split)
        if sub_day is None:
            sub_day = 1

        # Create player-day matrix (adds Day1 to Day7 columns)
        team_matrix = self.build_player_day_matrix_second(team_df)

        # If old_team is provided, create its matrix too (for split calculation)
        old_team_matrix = None
        if old_team is not None:
            old_team_matrix = self.build_player_day_matrix_second(old_team.copy())

        # Build daily best lineups (5 best players per day with max 3 front and 3 back)
        day_lineups = self.build_day_lineup(team_matrix)
        
        # If old_team exists, build its lineups too
        old_day_lineups = None
        if old_team_matrix is not None:
            old_day_lineups = self.build_day_lineup(old_team_matrix)

        weekly_sched = {}

        for day in range(1, 8):
            # Determine which team/lineup to use based on sub_day
            if old_day_lineups is not None and day < sub_day:
                # Use old team before sub_day
                players = old_day_lineups[day]["total"]
                form_sum = old_day_lineups[day]["form_total"]
                day_marker = None  # No marker for old team days
            else:
                # Use new team from sub_day onwards
                players = day_lineups[day]["total"]
                form_sum = day_lineups[day]["form_total"]
                day_marker = "SUB" if (old_day_lineups is not None and day == sub_day) else None

            # Format each player as a dict {"Player": name, "Form": value}
            players_data = [{"Player": name, "Form": round(form, 1)} for form, name, pos in players]
            
            # Add day marker if it's the substitution day
            if day_marker:
                players_data.append({"SubstitutionDay": day_marker})
            
            players_data.append({"Daily Total": round(form_sum, 1)})
            players_data.append({"Daily Total": round(form_sum, 1)})

            weekly_sched[day] = players_data

        return weekly_sched
    
    def find_best_weekly_substitutions(self, extra_salary=0, top_n=5, untradable_players=None, must_trade_players=None, sub_day=None):
        print("🚀 Fast weekly substitution starting...")
        print(self.my_team.columns)
        print(self.best_filter.columns)
        
        # Default empty lists if not provided
        if untradable_players is None:
            untradable_players = []
        if must_trade_players is None:
            must_trade_players = []
        
        print(f"📌 Constraints: Untradable={untradable_players}, Must Trade={must_trade_players}, Sub Day={sub_day}")
        
        extra_salary = float(extra_salary)
        self.my_team = self.my_team.rename(columns={"$": "Salary"})
        self.best_filter = self.best_filter.rename(columns={"$": "Salary"})
        available_players = self.pool_matrix_week1[~self.pool_matrix_week1["Player"].isin(self.my_team["Player"])].copy()
        available_players = available_players.sort_values(by="Form", ascending=False)

        team_matrix = self.build_player_day_matrix(copy.deepcopy(self.my_team))
        pool_matrix = available_players

        # delete later
        # team_matrix["Day1"] = 0.0
        # pool_matrix["Day1"]= 0.0
        # team_matrix["Day2"] = 0.0
        # pool_matrix["Day2"] = 0.0

        base_lineup = self.build_day_lineup(team_matrix)
        # Calculate current_form for the full week (days 1-7)
        # This is what we'll compare against - the baseline to show form_gain
        current_form_full_week = sum(base_lineup[day]["form_total"] for day in range(1, 8))
        
        # For optimization, we only optimize days sub_day onwards
        if sub_day and sub_day > 1:
            # Form from sub_day onwards (what we optimize for)
            optimization_form = sum(base_lineup[day]["form_total"] for day in range(sub_day, 8))
            day_range = range(sub_day, 8)
        else:
            # Optimize full week
            optimization_form = current_form_full_week
            day_range = range(1, 8)
        
        current_salary = self.my_team["Salary"].sum()
        count = 0
        top_swaps = []
        heapq.heapify(top_swaps)
        
        heapq.heappush(top_swaps, (optimization_form, current_salary, [], []))
        min_top_form = optimization_form

        t_prep = time.perf_counter()
        in_options = InOptions(pool_matrix)
        t_prep = time.perf_counter() - t_prep
        t_search = time.perf_counter()
        affordable = 0

        for num_swaps in [1, 2]:
            for out_players in itertools.combinations(team_matrix.itertuples(index=False, name="Row"), num_swaps):
                #out_df = pd.DataFrame(out_players)
                #out_df.columns = team_matrix.columns
                #out_salary = out_df["Salary"].sum()
                out_list = [p._asdict() for p in out_players]
                out_salary = sum(p["Salary"] for p in out_list)
                
                # ===== NEW: Check constraints =====
                out_player_names = [p["Player"] for p in out_list]
                
                # Constraint 1: Can't trade untradable players
                if any(player in untradable_players for player in out_player_names):
                    continue
                
                # Constraint 2: Must trade - only consider swaps that include the required players
                if must_trade_players:
                    if not any(player in must_trade_players for player in out_player_names):
                        continue
                    # If must_trade_players has 2 players, they must all be traded together
                    if len(must_trade_players) == 2 and num_swaps == 1:
                        continue  # Can't trade just 1 when 2 are required to trade

                if num_swaps == 1:
                    pos = out_list[0]["Pos"]
                    key = "F" if pos == "front" else "B"
                    #in_pool = valid_in_combos[key]
                else:
                    #pos_tuple = tuple(sorted(p["Pos"].str.lower() for p in out_list))
                    pos_tuple = tuple(sorted(p["Pos"].lower() for p in out_list))
                    key = (
                        "FF" if pos_tuple == ("front", "front") else
                        "BB" if pos_tuple == ("back", "back") else "FB"
                    )
                    #in_pool = valid_in_combos[key]
                max_salary = out_salary + extra_salary
                n_affordable = in_options.count(key, max_salary)
                if n_affordable == 0:
                    continue
                affordable += n_affordable

                removed_lineup = self.clone_lineup(base_lineup)
                for row in out_list:
                    self.update_day_lineup_remove(removed_lineup, row)

                # Exact pruning: skip IN options whose submodular upper bound cannot beat the heap threshold.
                removed_form = sum(removed_lineup[day]["form_total"] for day in day_range)
                gains = in_options.single_gains(removed_lineup, day_range)
                valid_swaps = in_options.candidates(key, max_salary, gains, removed_form, min_top_form)

                for in_players, salary in valid_swaps:
                    count+=1
                    in_list = in_players if isinstance(in_players, list) else [in_players]
                    new_form = self.evaluate_swap_fast(in_list, removed_lineup, day_range=day_range)
                    if new_form > min_top_form:
                        new_salary = current_salary - out_salary + salary
                        if len(top_swaps) < top_n:
                            heapq.heappush(top_swaps, (new_form,new_salary, [p["Player"] for p in out_list], [p["Player"] for p in in_list]))
                        else:
                            heapq.heappushpop(top_swaps, (new_form, new_salary, [p["Player"] for p in out_list], [p["Player"] for p in in_list]))
                        min_top_form = top_swaps[0][0]

        top_swaps.sort(reverse=True)
        print(f"⏱️ week-1 search: prep {t_prep:.2f}s, search {time.perf_counter() - t_search:.2f}s, "
              f"affordable swaps {affordable}, evaluated after bound pruning {count}")
        
        # Recalculate actual forms using print_weekly_form (the ground truth)
        # This is critical because evaluate_swap_fast may calculate differently
        swaps_with_actual_form = []
        for score, salary, out_players, in_players in top_swaps:
            new_team_dicts = [p for p in self.my_team.to_dict(orient="records") if p["Player"] not in out_players]
            in_dicts = [p for p in self.best_filter.to_dict(orient="records") if p["Player"] in in_players]
            final_team = pd.DataFrame(new_team_dicts + in_dicts)
            
            start_sched = time.perf_counter()
            # Pass old team and sub_day to print_weekly_form for split-team display
            weekly_sched = self.print_weekly_form(final_team, old_team=self.my_team, sub_day=sub_day)
            print(f"🕒 Weekly form took: {time.perf_counter() - start_sched:.2f} sec")
            
            # Calculate actual_new_form by summing the daily totals from the weekly_sched
            # This is the ground truth - what the user will actually see
            actual_new_form = sum(day_sched[-1]["Daily Total"] for day_sched in weekly_sched.values())
            
            swaps_with_actual_form.append((
                actual_new_form,
                salary,
                out_players,
                in_players,
                final_team.reset_index(drop=True).to_dict(orient="records"),
                weekly_sched
            ))
        
        # RE-SORT by actual_new_form (descending) to get correct ordering
        swaps_with_actual_form.sort(key=lambda x: x[0], reverse=True)
        
        # Now build final results with correct baseline comparison
        final_results = []
        for actual_new_form, salary, out_players, in_players, final_team_dict, weekly_sched in swaps_with_actual_form:
            final_results.append((
                round(actual_new_form, 2),
                round(current_form_full_week, 2),
                round(salary, 1),
                out_players,
                in_players,
                final_team_dict,
                weekly_sched
            ))
        print("subs")
        for swap in final_results:
            print("DEBUG: Swap Structure")
            for i, item in enumerate(swap):
                print(f" - swap[{i}] ({type(item)}): {item}")
        print("🏁 Substitution search completed.")
        return final_results
    

    def find_best_weekly_substitutions_second(self, extra_salary=0, top_n=1, current_team_df=None, max_total_salary=None,
                                              build_schedules=True):
        """
        Weekly substitution search using the SECOND week schedule (schedule_second).
        Optionally:
          - current_team_df: use a custom starting team instead of self.my_team
          - max_total_salary: global salary cap; will reduce effective extra_salary
        Returns: list of tuples with same structure as find_best_weekly_substitutions.
        """
        if self.schedule_second is None:
            raise ValueError("Second-week schedule not provided to FantasyOptimizer.")

        print("🚀 Second-week fast weekly substitution starting...")

        extra_salary = float(extra_salary)
        # allow passing a different starting team
        if current_team_df is not None:
            self.my_team = current_team_df.copy()

        self.my_team = self.my_team.rename(columns={"$": "Salary"})
        self.best_filter = self.best_filter.rename(columns={"$": "Salary"})

        self.my_team["Salary"] = self.my_team["Salary"].astype(float)
        self.best_filter["Salary"] = self.best_filter["Salary"].astype(float)

        if self.pool_matrix_week2 is None:
            self.pool_matrix_week2 = self.build_player_day_matrix_second(self.best_filter.copy())

        # remove current team from pool
        available_players = self.pool_matrix_week2[~self.pool_matrix_week2["Player"].isin(current_team_df["Player"])].copy()
        available_players = available_players.sort_values(by="Form", ascending=False)

        team_matrix = self.build_player_day_matrix_second(current_team_df.copy())
        pool_matrix = available_players

        base_lineup = self.build_day_lineup(team_matrix)
        current_form = sum(base_lineup[day]["form_total"] for day in range(1, 8))
        current_salary = self.my_team["Salary"].sum()

        # If we have a global cap, adjust effective extra_salary
        if max_total_salary is not None:
            extra_salary = max(0.0, float(max_total_salary) - float(current_salary))

        count = 0
        top_swaps = []
        heapq.heapify(top_swaps)

        # no subs option
        heapq.heappush(top_swaps, (current_form, current_salary, [], []))
        min_top_form = current_form

        t_prep = time.perf_counter()
        in_options = InOptions(pool_matrix)
        t_prep = time.perf_counter() - t_prep
        t_search = time.perf_counter()
        affordable = 0
        all_days = range(1, 8)

        for num_swaps in [1, 2]:
            for out_players in itertools.combinations(team_matrix.itertuples(index=False, name="Row"), num_swaps):
                out_list = [p._asdict() for p in out_players]
                out_salary = sum(p["Salary"] for p in out_list)

                if num_swaps == 1:
                    pos = out_list[0]["Pos"]
                    key = "F" if pos == "front" else "B"
                else:
                    pos_tuple = tuple(sorted(p["Pos"].lower() for p in out_list))
                    key = (
                        "FF" if pos_tuple == ("front", "front") else
                        "BB" if pos_tuple == ("back", "back") else "FB"
                    )

                max_salary = out_salary + extra_salary
                n_affordable = in_options.count(key, max_salary)
                if n_affordable == 0:
                    continue
                affordable += n_affordable

                removed_lineup = self.clone_lineup(base_lineup)
                for row in out_list:
                    self.update_day_lineup_remove(removed_lineup, row)

                # Exact pruning: skip IN options whose submodular upper bound cannot beat the heap threshold.
                removed_form = sum(removed_lineup[day]["form_total"] for day in all_days)
                gains = in_options.single_gains(removed_lineup, all_days)
                valid_swaps = in_options.candidates(key, max_salary, gains, removed_form, min_top_form)

                for in_players, salary in valid_swaps:
                    count += 1
                    in_list = in_players if isinstance(in_players, list) else [in_players]
                    new_form = self.evaluate_swap_fast(in_list, removed_lineup)
                    if new_form > min_top_form:
                        new_salary = current_salary - out_salary + salary
                        if max_total_salary is not None and new_salary > max_total_salary:
                            continue

                        if len(top_swaps) < top_n:
                            heapq.heappush(
                                top_swaps,
                                (new_form, new_salary, [p["Player"] for p in out_list], [p["Player"] for p in in_list])
                            )
                        else:
                            heapq.heappushpop(
                                top_swaps,
                                (new_form, new_salary, [p["Player"] for p in out_list], [p["Player"] for p in in_list])
                            )
                        min_top_form = top_swaps[0][0]

        top_swaps.sort(reverse=True)
        print(f"⏱️ week-2 search: prep {t_prep:.2f}s, search {time.perf_counter() - t_search:.2f}s, "
              f"affordable swaps {affordable}, evaluated after bound pruning {count}")

        final_results = []
        for score, salary, out_players, in_players in top_swaps:
            new_team_dicts = [p for p in self.my_team.to_dict(orient="records") if p["Player"] not in out_players]
            in_dicts = [p for p in self.best_filter.to_dict(orient="records") if p["Player"] in in_players]
            final_team = pd.DataFrame(new_team_dicts + in_dicts)
            start_sched = time.perf_counter()
            # The display schedule is only needed for plans that are shown; callers may build it later.
            weekly_sched = (self.print_weekly_form_second(final_team, old_team=self.my_team, sub_day=None)
                            if build_schedules else None)
            final_results.append((
                round(score, 2),
                round(current_form, 2),
                round(salary, 1),
                out_players,
                in_players,
                final_team.reset_index(drop=True).to_dict(orient="records"),
                weekly_sched
            ))

        print("🏁 Second-week substitution search completed.")
        return final_results

    

    def find_best_Biweekly_substitutions(self, extra_salary=0, top_n=5, untradable_players=None, must_trade_players=None, sub_day=None, week1_candidates=None,
                                         week1_weight=1.0, week2_weight=1.0):
        """
        Find best bi-weekly plan:
            - 0–2 subs in Week 1 (first schedule), each on any day from sub_day (default 1) onwards
            - 0–2 subs in Week 2 (second schedule), each on any day
            - both weeks use the any-day search (wallet checked after every sub, max 2 per NBA team)
            - Week 2 starts from the Week 1 result team
            - Total score = week1_new_form + week2_new_form; plans are ranked by
              weighted_total = week1_weight * week1_new_form + week2_weight * week2_new_form
            - Global salary cap: final salary <= start_salary + extra_salary
        """
        if self.schedule_second is None:
            raise ValueError("Second-week schedule not provided to FantasyOptimizer.")

        print("🚀 Bi-weekly substitution search starting...")
        
        # Default empty lists if not provided
        if untradable_players is None:
            untradable_players = []
        if must_trade_players is None:
            must_trade_players = []

        counter = itertools.count()
        extra_salary = float(extra_salary)
        self.my_team = self.my_team.rename(columns={"$": "Salary"})
        self.best_filter = self.best_filter.rename(columns={"$": "Salary"})

        self.my_team["Salary"] = self.my_team["Salary"].astype(float)
        self.best_filter["Salary"] = self.best_filter["Salary"].astype(float)

        start_salary = self.my_team["Salary"].sum()
        max_total_salary = start_salary + extra_salary

        # --- 1. Week 1 candidates: the best distinct final rosters of the any-day search on week 1 ---
        # 50 week-1 candidates: fewer (the old 20) missed better joint plans on the demo data.
        week1_candidates_n = max(50, top_n * 4) if week1_candidates is None else max(1, int(week1_candidates))
        t_total = time.perf_counter()
        week1_swaps = self._any_day_options(
            self.my_team, self.schedule, extra_salary, untradable_players, must_trade_players,
            n_options=week1_candidates_n, min_sub_day=sub_day or 1)
        if not week1_swaps:
            return []

        t_week1 = time.perf_counter() - t_total
        t_week2_init = t_week2_search = 0.0

        biweekly_heap = []
        heapq.heapify(biweekly_heap)

        # current_form (week-1 baseline) is the same for all week1 swaps
        week1_current_form = week1_swaps[0][1]
        min_top_form = float("-inf")
        for idx, swap1 in enumerate(week1_swaps):
            week1_new_form, _, week1_salary, out1, in1, team1_records, week1_sched, week1_subs = swap1
            team1_df = pd.DataFrame(team1_records)

            # --- 2. Week 2 optimization from team1_df ---
            remaining_extra_for_week2 = max(0.0, max_total_salary - week1_salary)

            t1 = time.perf_counter()
            week2_swaps = self._any_day_options(team1_df, self.schedule_second, remaining_extra_for_week2,
                                                untradable_players, n_options=4)
            t_week2_search += time.perf_counter() - t1

            if week2_swaps:
                for n in range(0, min(4, len(week2_swaps))):
                    week2_best = week2_swaps[n]
                    (week2_new_form, week2_current_form, week2_salary, out2, in2, team2_records, week2_sched,
                     week2_subs) = week2_best
                    total_biweekly_form = week1_new_form + week2_new_form
                    weighted_total = week1_weight * week1_new_form + week2_weight * week2_new_form
                    if weighted_total > min_top_form:
                        plan = {
                            "total_biweekly_form": round(total_biweekly_form, 2),
                            "weighted_total": round(weighted_total, 2),
                            "week1": {
                                "new_form": round(week1_new_form, 2),
                                "current_form": round(week1_current_form, 2),
                                "salary": round(week1_salary, 1),
                                "out": out1,
                                "in": in1,
                                "team": team1_records,
                                "weekly_sched": week1_sched,
                                "subs": week1_subs,
                            },
                            "week2": {
                                "new_form": round(week2_new_form, 2),
                                "current_form": round(week2_current_form, 2),
                                "salary": round(week2_salary, 1),
                                "out": out2,
                                "in": in2,
                                "team": team2_records,
                                "weekly_sched": week2_sched,
                                "subs": week2_subs,
                            },
                        }
                        if len(biweekly_heap) < top_n:
                            heapq.heappush(biweekly_heap, (weighted_total, next(counter), plan))
                        else:
                            heapq.heappushpop(biweekly_heap, (weighted_total, next(counter), plan))
                            min_top_form = biweekly_heap[0][0]
            else:
                # no subs week2 – baseline for week2
                continue

        # sort best plans descending
        biweekly_heap.sort(key=lambda x: x[0], reverse=True)
        best_plans = [plan for _, _, plan in biweekly_heap]

        print(f"⏱️ Bi-weekly timing: total {time.perf_counter() - t_total:.1f}s | week-1 search {t_week1:.1f}s | "
              f"{len(week1_swaps)} week-2 any-day runs {t_week2_search:.1f}s")
        print("🏁 Bi-weekly substitution search completed.")
        return best_plans

    def _any_day_options(self, team_df, schedule, wallet, untradable_players=None, must_trade_players=None,
                         n_options=4, min_sub_day=1):
        """Best plans of the any-day search (0-2 subs, each on any day >= min_sub_day of `schedule`, wallet checked after
        every sub, max 2 per NBA team) for `team_df`, one plan per distinct final roster.

        Kept players sell at the price held (players bought earlier at the price paid). Plans that reach the same
        roster (e.g. the same trades on other days) are collapsed to the best one; equal scores prefer the final
        roster with more total form (better for the weeks after).
        Returns tuples (new_form, current_form, salary, out, in, team_records, weekly_sched, subs).
        """
        from optimizer_prefix_suffix import FantasyOptimizerPrefixSuffix

        cols = [c for c in ("Player", "Salary", "Pos", "Form", "team") if c in team_df.columns]
        ps = FantasyOptimizerPrefixSuffix(team_df[cols].copy(), self.best_filter, schedule, None)
        results = ps.find_best_weekly_substitutions_any_day(
            extra_salary=wallet, top_n=max(24, n_options * 8), untradable_players=untradable_players or [],
            must_trade_players=must_trade_players or [], w1=1.0, w2=0.0, allow_domination_prune=True,
            shortlist_k=60, min_sub_day=min_sub_day)
        current_form = ps._compute_weekly_score(ps._my_team_players, 1, 7)
        results.sort(key=lambda r: (-r["week1_score"], -sum(float(p["Form"]) for p in r["final_team"])))

        options, seen = [], set()
        for r in results:
            team = r["final_team"]
            key = frozenset(p["Player"] for p in team)
            if key in seen:
                continue
            seen.add(key)
            subs = r["substitution_plan"]["subs"]
            options.append((r["week1_score"], current_form, sum(p["Salary"] for p in team),
                            [x["out"] for x in subs], [x["in"] for x in subs], team, r["weekly_schedule"], subs))
            if len(options) >= n_options:
                break
        return options

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    def find_best_total_substitutions(self, extra_salary=0, top_n=5, untradable_players=None, must_trade_players=None, sub_day=None):
        """Finds the best 1 or 2 substitutions that improve total form while respecting salary cap and position balance."""

        print("\n🔍 DEBUG: Starting Optimized Best Total Substitutions...\n")
        
        # Default empty lists if not provided
        if untradable_players is None:
            untradable_players = []
        if must_trade_players is None:
            must_trade_players = []
        
        print(f"📌 Constraints: Untradable={untradable_players}, Must Trade={must_trade_players}, Sub Day={sub_day}")

        # Ensure correct column naming before any calculations
        self.my_team = self.my_team.rename(columns={"$": "Salary"})
        self.best_filter = self.best_filter.rename(columns={"$": "Salary"})
        self.my_team["Salary"] = self.my_team["Salary"].astype(float)
        self.best_filter["Salary"] = self.best_filter["Salary"].astype(float)
        
        # If sub_day is provided, calculate current_form only from sub_day onwards using day-based lineups
        if sub_day and sub_day > 1:
            print(f"📌 Sub_day mode: optimizing from day {sub_day} onwards")
            team_matrix = self.build_player_day_matrix(self.my_team.copy())
            day_lineups = self.build_day_lineup(team_matrix)
            current_form = sum(day_lineups[day]["form_total"] for day in range(sub_day, 8))
            day_range = range(sub_day, 8)
        else:
            # Regular mode: use full week Form sum
            current_form = self.my_team["Form"].sum()
            day_range = None
        
        current_salary = self.my_team["Salary"].sum()
        max_salary = current_salary + extra_salary

        print(f"🔵 Current Team Form: {current_form}, Salary: {current_salary}, Max Salary: {max_salary}\n")

        # Sort my team by Form (ascending) → Remove weak players first
        self.my_team = self.my_team.sort_values(by="Form", ascending=True)

        # Sort available players by Form (descending) → Add strong players first
        available_players = self.best_filter[~self.best_filter["Player"].isin(self.my_team["Player"])].copy()
        available_players = available_players.sort_values(by="Form", ascending=False)

        print(f"📌 Available Players Before Filtering: {len(available_players)}\n")

        # **Step 1: Precompute all available player swap combinations**
        available_combos = {
            "1": [],  # 1-player swaps
            "FF": [], # 2-player front swaps
            "BB": [], # 2-player back swaps
            "FB": []  # 2-player mixed swaps
        }
        batch_size = 10

        for num_swaps in [1, 2]:
            for i in range(0, len(available_players)):
                for in_players in itertools.combinations(available_players.itertuples(index=False, name="PlayerTuple"), num_swaps):
                    in_df = pd.DataFrame(in_players, columns=[["Unnamed: 0", "Player", "Salary", "Form", "TP.", "Pos", "team"]])
                    form_sum = in_df["Form"].sum()
                    salary_sum = in_df["Salary"].sum()

                    # Categorize by position
                    if num_swaps == 1:
                        key = "1"
                    else:
                        pos_tuple = tuple(sorted(p.Pos for p in in_players))
                        if pos_tuple == ("front", "front"):
                            key = "FF"
                        elif pos_tuple == ("back", "back"):
                            key = "BB"
                        else:
                            key = "FB"

                    available_combos[key].append((float(form_sum.iloc[0]), float(salary_sum.iloc[0]), in_df))

        # **Step 2: Sort each category by salary (ascending)**
        for key in available_combos:
            available_combos[key].sort(key=lambda x: x[1])  # Sort by salary sum (low to high)
        print("# available combos computed")
        # **Step 3: Track the top N best swaps using a Min Heap**
        top_swaps = []  # Will store (form_gain, new_team, new_form, new_salary, out_list, in_list)
        min_top_form = float('-inf')  # Track the smallest form gain in the heap

        # **Step 4: Iterate through all possible user team swap combinations (1 and 2 swaps)**
        for num_swaps in [1, 2]:
            for out_players in itertools.combinations(self.my_team.itertuples(index=False, name="PlayerTuple"), num_swaps):
                out_list = list(out_players)
                out_player_names = [p.Player for p in out_list]
                
                # ===== NEW: Check constraints =====
                # Constraint 1: Can't trade untradable players
                if any(player in untradable_players for player in out_player_names):
                    continue
                
                # Constraint 2: Must trade - only consider swaps that include the required players
                if must_trade_players:
                    if not any(player in must_trade_players for player in out_player_names):
                        continue
                    # If must_trade_players has 2 players, they must all be traded together
                    if len(must_trade_players) == 2 and num_swaps == 1:
                        continue  # Can't trade just 1 when 2 are required to trade
                
                available_salary = sum(float(player.Salary) for player in out_list) + extra_salary
                form_out = sum(float(player.Form) for player in out_list)

                # Get correct precomputed swap list based on position combination
                if num_swaps == 1:
                    swap_list = available_combos["1"]
                else:
                    pos_tuple = tuple(sorted(p.Pos for p in out_list))
                    if pos_tuple == ("front", "front"):
                        swap_list = available_combos["FF"]
                    elif pos_tuple == ("back", "back"):
                        swap_list = available_combos["BB"]
                    else:
                        swap_list = available_combos["FB"]

                # **Step 5: Filter valid swaps by salary**
                valid_swaps = [(form, salary, df) for (form, salary, df) in swap_list if float(salary) <= available_salary]
                if not valid_swaps:
                    continue  # Skip if no valid swaps exist

                # **Step 6: Pick the best swap (max form sum)**
                best_form_swap = max(valid_swaps, key=lambda x: x[0])  # Get max form sum
                form_sum, salary_sum, in_df = best_form_swap

                # **Step 7: Compute form gain EARLY (before creating new team)**
                form_gain = form_sum - form_out


                # If form gain is NOT better than `min_top_form`, skip early
                if len(top_swaps) >= top_n and form_gain <= min_top_form:
                    continue  # 🔥 No need to create new team, skip it

                # **Step 8: Create New Team**
                new_team = self.my_team[~self.my_team["Player"].isin([p.Player for p in out_list])].copy()
                new_team = pd.concat([new_team, in_df], ignore_index=True)

                new_team["Salary"] = new_team["Salary"].astype(float)
                new_form = new_team["Form"].sum()
                new_salary = new_team["Salary"].sum()

                # **Step 9: Track the top N best swaps**
                if len(top_swaps) < top_n:
                    heapq.heappush(top_swaps, (
                        round(float(form_gain), 1),  
                        round(float(new_form), 1),
                        round(float(current_form), 1),  
                        round(float(new_salary), 1),  
                        [p.Player for p in out_list], 
                        in_df["Player"].iloc[:, 0].tolist(),
                        new_team.to_dict(orient="records")  # ✅ Move to the end
                    ))
                else:
                    heapq.heappushpop(top_swaps, (
                        round(float(form_gain), 1),  
                        round(float(new_form), 1),
                        round(float(current_form), 1),  
                        round(float(new_salary), 1),  
                        [p.Player for p in out_list], 
                        in_df["Player"].iloc[:, 0].tolist(),
                        new_team.to_dict(orient="records")  # ✅ Move to the end
                    ))
                # **Update min_top_form**
                min_top_form = top_swaps[0][0]  # The smallest form gain in the heap


        # **Step 10: Get the top N best swaps (sorted by highest form gain)**
        top_swaps.sort(reverse=True, key=lambda x: x[0])  # Sort by highest form gain

        # **Step 11: If sub_day is provided, recalculate forms using day-based lineups**
        if sub_day and sub_day > 1 and day_range is not None:
            recalculated_swaps = []
            for form_gain, new_form, current_form_reported, salary, out_players, in_players, new_team_records in top_swaps:
                new_team = pd.DataFrame(new_team_records)
                # Calculate form from sub_day onwards using new team
                new_team_matrix = self.build_player_day_matrix(new_team.copy())
                new_day_lineups = self.build_day_lineup(new_team_matrix)
                new_form_from_subday = sum(new_day_lineups[day]["form_total"] for day in day_range)
                actual_form_gain = new_form_from_subday - current_form
                recalculated_swaps.append((
                    round(actual_form_gain, 1),
                    round(new_form_from_subday, 1),
                    round(current_form, 1),
                    round(salary, 1),
                    out_players,
                    in_players,
                    new_team_records
                ))
            # Re-sort by the new form gain
            recalculated_swaps.sort(reverse=True, key=lambda x: x[0])
            return recalculated_swaps

        return top_swaps  # Returns a list of top swaps instead of just the best one




