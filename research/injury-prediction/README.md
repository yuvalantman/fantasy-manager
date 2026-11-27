# Injury-prediction experiment (archived)

An early, unfinished exploration that is **not used by the fantasy optimizer**. Kept for reference only. **This folder is git-ignored except for this README**: the notebooks and data exist only on the author's machine.

| File | Purpose |
|---|---|
| `form_pipe.ipynb` | Builds a per-player stats table (`data/all_players_stats.csv`) |
| `injury_table.ipynb` | Scrapes and labels injury notes; builds player-team pairs per season |
| `model_creation.ipynb` | Early modelling on the stats table |
| `injury_website_link.txt` | Source URL of the injury transactions |

## Data

The notebooks read and write `data/` **relative to this folder**, so run them from here. The data files are large (about 55 MB for `all_players_stats.csv`) and were scraped from third-party sites
(prosportstransactions.com and the NBA stats site), so they are not redistributed. Regenerate them by running the
notebooks. The previous versions remain in the repository's git history.

Outputs and results of these notebooks were not reviewed as part of the repository cleanup.
