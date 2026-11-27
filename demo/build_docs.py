"""Builds docs/ (the GitHub Pages site): the dashboard + the real Python optimizers running in the browser.

    python demo/build_docs.py

Re-run it after changing templates/, services.py or any optimizer, then commit docs/.
"""
import json
import shutil
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PY_FILES = ["services.py", "best_team_finder.py", "optimizer.py", "optimizer_prefix_suffix.py", "wildcard.py"]
DATA_FILES = ["players.csv", "added_players.csv", "last_season_players.csv", "schedule_cache.json"]

# docs/ also holds hand-written documentation (*.md, portfolio-metadata.json): only the generated site is rebuilt.
for generated in ("index.html", "js", "py", "static", ".nojekyll"):
    target = DOCS / generated
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
(DOCS / "py" / "data").mkdir(parents=True)
(DOCS / "js").mkdir()

# static assets of the dashboard (css, js, logo, sample team)
shutil.copytree(ROOT / "templates" / "static", DOCS / "static")

# render the same template the Flask app uses
env = Environment(loader=FileSystemLoader(ROOT / "templates"))
env.globals["url_for"] = lambda endpoint, filename="": f"static/{filename}"
html = env.get_template("index.html").render(demo_mode=False, static_demo=True)
(DOCS / "index.html").write_text(html, encoding="utf-8")

# the in-browser backend
for name in ("pyodide-backend.js", "pyodide-worker.js"):
    shutil.copy(ROOT / "demo" / "web" / name, DOCS / "js" / name)
shutil.copy(ROOT / "demo" / "web" / "router.py", DOCS / "py" / "router.py")
for f in PY_FILES:
    shutil.copy(ROOT / f, DOCS / "py" / f)
for f in DATA_FILES:
    shutil.copy(ROOT / "demo" / "data" / f, DOCS / "py" / "data" / f)

files = ["router.py", *PY_FILES, *[f"data/{f}" for f in DATA_FILES]]
(DOCS / "py" / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
(DOCS / ".nojekyll").write_text("", encoding="utf-8")
print(f"Built {DOCS} ({sum(1 for _ in DOCS.rglob('*') if _.is_file())} files)")
