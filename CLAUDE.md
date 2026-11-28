# Fantasy Manager

NBA Fantasy "Fantasy 5" optimizer: Flask dashboard + Python optimizers (also runs in the browser via Pyodide).

**Before exploring the repo, read [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).** It explains the layout, data, request
flow, every optimizer, the frontend, tests and known issues. Only open source files for details the guide does not cover.

Rules for this repo:
- Do not commit, push or change remote settings unless the owner asks.
- After changing `templates/`, `services.py`, `demo/web/router.py` or an optimizer, run `python demo/build_docs.py`.
- Most source files use CRLF line endings: use exact-string edits that preserve them.
- Tests: `python -m pytest` (about 2-3 minutes, no network). Set `PYTHONUTF8=1` for ad-hoc scripts on Windows.
- If you change behavior described in the guide, update the guide in the same change.
