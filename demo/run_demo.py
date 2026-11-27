"""Run Fantasy Manager on the frozen sample data in demo/data (no scraping, nothing written to disk).

    pip install -r demo/requirements.txt
    python demo/run_demo.py          # then open http://localhost:5000
"""
import os
import sys
import threading
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ["DEMO_MODE"] = "1"
os.environ.setdefault("PYTHONUTF8", "1")
for stream in (sys.stdout, sys.stderr):          # the optimizers print emoji; old Windows consoles choke on them
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

port = int(os.environ.get("PORT", 5000))
if "--no-browser" not in sys.argv:
    threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{port}")).start()

import app  # noqa: E402  (after DEMO_MODE is set)

from waitress import serve  # noqa: E402

print(f"Fantasy Manager DEMO on http://localhost:{port}  (Ctrl+C to stop)")
serve(app.app, host="127.0.0.1", port=port, threads=4)
