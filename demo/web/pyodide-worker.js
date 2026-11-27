/* Runs the real Python optimizers (pandas / numpy / scipy) in the browser via Pyodide, off the UI thread. */
importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");

const base = new URL("../py/", self.location.href).href;
let py, router;

async function boot() {
  postMessage({ type: "progress", text: "Loading the Python runtime…" });
  py = await loadPyodide();
  postMessage({ type: "progress", text: "Loading pandas, numpy and scipy (first visit only, then cached)…" });
  await py.loadPackage(["numpy", "pandas", "scipy"]);
  postMessage({ type: "progress", text: "Loading the optimizers and the sample data…" });
  const manifest = await (await fetch(base + "manifest.json", { cache: "no-cache" })).json();
  py.FS.mkdirTree("/home/pyodide/data");
  for (const f of manifest.files) {
    const buf = new Uint8Array(await (await fetch(base + f, { cache: "no-cache" })).arrayBuffer());
    py.FS.writeFile("/home/pyodide/" + f, buf);
  }
  py.runPython(`
import sys, os
os.chdir("/home/pyodide")
sys.path.insert(0, "/home/pyodide")
import logging
logging.disable(logging.CRITICAL)
from router import Router
_router = Router("data")
`);
  router = py.globals.get("_router");
  postMessage({ type: "ready" });
}

const ready = boot().catch((e) => postMessage({ type: "error", text: String(e) }));

onmessage = async (e) => {
  const { id, method, path, body } = e.data;
  await ready;
  try {
    const raw = router.handle(method, path, body === undefined ? "" : JSON.stringify(body));
    postMessage({ type: "result", id, payload: JSON.parse(raw) });
  } catch (err) {
    postMessage({ type: "result", id, payload: { status: 500, data: { error: "⚠️ " + String(err).split("\n").slice(-2).join(" ") } } });
  }
};
