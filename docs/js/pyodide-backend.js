/* Replaces API.transport with calls into the Pyodide worker, and shows a boot screen while it loads. */
(function () {
  window.STATIC_DEMO = true;
  window.STATIC_BASE = "static";
  const boot = document.getElementById("boot");
  const text = document.getElementById("boot_text");
  const worker = new Worker("js/pyodide-worker.js?v=" + Date.now());
  const pending = new Map();
  let nextId = 1;
  let readyResolve, readyReject;
  window.FM_READY = new Promise((res, rej) => { readyResolve = res; readyReject = rej; });

  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "progress") { if (text) text.textContent = m.text; }
    else if (m.type === "ready") { if (boot) boot.remove(); readyResolve(); }
    else if (m.type === "error") {
      if (text) text.innerHTML = "Could not start the in-browser demo.<br><small>" + m.text.replace(/</g, "&lt;") + "</small>";
      readyReject(new Error(m.text));
    } else if (m.type === "result") {
      const p = pending.get(m.id); pending.delete(m.id);
      if (p) p({ ok: m.payload.status >= 200 && m.payload.status < 300, status: m.payload.status, data: m.payload.data });
    }
  };
  API.transport = (method, path, body) => new Promise((resolve) => {
    const id = nextId++;
    pending.set(id, resolve);
    worker.postMessage({ id, method, path, body });
  });
})();
