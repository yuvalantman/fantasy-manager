/* Single entry point for every backend call.
   Default transport = fetch() to the Flask server. The in-browser demo (docs/) replaces
   API.transport with a Pyodide-backed one, so the UI code is identical in both. */
window.API = {
  transport: async (method, path, body) => {
    const res = await fetch(path, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    let data = null;
    try { data = await res.json(); } catch (e) { data = { error: "Unexpected server response." }; }
    return { ok: res.ok, status: res.status, data };
  },
  get(path) { return this.transport("GET", path); },
  post(path, body) { return this.transport("POST", path, body === undefined ? {} : body); },
};
