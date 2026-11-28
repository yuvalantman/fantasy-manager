/* Shared UI helpers: escaping, icons, toasts, loaders, autocomplete, chip pickers, dialogs. */
(function () {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v, d = 1) => (v === null || v === undefined || v === "" || isNaN(Number(v))) ? "–" : String(Math.round(Number(v) * 10 ** d) / 10 ** d);
  const money = (v) => "$" + (v === null || v === undefined || isNaN(Number(v)) ? "–" : Number(v).toFixed(1));

  const ICONS = {
    trophy: '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0V4Z"/><path d="M17 5h3v2a3 3 0 0 1-3 3M7 5H4v2a3 3 0 0 0 3 3"/>',
    calendar: '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/>',
    swap: '<path d="M7 7h13l-3-3M17 17H4l3 3"/>',
    card: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18"/>',
    table: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    moon: '<path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10Z"/>',
    sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    sliders: '<path d="M4 6h10M18 6h2M4 12h2M10 12h10M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="8" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    alert: '<path d="M12 3 2 20h20L12 3Z"/><path d="M12 10v4M12 17h0"/>',
    heart: '<path d="M12 21s-8-5-8-11a4.5 4.5 0 0 1 8-2.5A4.5 4.5 0 0 1 20 10c0 6-8 11-8 11Z"/>',
    up: '<path d="m6 15 6-6 6 6"/>', down: '<path d="m6 9 6 6 6-6"/>',
    left: '<path d="m15 6-6 6 6 6"/>', right: '<path d="m9 6 6 6-6 6"/>',
    users: '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 4.5a3.5 3.5 0 0 1 0 7M18 14a6 6 0 0 1 3.5 6"/>',
    spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
    check: '<path d="m5 12 5 5 9-10"/>', x: '<path d="M6 6l12 12M18 6 6 18"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h0"/>',
    wallet: '<path d="M3 7a2 2 0 0 1 2-2h13v4"/><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M16 14h2"/>',
    cards: '<rect x="3" y="6" width="12" height="15" rx="2"/><path d="M8 3h11a2 2 0 0 1 2 2v12"/>',
  };
  const icon = (n) => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[n] || ""}</svg>`;

  function toast(msg, kind = "success", ms = 3800) {
    const box = $("#toasts");
    if (!box) return;
    const t = document.createElement("div");
    t.className = `toast ${kind}`;
    t.setAttribute("role", kind === "error" ? "alert" : "status");
    t.textContent = String(msg).replace(/^[✅⚠️\s]+/u, "");
    box.appendChild(t);
    setTimeout(() => t.remove(), ms);
  }

  /* Shared loading indicator: <div class="loader" id="..."> is filled by this helper. */
  function loaderHTML(msg) {
    return `<span class="spinner" role="progressbar" aria-label="Loading"></span><div style="flex:1"><strong>${esc(msg)}</strong><div class="bar"></div></div>`;
  }
  async function withLoader(btn, loaderEl, msg, fn) {
    if (btn) btn.disabled = true;
    if (loaderEl) { loaderEl.innerHTML = loaderHTML(msg); loaderEl.classList.add("on"); loaderEl.setAttribute("aria-live", "polite"); }
    try { return await fn(); }
    finally { if (btn) btn.disabled = false; if (loaderEl) loaderEl.classList.remove("on"); }
  }

  const debounce = (fn, ms = 180) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

  /* Autocomplete bound to an <input>. onPick(name) is called when a suggestion is chosen. */
  function Autocomplete(input, onPick, opts = {}) {
    const wrap = document.createElement("div");
    wrap.className = "ac";
    input.parentNode.insertBefore(wrap, input);
    wrap.appendChild(input);
    const list = document.createElement("div");
    list.className = "ac-list";
    list.setAttribute("role", "listbox");
    wrap.appendChild(list);
    input.setAttribute("autocomplete", "off");
    let items = [], active = -1, seq = 0;
    const close = () => { seq++; list.classList.remove("open"); active = -1; };
    const render = () => {
      list.innerHTML = items.map((p, i) => `<div class="ac-item" role="option" data-i="${i}" aria-selected="${i === active}">${esc(p)}</div>`).join("");
      list.classList.toggle("open", items.length > 0);
    };
    const pick = (i) => { const p = items[i]; if (p === undefined) return; items = []; close(); onPick(p, input); };
    const search = debounce(async () => {
      const q = input.value.trim();
      if (q.length < 2) { items = []; return close(); }
      const mine = ++seq;
      const { data } = await API.get("/autocomplete?query=" + encodeURIComponent(q));
      if (mine !== seq || document.activeElement !== input) return;   // a pick/close/blur happened while waiting
      items = (Array.isArray(data) ? data : []).filter((p) => !(opts.exclude ? opts.exclude() : []).includes(p)).slice(0, 40);
      active = -1; render();
    });
    input.addEventListener("input", (e) => { if (e.isTrusted) search(); });   // programmatic value changes never reopen the list
    input.addEventListener("keydown", (e) => {
      if (!list.classList.contains("open")) return;
      if (e.key === "ArrowDown") { active = Math.min(items.length - 1, active + 1); render(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { active = Math.max(0, active - 1); render(); e.preventDefault(); }
      else if (e.key === "Enter" && active >= 0) { pick(active); e.preventDefault(); }
      else if (e.key === "Escape") close();
    });
    list.addEventListener("mousedown", (e) => { const it = e.target.closest(".ac-item"); if (it) { e.preventDefault(); pick(+it.dataset.i); } });
    input.addEventListener("blur", () => setTimeout(close, 120));
    return { close };
  }

  /* Chip picker: search box + removable chips. `variant` = exclude | include | neutral. */
  function ChipPicker(root, { placeholder = "Search player…", variant = "neutral", empty = "None selected", mark = "✕", onChange } = {}) {
    root.innerHTML = `<input type="text" placeholder="${esc(placeholder)}" aria-label="${esc(placeholder)}"><div class="chips"></div>`;
    const input = $("input", root), chips = $(".chips", root);
    const state = { items: [] };
    const render = () => {
      chips.innerHTML = state.items.length
        ? state.items.map((p, i) => `<button type="button" class="chip ${variant}" data-i="${i}" data-tip="Click to remove">${esc(p)}<span class="x" aria-hidden="true">${mark}</span></button>`).join("")
        : `<span class="empty">${esc(empty)}</span>`;
      onChange && onChange(state.items);
    };
    Autocomplete(input, (p) => { if (!state.items.includes(p)) state.items.push(p); input.value = ""; render(); }, { exclude: () => state.items });
    chips.addEventListener("click", (e) => { const c = e.target.closest(".chip"); if (c) { state.items.splice(+c.dataset.i, 1); render(); } });
    render();
    return {
      get items() { return state.items; },
      set(list) { state.items = list.slice(); render(); },
      clear() { state.items = []; render(); },
    };
  }

  /* Modal checklist over the current team (untradable / must-trade). */
  function pickFromList({ title, hint, names, selected, max = Infinity, danger = false }) {
    return new Promise((resolve) => {
      const dlg = $("#pick_dialog");
      $("#pick_title").textContent = title;
      $("#pick_hint").textContent = hint || "";
      const body = $("#pick_body");
      const chosen = new Set(selected);
      const count = $("#pick_count");
      const render = () => {
        body.innerHTML = names.map((n) => `<label class="pick ${chosen.has(n) ? "on" : ""} ${danger ? "danger" : ""}">
          <input type="checkbox" value="${esc(n)}" ${chosen.has(n) ? "checked" : ""} ${(!chosen.has(n) && chosen.size >= max) ? "disabled" : ""}>
          <span style="flex:1;font-weight:600">${esc(n)}</span>${chosen.has(n) ? icon("check") : ""}</label>`).join("") || `<p class="muted">Enter your team first.</p>`;
        count.textContent = max === Infinity ? `${chosen.size} selected` : `${chosen.size}/${max} selected`;
      };
      body.onchange = (e) => { const cb = e.target; if (cb.checked) chosen.add(cb.value); else chosen.delete(cb.value); render(); };
      render();
      const done = (val) => { dlg.close(); $("#pick_ok").onclick = $("#pick_cancel").onclick = null; resolve(val); };
      $("#pick_ok").onclick = () => done(Array.from(chosen));
      $("#pick_cancel").onclick = () => done(null);
      dlg.oncancel = () => resolve(null);
      dlg.showModal();
    });
  }

  window.UI = { $, $$, esc, num, money, icon, toast, loaderHTML, withLoader, debounce, Autocomplete, ChipPicker, pickFromList };
})();
