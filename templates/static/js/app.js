/* Fantasy Manager dashboard: wiring + renderers. Backend access only through API (api.js). */
(function () {
  const { $, $$, esc, num, money, icon, toast, withLoader, Autocomplete, ChipPicker, pickFromList } = UI;
  const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
  const S = { weeks: [], bi: [], subs: [], subType: "weekly", subIdx: 0, wc: [], wcIdx: 0, wcWeeks: [], untradable: [], mustTrade: [], teams: [], pool: [], poolBy: new Map(), matrix: null, injured: [] };

  /* In the in-browser demo the optimizers run in WebAssembly, so the slow ones need a longer hint. */
  const slow = (msg) => msg + (window.STATIC_DEMO ? " (in the browser demo this can take 1–2 minutes)" : "");

  /* ---------- small render helpers ---------- */
  const notice = (msg, kind = "error") => `<div class="notice ${kind}" role="${kind === "error" ? "alert" : "status"}">${icon(kind === "error" ? "alert" : "info")}<div>${esc(String(msg).replace(/^[✅⚠️\s]+/u, ""))}</div></div>`;
  const placeholder = (ic, msg) => `<div class="placeholder">${icon(ic)}<p>${esc(msg)}</p></div>`;
  const stat = (k, v, s = "", cls = "", tip = "") => `<div class="stat ${cls}" ${tip ? `data-tip="${esc(tip)}"` : ""}><div class="k">${esc(k)}</div><div class="v num">${v}</div>${s ? `<div class="s">${s}</div>` : ""}</div>`;
  const posOf = (p) => String(p.Pos || "").toLowerCase() === "front" ? "F" : "B";

  function playerCard(p) {
    const price = p.Salary ?? p.MarketPrice ?? p["$"];
    const tipLines = [`${p.Player} (${p.team})`, p.Pos ? `Position: ${p.Pos} court` : null, `Score used: ${num(p.Form)}`,
      p.FormOrig !== undefined ? `This season's Form: ${num(p.FormOrig)}` : null,
      p.LastRate !== undefined ? `Last season TP/MP×32: ${p.LastRate === null ? "n/a" : num(p.LastRate)}` : null,
      p.MarketPrice !== undefined && p.Salary !== undefined && p.MarketPrice !== p.Salary ? `Market price: ${money(p.MarketPrice)}` : null].filter(Boolean).join("\n");
    return `<div class="pcard" tabindex="0" data-tip="${esc(tipLines)}"><span class="badge ${posOf(p)}" aria-label="${posOf(p) === "F" ? "Front court" : "Back court"}">${posOf(p)}</span>
      <div class="grow"><div class="nm">${esc(p.Player)}</div><div class="sub">${esc(p.team)} · ${money(price)}</div></div>
      <div class="val num">${num(p.Form)}<small>score</small></div></div>`;
  }
  function courts(team) {
    const f = team.filter((p) => String(p.Pos).toLowerCase() === "front"), b = team.filter((p) => String(p.Pos).toLowerCase() !== "front");
    return `<div class="court-cols"><div class="court front"><h5><span class="badge F">F</span> Front court (${f.length})</h5>${f.map(playerCard).join("")}</div>
      <div class="court back"><h5><span class="badge B">B</span> Back court (${b.length})</h5>${b.map(playerCard).join("")}</div></div>`;
  }
  const tags = (list, kind) => list.length ? list.map((n) => `<span class="tag ${kind}">${kind === "in" ? "▲ IN" : "▼ OUT"} · ${esc(n)}</span>`).join(" ") : `<span class="muted">None</span>`;

  function scheduleTable(sched, { subs = true } = {}) {
    if (typeof sched === "string") { try { sched = JSON.parse(sched); } catch (e) { sched = null; } }
    if (!sched || !Object.keys(sched).length) return notice("No schedule data available.", "info");
    const cols = [1, 2, 3, 4, 5, 6, 7];
    const players = (d) => (sched[d] || []).filter((x) => x.Player !== undefined && x.Form !== undefined);
    const isSub = (d) => subs && (sched[d] || []).some((x) => x.SubstitutionDay === "SUB");
    const total = (d) => { const t = (sched[d] || []).find((x) => x["Daily Total"] !== undefined); return t ? t["Daily Total"] : null; };
    const rows = Math.max(0, ...cols.map((d) => players(d).length));
    let h = `<div class="table-wrap"><table class="sched"><thead><tr>${DAYS.map((d) => `<th scope="col">${d.slice(0, 3)}<span class="sr-only">${d.slice(3)}</span></th>`).join("")}</tr></thead><tbody>`;
    for (let r = 0; r < rows; r++) {
      h += "<tr>" + cols.map((d) => { const e = players(d)[r]; return `<td class="${isSub(d) ? "sub-day" : ""}">${e ? `${esc(e.Player)} <span class="f">${num(e.Form)}</span>` : ""}</td>`; }).join("") + "</tr>";
    }
    h += `<tr class="total">${cols.map((d) => `<td class="${isSub(d) ? "sub-day" : ""}">${total(d) === null ? "" : "Σ " + num(total(d))}${isSub(d) ? ' <span class="tag sub">SUB</span>' : ""}</td>`).join("")}</tr></tbody></table></div>`;
    return h;
  }
  const schedDetails = (label, sched) => `<details class="acc" style="margin-top:12px"><summary><strong>${icon("calendar")} ${esc(label)}</strong><span class="muted small">show / hide</span></summary><div class="body">${scheduleTable(sched)}</div></details>`;

  /* ---------- navigation / theme ---------- */
  function showSection(id) {
    $$(".section").forEach((s) => (s.hidden = s.id !== id));
    $$(".nav button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.section === id)));
    try { history.replaceState(null, "", "#" + id.replace("_section", "")); } catch (e) {}
    if (id === "add_player_section") loadAddedPlayers();
    if (id === "weekly_schedule_section") loadMatrix();
  }
  function setupNav() {
    $$(".nav button").forEach((b) => b.addEventListener("click", () => showSection(b.dataset.section)));
    const h = location.hash.slice(1);
    const target = h && $(`#${h}_section`);
    if (target) showSection(target.id);
  }
  function setupTheme() {
    const btn = $("#theme_btn");
    const isDark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
    const paint = () => (btn.innerHTML = icon(isDark() ? "sun" : "moon"));
    btn.addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("fm-theme", next); } catch (e) {}
      paint();
    });
    paint();
  }

  /* ---------- player pool: the data prices every picker starts from ---------- */
  async function loadPool() {
    const { data } = await API.get("/players");
    S.pool = Array.isArray(data) ? data : [];
    S.poolBy = new Map(S.pool.map((p) => [p.Player, p]));
    $$(".team-row").forEach(markRow);
    if ($("#player_dialog").open) renderPlayerTable();
    if (S.matrix) renderMatrix();
  }
  const dataPrice = (name) => { const p = S.poolBy.get(name); return p ? p["$"] : null; };

  /* ---------- team panel ---------- */
  function markRow(row) {   // flag a row whose held price differs from the data price
    const name = $(".player-input", row).value.trim(), sal = $(".salary-input", row), p = S.poolBy.get(name), held = parseFloat(sal.value);
    const differs = !!p && !isNaN(held) && Math.abs(held - p["$"]) > 0.001;
    sal.classList.toggle("differs", differs);
    sal.title = !p ? "" : differs ? `Data price ${money(p["$"])}. You hold him at ${money(held)}.` : `Data price ${money(p["$"])}`;
  }
  function setRow(row, name, salary) {
    $(".player-input", row).value = name || "";
    $(".salary-input", row).value = salary === null || salary === undefined || salary === "" ? "" : salary;
    markRow(row);
  }
  function buildTeamRows() {
    const box = $("#team_inputs");
    box.innerHTML = Array.from({ length: 10 }, (_, i) => `<div class="team-row"><span class="idx">${i + 1}</span>
      <input type="text" class="player-input" placeholder="Player name" aria-label="Player ${i + 1} name"><input type="number" class="salary-input" placeholder="$" step="0.1" aria-label="Player ${i + 1} salary"></div>`).join("");
    $$(".team-row", box).forEach((row) => {
      const inp = $(".player-input", row), sal = $(".salary-input", row);
      Autocomplete(inp, (p) => { const price = dataPrice(p); setRow(row, p, price === null ? sal.value : price); updateTeamMeta(); sal.focus(); sal.select(); });
      inp.addEventListener("change", () => {   // a name typed by hand: start from the data price unless one is already set
        const name = inp.value.trim();
        if (!name) sal.value = ""; else if (sal.value === "" && dataPrice(name) !== null) sal.value = dataPrice(name);
        markRow(row); updateTeamMeta();
      });
      sal.addEventListener("input", () => markRow(row));
    });
    box.addEventListener("input", updateTeamMeta);
    updateTeamMeta();
  }
  const teamRows = () => $$(".team-row").map((r) => ({ name: $(".player-input", r).value.trim(), salary: parseFloat($(".salary-input", r).value) }));
  function updateTeamMeta() {
    const rows = teamRows();
    $("#team_count").textContent = rows.filter((r) => r.name).length;
    $("#team_value").textContent = money(rows.reduce((a, r) => a + (isNaN(r.salary) ? 0 : r.salary), 0));
  }
  function fillTeam(list, extra) {
    $$(".team-row").forEach((r, i) => { const p = list[i]; setRow(r, p ? p.Player : "", p ? p["$"] : ""); });
    if (extra !== undefined) $("#extra_salary").value = extra;
    updateTeamMeta();
  }
  async function saveTeam() {
    const rows = teamRows();
    if (rows.some((r) => !r.name || isNaN(r.salary))) return toast("Please enter all 10 players and their salaries.", "error");
    const { data } = await API.post("/set_user_team", { user_team: rows.map((r) => ({ Player: r.name, $: r.salary })), extra_salary: parseFloat($("#extra_salary").value) || 0 });
    $("#team_status").innerHTML = `${icon("check")} Team saved`;
    toast(data.message || "Team saved");
    if (S.matrix) renderMatrix();
  }
  async function loadSample() {
    try {
      if (!S.pool.length) await loadPool();
      const res = await fetch("static/sample_team.json".replace(/^static/, window.STATIC_BASE || "/static"));
      // salaries come from the data, so the team starts exactly at the market prices
      const list = (await res.json()).map((p) => ({ Player: p.Player, $: dataPrice(p.Player) })).filter((p) => p.$ !== null);
      const total = list.reduce((a, p) => a + p.$, 0);
      fillTeam(list, Math.max(0, Math.round((100 - total) * 10) / 10));
      toast(list.length < 10 ? `Sample team loaded (${list.length} of 10 players exist in the current data). Press Save Team to use it.` : "Sample team loaded at data prices. Press Save Team to use it.");
    } catch (e) { toast("Could not load the sample team.", "error"); }
  }
  const teamNames = () => teamRows().map((r) => r.name).filter(Boolean);

  /* ---------- weeks / score blend ---------- */
  async function loadWeeks() {
    const { data } = await API.get("/get_available_weeks");
    S.weeks = data.weeks || [];
    const opts = S.weeks.map((w) => `<option value="${esc(w)}">GW ${esc(w)}</option>`).join("");
    ["current_week", "next_week", "wildcard_week1", "wildcard_week2", "wildcard_week3"].forEach((id) => ($("#" + id).innerHTML = opts));
    if (S.weeks.length >= 2) { $("#current_week").value = S.weeks[0]; $("#next_week").value = S.weeks[1]; }
    if (S.weeks.length >= 3) { $("#wildcard_week1").value = S.weeks[0]; $("#wildcard_week2").value = S.weeks[1]; $("#wildcard_week3").value = S.weeks[2]; }
    $("#wildcard_available_weeks_info").textContent = `Available gameweeks: ${S.weeks.join(", ")}`;
  }
  async function applyWeeks() {
    const { ok, data } = await API.post("/set_week", { current_week: $("#current_week").value, next_week: $("#next_week").value });
    toast(data.message || data.error, ok ? "success" : "error");
    if (ok && S.matrix) loadMatrix();
  }
  function paintBlend(wf, wl) {   // a = share of this season's Form (0-100); the slider shows the last-season share
    const t = (wf + wl) || 1, a = Math.round((wf / t) * 100);
    $("#blend_range").value = 100 - a;
    $("#blend_label").textContent = `${a}/${100 - a}`;
    $("#blend_a").textContent = a + "%"; $("#blend_b").textContent = 100 - a + "%";
  }
  async function loadScoreWeights() {
    try {
      const { data } = await API.get("/score_weights");
      paintBlend(+data.w_form, +data.w_last);
    } catch (e) {}
  }
  async function saveScoreWeights() {
    const msg = $("#score_weights_msg");
    const last = +$("#blend_range").value;
    const { ok, data } = await API.post("/set_score_weights", { w_form: 100 - last, w_last: last });
    msg.textContent = (data.message || data.error || "").replace(/^[✅⚠️\s]+/u, "");
    msg.style.color = ok ? "var(--in)" : "var(--out)";
    if (ok) loadPool();   // the Score column of the player table depends on the blend
  }

  /* ---------- exclusion widgets ---------- */
  async function loadTeams() {
    const { data } = await API.get("/get_teams");
    S.teams = Array.isArray(data) ? data : [];
    $("#ap_team_list").innerHTML = S.teams.map((t) => `<option value="${esc(t)}">`).join("");
    ["best_excl_teams", "bi_excl_teams"].forEach((id) => {
      $("#" + id).innerHTML = S.teams.map((t) => `<label><input type="checkbox" value="${esc(t)}"> ${esc(t)}</label>`).join("");
    });
    $("#pt_team").innerHTML = `<option value="">All teams</option>` + S.teams.map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join("");
    const grid = $("#biweekly_days_grid");
    grid.innerHTML = [["Week 1", 0], ["Week 2", 7]].map(([l, o]) => `<div class="day-row"><span class="small muted">${l}</span><div class="daychips">` +
      [1, 2, 3, 4, 5, 6, 7].map((d) => `<label class="daychip" title="${DAYS[d - 1]}"><input type="checkbox" class="skip-day" value="${o + d}"><span>${DAYS[d - 1].slice(0, 2)}</span></label>`).join("") + `</div></div>`).join("");
  }
  const checkedTeams = (id) => $$(`#${id} input:checked`).map((c) => c.value);

  /* ---------- collapsible settings: once results are shown they get the full width ---------- */
  function setSettingsCollapsed(ws, collapsed) {
    ws.classList.toggle("collapsed", collapsed);
    const b = ws._toggle;
    if (!b) return;
    b.hidden = false; b.setAttribute("aria-expanded", String(!collapsed));
    b.innerHTML = `${icon("sliders")} ${collapsed ? "Show settings" : "Hide settings"}`;
  }
  function setupSettingsToggles() {
    $$(".section").forEach((sec) => {
      const ws = $(".workspace", sec), head = $(".page-head", sec);
      if (!ws || !head || !$(".settings", ws) || sec.id === "add_player_section") return;
      const b = document.createElement("button");
      b.type = "button"; b.className = "btn sm settings-toggle"; b.hidden = true;
      b.addEventListener("click", () => setSettingsCollapsed(ws, !ws.classList.contains("collapsed")));
      head.appendChild(b); ws._toggle = b;
    });
  }
  const showResults = (out) => { const ws = out.closest(".workspace"); if (ws) setSettingsCollapsed(ws, true); };

  /* ---------- Best team ---------- */
  async function fetchBestTeam() {
    const out = $("#best_team_results"); out.innerHTML = "";
    await withLoader($("#btn_best_team"), $("#loading_spinner_best_team"), "Finding the best team…", async () => {
      const { data } = await API.post("/compute_result", { option: "best_team", salary_cap: parseFloat($("#salary_cap").value) || 100, excluded_players: P.bestEx.items, excluded_teams: checkedTeams("best_excl_teams") });
      if (data.error) { out.innerHTML = notice(data.error); return toast(data.error, "error"); }
      const cap = parseFloat($("#salary_cap").value) || 100;
      out.innerHTML = `<div class="card"><div class="stats">${stat("Total score", num(data.total_form), "weighted form", "hero")}${stat("Total price", money(data.total_price), `${money(cap - data.total_price)} under the cap`)}${stat("Players", data.best_team.length, `${data.best_team.filter((p) => p.Pos === "front").length} front + ${data.best_team.filter((p) => p.Pos !== "front").length} back`)}</div>${courts(data.best_team)}</div>`;
      showResults(out);
    });
  }

  /* ---------- Bi-weekly ---------- */
  async function fetchBiweekly() {
    const out = $("#biweekly_results"); out.innerHTML = "";
    await withLoader($("#btn_biweekly"), $("#loading_spinner_biweekly"), slow("Optimising two weeks of games…"), async () => {
      const { data } = await API.post("/compute_result", { option: "best_biweekly_team", salary_cap: parseFloat($("#biweekly_salary_cap").value) || 100,
        excluded_days: $$(".skip-day:checked").map((c) => +c.value), included_players: P.biIn.items, excluded_players: P.biEx.items, excluded_teams: checkedTeams("bi_excl_teams") });
      if (data.error) { out.innerHTML = notice(data.error); return toast(data.error, "error"); }
      if (data.weeks_used && data.weeks_used[0] != null) $("#biweekly_weeks_info").textContent = `Using GW${data.weeks_used[0]} and GW${data.weeks_used[1]}.`;
      S.bi = data.top_teams;
      out.innerHTML = `<div class="card-grid">${S.bi.map((r, i) => `<div class="card"><h3>${icon("trophy")} Option ${i + 1}</h3>
        <div class="stats" style="margin-top:10px">${stat("Est. score", num(r.score, 2), "", i === 0 ? "hero" : "")}${stat("Price", money(r.total_price))}</div>
        ${courts(r.team)}<button class="btn solid wide" style="margin-top:12px" data-use-bi="${i}">Use this team</button></div>`).join("")}</div>`;
      showResults(out);
    });
  }
  function useBiweekly(i) {
    const t = S.bi[i] && S.bi[i].team; if (!t) return;
    fillTeam(t);
    $(".team-panel").scrollIntoView({ behavior: "smooth", block: "start" });
    toast(`Option ${i + 1} written into your team. Press Save Team to apply it.`);
  }

  /* ---------- Substitutions ---------- */
  function paintChips(id, list, kind) {
    $("#" + id).innerHTML = list.length ? list.map((n) => `<span class="chip ${kind}" style="cursor:default">${esc(n)}</span>`).join("") : `<span class="empty">None selected</span>`;
  }
  async function chooseUntradable() {
    const r = await pickFromList({ title: "Choose players to keep", hint: "The optimizer will never replace these players.", names: teamNames(), selected: S.untradable });
    if (r) { S.untradable = r; paintChips("untradable_chips", r, "include"); }
  }
  async function chooseMustTrade() {
    const r = await pickFromList({ title: "Choose players to trade (up to 2)", hint: "Only swaps that remove these players are considered.", names: teamNames(), selected: S.mustTrade, max: 2, danger: true });
    if (r) { S.mustTrade = r; paintChips("musttrade_chips", r, "exclude"); }
  }
  async function fetchSubs() {
    const out = $("#subs_results"); out.innerHTML = "";
    const type = $("#sub_type").value;
    const body = { option: "best_substitutions", sub_type: type, top_n: parseInt($("#top_n").value) || 5, untradable_players: S.untradable, must_trade_players: S.mustTrade, sub_day: $("#sub_day").value || null, injured_pool_players: P.subInj.items };
    if (type === "late_week_sub") { body.late_week_day = parseInt($("#late_week_day").value) || 7; body.subs_remaining = parseInt($("#subs_remaining").value) || 2; }
    if (WEEK_WEIGHTS[type]) {
      const w1 = parseFloat($("#week1_weight").value), w2 = parseFloat($("#week2_weight").value);
      if (!(w1 >= 0) || !(w2 >= 0) || w1 + w2 <= 0) return toast("Week weights must be non-negative numbers, not both 0.", "error");
      body.week1_weight = w1; body.week2_weight = w2;
    }
    const msg = type === "weekly_anyday" || type === "biweekly" ? slow("Searching substitutions… this can take up to 30 seconds") : "Searching substitutions…";
    await withLoader($("#btn_subs"), $("#loading_spinner_subs"), msg, async () => {
      const { data } = await API.post("/compute_result", body);
      if (data.error) { out.innerHTML = notice(data.error); return toast(data.error, "error"); }
      S.subs = data.top_substitutions; S.subType = type; S.subIdx = 0; S.injured = data.injured_on_team || []; S.subWeights = data.week_weights || null; renderSub(); showResults(out);
    });
  }
  function pager(idx, n, attr) {
    return `<div class="pager"><button class="btn sm" data-${attr}="prev" ${idx === 0 ? "disabled" : ""}>${icon("left")} Previous</button>
      <div class="dots">${Array.from({ length: n }, (_, i) => `<button class="dot" data-${attr}-go="${i}" ${i === idx ? 'aria-current="true"' : ""} aria-label="Option ${i + 1}">${i + 1}</button>`).join("")}</div>
      <button class="btn sm" data-${attr}="next" ${idx >= n - 1 ? "disabled" : ""}>Next ${icon("right")}</button></div>`;
  }
  function subList(plan, late) {
    if (!plan.num_subs) return `<p class="muted"><em>No substitutions recommended.</em></p>`;
    return plan.substitution_plan.subs.map((s) => `<div class="swap ${late ? "late" : ""}"><div class="when">${late ? icon("moon") : icon("calendar")} ${DAYS[s.day - 1] || "Day " + s.day} (day ${s.day})${late ? " · current week" : ""}</div>
      <span class="tag out">▼ OUT</span><span><strong>${esc(s.out)}</strong> <span class="muted">${money(s.out_salary)}</span></span>
      <span class="tag in">▲ IN</span><span><strong>${esc(s.in)}</strong> <span class="muted">${money(s.in_salary)}</span></span></div>`).join("");
  }
  // Week weights per mode: defaults and what "week 1" / "week 2" mean there.
  const WEEK_WEIGHTS = {
    weekly_anyday: { w: [1, 0], l: ["This week", "Next week"], hint: "Score = w1 × this week with the subs + w2 × next week with the same final team (no further subs)." },
    late_week_sub: { w: [0.8, 0.2], l: ["Rest of week + next", "Week after"], hint: "Score = w1 × (rest of this week + next week) + w2 × the week after, with the same final team." },
    biweekly: { w: [1, 1], l: ["Week 1", "Week 2"], hint: "Score = w1 × week 1 + w2 × week 2 (each week with its own subs). 1 / 1 is the plain two-week total." },
  };
  function onSubTypeChange() {
    const t = $("#sub_type").value, cfg = WEEK_WEIGHTS[t];
    $("#late_week_options").hidden = t !== "late_week_sub";
    $("#week_weights").hidden = !cfg;
    if (!cfg) return;
    $("#week1_weight").value = cfg.w[0]; $("#week2_weight").value = cfg.w[1];
    $("#week1_weight_label").textContent = `${cfg.l[0]} (w1)`; $("#week2_weight_label").textContent = `${cfg.l[1]} (w2)`;
    $("#week_weights_hint").textContent = cfg.hint;
  }
  function weightNote() {
    const w = S.subWeights;
    return w ? `${num(w[0])} × week 1 + ${num(w[1])} × week 2` : "";
  }
  function renderSub() {
    const out = $("#subs_results"), list = S.subs, i = S.subIdx, r = list[i], t = S.subType;
    if (!list || !list.length) return (out.innerHTML = notice("No valid substitutions found.", "info"));
    const head = pager(i, list.length, "sub");
    let body = "";
    if (t === "weekly") {
      const gain = r.new_form - r.current_form;
      body = `<div class="stats">${stat("New weekly form", num(r.new_form), `${gain >= 0 ? "▲ +" : "▼ "}${num(gain)} vs current`, "hero")}${stat("Current form", num(r.current_form))}${stat("New salary", money(r.new_salary))}</div>
        <div class="two-col"><div><h4>Trades</h4><p style="margin-top:8px">${tags(r.substitutions_out, "out")}</p><p style="margin-top:8px">${tags(r.substitutions_in, "in")}</p></div></div>
        <h4 class="section-title">New team</h4>${courts(r.new_team)}${schedDetails("Weekly schedule", r.weekly_sched)}`;
    } else if (t === "biweekly") {
      const wk = (w, n) => `<div class="card" style="margin:0"><h3>${icon("calendar")} Week ${n}</h3>
        <div class="stats" style="margin-top:10px">${stat("New form", num(w.new_form), `current ${num(w.current_form)}`)}${stat("Salary", money(w.salary))}</div>
        ${Array.isArray(w.subs) ? subList({ num_subs: w.subs.length, substitution_plan: { subs: w.subs } }, false) : `<p>${tags(w.substitutions_out, "out")}</p><p style="margin-top:6px">${tags(w.substitutions_in, "in")}</p>`}${courts(w.new_team)}${schedDetails(`Week ${n} schedule`, w.weekly_sched)}</div>`;
      const [b1, b2] = S.subWeights || [1, 1], plain = b1 === 1 && b2 === 1;
      body = `<div class="stats">${plain ? stat("Total bi-weekly form", num(r.total_biweekly_form), "week 1 + week 2", "hero")
        : stat("Weighted total", num(r.weighted_total), weightNote(), "hero") + stat("Unweighted total", num(r.total_biweekly_form), "week 1 + week 2")}</div><div class="two-col">${wk(r.week1, 1)}${wk(r.week2, 2)}</div>`;
    } else {
      const late = t === "late_week_sub";
      const wallet = r.substitution_plan;
      body = `<div class="stats">${stat("Weighted score", num(r.total_score), weightNote(), "hero")}
        ${late ? stat("Week 1 combined", num(r.week1_score), `partial ${num(r.partial_week_score)} · next ${num(r.next_week_score)}`) + stat("Week after", num(r.week2_score))
               : stat("Week 1 form", num(r.week1_score)) + (r.week2_score != null ? stat("Week 2 baseline", num(r.week2_score)) : "")}
        ${stat("Team salary", money(r.new_salary), `wallet ${money(wallet.starting_wallet)} → ${money(wallet.final_wallet)}`, "", "Starting wallet and what is left after the subs")}</div>
        <h4 class="section-title">${icon("swap")} Substitutions (${r.num_subs})${late && wallet.sub_day_current_week ? ` · made on day ${wallet.sub_day_current_week}` : ""}</h4>${subList(r, late)}
        <h4 class="section-title">Final team <span class="tag ${r.legal ? "valid" : "invalid"}">${r.legal ? "✓ Valid" : "✕ Invalid"}</span></h4>${courts(r.new_team)}${schedDetails(late ? "Next week schedule" : "Weekly schedule", r.weekly_sched)}`;
    }
    const inj = S.injured && S.injured.length ? `<div style="margin-bottom:12px">${notice(`Injured on your team: ${S.injured.join(", ")}. Scored as 0 form, so the plans prefer to move them out (not forced, unlike must-trade).`, "info")}</div>` : "";
    out.innerHTML = `${head}${inj}<div class="card"><h3 style="margin-bottom:12px">${icon(t === "late_week_sub" ? "moon" : "swap")} Plan ${i + 1} of ${list.length}</h3>${body}</div>`;
  }

  /* ---------- Wildcard ---------- */
  async function fetchWildcard() {
    const out = $("#wildcard_results"); out.innerHTML = "";
    const weeks = [$("#wildcard_week1").value, $("#wildcard_week2").value, $("#wildcard_week3").value];
    await withLoader($("#btn_wildcard"), $("#loading_spinner_wildcard"), slow("Optimising wildcard teams… this may take up to 30 seconds"), async () => {
      const { data } = await API.post("/compute_wildcard", { budget: parseFloat($("#wildcard_budget").value) || 100, top_n: parseInt($("#wildcard_top_n").value) || 5,
        must_include: P.wcIn.items, must_exclude: P.wcEx.items, injured: P.wcInj.items,
        w1: parseFloat($("#wildcard_w1").value) || 0.5, w2: parseFloat($("#wildcard_w2").value) || 0.3, w3: parseFloat($("#wildcard_w3").value) || 0.2, selected_weeks: weeks });
      if (data.error) { out.innerHTML = notice(data.error); return toast(data.error, "error"); }
      S.wc = data.top_teams; S.wcWeeks = data.weeks_used || weeks; S.wcIdx = 0; renderWildcard(); showResults(out);
    });
  }
  function renderWildcard() {
    const out = $("#wildcard_results"), list = S.wc, i = S.wcIdx, r = list[i];
    if (!list.length) return (out.innerHTML = notice("No valid teams found.", "info"));
    const L = S.wcWeeks.map((w, k) => (w ? `GW${w}` : `Week ${k + 1}`));
    out.innerHTML = `${pager(i, list.length, "wc")}<div class="card"><h3 style="margin-bottom:4px">${icon("cards")} Wildcard option ${i + 1} of ${list.length}</h3><p class="small muted" style="margin-bottom:12px">Calculated using ${L.join(", ")}</p>
      <div class="stats">${stat("Weighted score", num(r.weighted_score), "", "hero")}${stat(L[0], num(r.week1_score))}${stat(L[1], num(r.week2_score))}${stat(L[2], num(r.week3_score))}
      ${stat("Team cost", money(r.team_price), `wallet left <b style="color:${r.wallet_remaining >= 0 ? "var(--in)" : "var(--out)"}">${r.wallet_remaining >= 0 ? "" : "▼ "}${money(r.wallet_remaining)}</b>`)}</div>
      ${courts(r.team)}${[1, 2, 3].map((n) => schedDetails(`${L[n - 1]} schedule`, r["week" + n + "_schedule"])).join("")}</div>`;
  }
  function calcBudget() {
    const rows = teamRows().filter((r) => !isNaN(r.salary));
    if (!rows.length) return toast("No team data found. Enter your team first.", "error");
    const total = rows.reduce((a, r) => a + r.salary, 0) + (parseFloat($("#extra_salary").value) || 0);
    $("#wildcard_budget").value = total.toFixed(1);
    toast(`Budget calculated: ${money(total)} (team + extra salary)`);
  }

  /* ---------- Weekly schedule ---------- */
  async function fetchSchedule() {
    const out = $("#weekly_schedule_results"); out.innerHTML = "";
    await withLoader($("#btn_schedule"), $("#loading_spinner_schedule"), "Building the schedule…", async () => {
      const { data } = await API.post("/print_weekly_schedule");
      if (data.error) { out.innerHTML = notice(data.error); return; }
      let tot = 0;
      for (let d = 1; d <= 7; d++) { const x = data.weekly_schedule[d]; if (x && x.length) tot += parseFloat(x[x.length - 1]["Daily Total"]) || 0; }
      out.innerHTML = `<div class="card"><div class="stats">${stat("Gameweek", data.week_number)}${stat("Total weekly form", num(tot), "", "hero")}</div>${scheduleTable(data.weekly_schedule, { subs: false })}</div>`;
    });
  }

  /* ---------- Add / edit players ---------- */
  let added = [], openAdded = new Set();
  async function loadAddedPlayers() {
    const box = $("#ap_added_list");
    const { data } = await API.get("/added_players");
    added = Array.isArray(data) ? data : [];
    if (!added.length) return (box.innerHTML = `<p class="muted">None yet</p>`);
    const f = (i, k, l, v, type = "number", step = "") => `<div class="field"><label for="ed_${i}_${k}">${l}</label><input type="${type}" id="ed_${i}_${k}" value="${esc(v ?? "")}" ${step ? `step="${step}"` : ""}></div>`;
    box.innerHTML = added.map((p, i) => `<details class="acc" data-i="${i}" ${openAdded.has(p.Player) ? "open" : ""}><summary><span><span class="badge ${posOf(p)}">${posOf(p)}</span> <strong>${esc(p.Player)}</strong> <span class="muted">${esc(p.team)} · ${money(p["$"])} · Form ${num(p.Form)} · TP ${num(p["TP."], 0)} · MP ${num(p.MP, 0)}</span>
        ${p.in_scrape ? '<span class="tag out" data-tip="Now in the scraped data, so the scraped version is used instead">scraped data used</span>' : ""}</span><span class="muted small">edit</span></summary>
      <div class="body"><div class="form-grid">${f(i, "name", "Player", p.Player, "text")}${f(i, "price", "$ (price)", p["$"], "number", "0.1")}${f(i, "form", "Form", p.Form, "number", "0.1")}${f(i, "tp", "TP.", p["TP."], "number", "1")}${f(i, "mp", "MP", p.MP, "number", "1")}
        <div class="field"><label for="ed_${i}_pos">Position</label><select id="ed_${i}_pos"><option value="front" ${p.Pos === "front" ? "selected" : ""}>front</option><option value="back" ${p.Pos === "back" ? "selected" : ""}>back</option></select></div>${f(i, "team", "Team", p.team, "text")}</div>
        <div class="row" style="margin-top:12px"><button class="btn solid" data-save-ap="${i}">Save changes</button><button class="btn" data-remove-ap="${i}">Remove</button><span id="ed_${i}_msg" class="small" style="font-weight:600;color:var(--out)"></span></div></div></details>`).join("");
    $$("details.acc", box).forEach((d) => d.addEventListener("toggle", () => { const p = added[+d.dataset.i]; if (!p) return; d.open ? openAdded.add(p.Player) : openAdded.delete(p.Player); }));
  }
  async function saveAdded(i) {
    const v = (k) => $(`#ed_${i}_${k}`).value, p = added[i];
    const { ok, data } = await API.post("/add_player", { original: p.Player, Player: v("name"), $: v("price"), Form: v("form"), "TP.": v("tp"), MP: v("mp"), Pos: v("pos"), team: v("team") });
    if (!ok || data.error) { $(`#ed_${i}_msg`).textContent = (data.error || "Could not save.").replace(/^⚠️\s*/u, ""); return; }
    openAdded.delete(p.Player); await loadAddedPlayers(); await loadTeams(); loadPool(); toast(data.message);
  }
  async function removeAdded(i) {
    const p = added[i]; openAdded.delete(p.Player);
    await API.post("/remove_added_player", { Player: p.Player }); await loadAddedPlayers(); loadPool(); toast(`${p.Player} removed.`);
  }
  async function addPlayer() {
    const msg = $("#ap_message"), g = (id) => $("#" + id).value;
    const { ok, data } = await API.post("/add_player", { Player: g("ap_player"), $: g("ap_price"), Form: g("ap_form"), "TP.": g("ap_tp"), MP: g("ap_mp"), Pos: g("ap_pos"), team: g("ap_team") });
    if (!ok || data.error) { msg.style.color = "var(--out)"; msg.textContent = (data.error || "Could not add the player.").replace(/^⚠️\s*/u, ""); return; }
    msg.style.color = "var(--in)"; msg.textContent = data.message.replace(/^✅\s*/u, ""); toast(data.message);
    ["ap_player", "ap_price", "ap_form", "ap_tp", "ap_mp", "ap_team"].forEach((id) => ($("#" + id).value = ""));
    loadAddedPlayers(); loadPool();
  }

  /* ---------- player table picker ---------- */
  const PT = { q: "", team: "", maxSal: "", minForm: "", only: false, sort: { key: "Score", dir: -1 } };
  const rosterPool = () => teamNames().map((n) => S.poolBy.get(n)).filter(Boolean);
  const isFront = (p) => p.Pos === "front";
  function whyNot(p) {   // "" when the player can be added
    const names = teamNames(), ros = rosterPool();
    if (names.includes(p.Player)) return "Already on your team";
    if (names.length >= 10) return "Your team is full (10/10)";
    if (ros.filter((r) => isFront(r) === isFront(p)).length >= 5) return `You already have 5 ${isFront(p) ? "front" : "back"} court players`;
    if (ros.filter((r) => r.team === p.team).length >= 2) return `You already have 2 players from ${p.team}`;
    return "";
  }
  function ptRows(front) {
    const q = PT.q.trim().toLowerCase(), max = parseFloat(PT.maxSal), min = parseFloat(PT.minForm), { key, dir } = PT.sort;
    return S.pool.filter((p) => isFront(p) === front && (!q || p.Player.toLowerCase().includes(q)) && (!PT.team || p.team === PT.team)
        && (isNaN(max) || p["$"] <= max) && (isNaN(min) || p.Form >= min))
      .sort((a, b) => (typeof a[key] === "string" ? a[key].localeCompare(b[key]) : a[key] - b[key]) * dir || a.Player.localeCompare(b.Player));
  }
  function renderPlayerTable() {
    const names = teamNames(), ros = rosterPool();
    $("#pt_status").innerHTML = `Team <b>${names.length}/10</b> · Front <b>${ros.filter(isFront).length}/5</b> · Back <b>${ros.filter((p) => !isFront(p)).length}/5</b>`;
    const cols = [["Player", "Player"], ["team", "Team"], ["$", "$"], ["Form", "Form"], ["Score", "Score"]];
    const head = `<thead><tr>${cols.map(([k, l]) => `<th scope="col" data-sort="${esc(k)}" tabindex="0" aria-sort="${PT.sort.key === k ? (PT.sort.dir > 0 ? "ascending" : "descending") : "none"}">${l}${PT.sort.key === k ? (PT.sort.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>`;
    $("#pt_body").innerHTML = [true, false].map((front) => {
      const rows = ptRows(front).map((p) => {
        const on = names.includes(p.Player), why = whyNot(p);
        if (PT.only && why) return "";
        return `<tr class="pt-row ${on ? "onteam" : why ? "blocked" : ""}" tabindex="0" data-name="${esc(p.Player)}" ${why ? `title="${esc(why)}" aria-disabled="true"` : ""}>
          <td>${on ? icon("check") + " " : ""}${esc(p.Player)}</td><td>${esc(p.team)}</td><td class="num">${num(p["$"])}</td><td class="num">${num(p.Form)}</td><td class="num">${num(p.Score)}</td></tr>`;
      }).join("");
      const n = ptRows(front).filter((p) => !(PT.only && whyNot(p))).length;
      return `<section class="pt-col"><h4><span class="badge ${front ? "F" : "B"}">${front ? "F" : "B"}</span> ${front ? "Front" : "Back"} court <span class="muted">(${n})</span></h4>
        <table class="pt">${head}<tbody>${rows || `<tr><td colspan="5" class="muted">No players match the filters.</td></tr>`}</tbody></table></section>`;
    }).join("");
  }
  function addFromTable(name) {
    const p = S.poolBy.get(name), msg = $("#pt_msg");
    if (!p) return;
    const why = whyNot(p);
    msg.className = "pt-msg small " + (why ? "bad" : "ok");
    if (why) { msg.textContent = `Can't add ${name}: ${why}.`; return; }
    const row = $$(".team-row").find((r) => !$(".player-input", r).value.trim());
    setRow(row, p.Player, p["$"]); updateTeamMeta();
    msg.textContent = `${name} added at ${money(p["$"])}. You can change his salary in My Team.`;
    renderPlayerTable();
  }
  function setupPlayerTable() {
    const bind = (id, key, ev = "input") => $("#" + id).addEventListener(ev, (e) => { PT[key] = e.target.type === "checkbox" ? e.target.checked : e.target.value; renderPlayerTable(); });
    bind("pt_q", "q"); bind("pt_team", "team", "change"); bind("pt_max", "maxSal"); bind("pt_min", "minForm"); bind("pt_only", "only", "change");
    $("#pt_reset").onclick = () => { Object.assign(PT, { q: "", team: "", maxSal: "", minForm: "", only: false }); ["pt_q", "pt_max", "pt_min"].forEach((i) => ($("#" + i).value = "")); $("#pt_team").value = ""; $("#pt_only").checked = false; renderPlayerTable(); };
    $("#pt_done").onclick = () => $("#player_dialog").close();
    $("#btn_browse").onclick = async () => {
      if (!S.pool.length) await loadPool();
      $("#pt_msg").textContent = ""; renderPlayerTable(); $("#player_dialog").showModal(); $("#pt_q").focus();
    };
    const body = $("#pt_body");
    const act = (el) => {
      const th = el.closest("th[data-sort]"), tr = el.closest("tr.pt-row");
      if (th) { const k = th.dataset.sort; PT.sort = { key: k, dir: PT.sort.key === k ? -PT.sort.dir : (k === "Player" || k === "team" ? 1 : -1) }; renderPlayerTable(); }
      else if (tr) addFromTable(tr.dataset.name);
    };
    body.addEventListener("click", (e) => act(e.target));
    body.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && e.target.matches("th[data-sort], tr.pt-row")) { e.preventDefault(); act(e.target); } });
  }

  /* ---------- team schedule matrix ---------- */
  async function loadMatrix() {
    const box = $("#team_matrix");
    const { ok, data } = await API.get("/team_matrix");
    if (!ok || !data.teams) { S.matrix = null; box.innerHTML = notice(data.error || "No schedule data.", "info"); return; }
    S.matrix = data; renderMatrix();
  }
  function renderMatrix() {
    const d = S.matrix, box = $("#team_matrix");
    if (!d) return;
    const mine = {};
    rosterPool().forEach((p) => (mine[p.team] = (mine[p.team] || 0) + 1));
    const total = (t) => t.plays.reduce((a, w) => a + w.filter(Boolean).length, 0);
    const mode = $("#matrix_sort").value;
    const rows = d.teams.slice().sort((a, b) => (mode === "games" ? total(b) - total(a) : mode === "mine" ? (mine[b.team] || 0) - (mine[a.team] || 0) : 0) || a.team.localeCompare(b.team));
    const day2 = DAYS.map((x) => x.slice(0, 2));
    const cell = (on, team, day) => on
      ? `<td class="on" title="${esc(team)} plays on ${day}"><span aria-hidden="true">✓</span><span class="sr-only">plays</span></td>`
      : `<td class="off" title="${esc(team)} has no game on ${day}"><span aria-hidden="true">✕</span><span class="sr-only">no game</span></td>`;
    box.innerHTML = `<div class="table-wrap"><table class="matrix"><thead>
      <tr><th rowspan="2" scope="col" class="tm">Team</th>${d.weeks.map((g) => `<th colspan="7" scope="colgroup" class="wk">GW ${esc(g)}</th>`).join("")}<th rowspan="2" scope="col" data-tip="Games per gameweek">Games</th></tr>
      <tr>${d.weeks.map(() => day2.map((x, i) => `<th scope="col" title="${DAYS[i]}">${x}</th>`).join("")).join("")}</tr></thead><tbody>
      ${rows.map((t) => `<tr class="${mine[t.team] ? "mine-row" : ""}"><th scope="row" class="tm">${esc(t.team)}${mine[t.team] ? ` <span class="mine" title="${mine[t.team]} of your players">★${mine[t.team]}</span>` : ""}</th>
        ${t.plays.map((w) => w.map((on, i) => cell(on, t.team, DAYS[i])).join("")).join("")}
        <td class="g num">${t.plays.map((w) => w.filter(Boolean).length).join(" / ")}</td></tr>`).join("")}</tbody></table></div>`;
  }

  /* ---------- init ---------- */
  const P = {};
  function init() {
    $$("[data-icon]").forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
    setupNav(); setupTheme(); buildTeamRows(); setupSettingsToggles();
    P.bestEx = ChipPicker($("#best_excl_players"), { variant: "exclude", empty: "No players excluded", placeholder: "Search a player to exclude…" });
    P.biIn = ChipPicker($("#bi_incl_players"), { variant: "include", empty: "No players forced into the team", placeholder: "Search a player to include…", mark: "✓" });
    P.biEx = ChipPicker($("#bi_excl_players"), { variant: "exclude", empty: "No players excluded", placeholder: "Search a player to exclude…" });
    P.subInj = ChipPicker($("#sub_injured"), { variant: "exclude", empty: "No injured players", placeholder: "Search an injured player…", mark: "✚" });
    P.wcIn = ChipPicker($("#wc_include"), { variant: "include", empty: "No players selected", placeholder: "Search a player…", mark: "✓" });
    P.wcEx = ChipPicker($("#wc_exclude"), { variant: "exclude", empty: "No players selected", placeholder: "Search a player…" });
    P.wcInj = ChipPicker($("#wc_injured"), { variant: "exclude", empty: "No injured players", placeholder: "Search an injured player…", mark: "✚" });
    paintChips("untradable_chips", [], "include"); paintChips("musttrade_chips", [], "exclude");

    $("#save_team").onclick = saveTeam; $("#btn_sample").onclick = loadSample;
    $("#btn_clear").onclick = () => { fillTeam([], 0); $("#team_status").textContent = ""; };
    $("#apply_weeks").onclick = applyWeeks;
    const range = $("#blend_range");
    range.addEventListener("input", () => paintBlend(100 - +range.value, +range.value));
    range.addEventListener("change", saveScoreWeights);
    $$("[data-blend]").forEach((b) => (b.onclick = () => { range.value = b.dataset.blend; paintBlend(100 - +range.value, +range.value); saveScoreWeights(); }));
    $("#matrix_sort").onchange = renderMatrix; setupPlayerTable();
    $("#btn_best_team").onclick = fetchBestTeam; $("#btn_biweekly").onclick = fetchBiweekly;
    $("#btn_subs").onclick = fetchSubs; $("#btn_untradable").onclick = chooseUntradable; $("#btn_musttrade").onclick = chooseMustTrade;
    $("#sub_type").onchange = onSubTypeChange; onSubTypeChange();
    $("#btn_wildcard").onclick = fetchWildcard; $("#btn_calc_budget").onclick = calcBudget;
    $("#btn_schedule").onclick = fetchSchedule; $("#btn_add_player").onclick = addPlayer;
    $("#biweekly_results").addEventListener("click", (e) => { const b = e.target.closest("[data-use-bi]"); if (b) useBiweekly(+b.dataset.useBi); });
    $("#ap_added_list").addEventListener("click", (e) => {
      const s = e.target.closest("[data-save-ap]"), r = e.target.closest("[data-remove-ap]");
      if (s) saveAdded(+s.dataset.saveAp); if (r) removeAdded(+r.dataset.removeAp);
    });
    $("#subs_results").addEventListener("click", (e) => {
      const b = e.target.closest("[data-sub]"), g = e.target.closest("[data-sub-go]");
      if (b) S.subIdx = Math.max(0, Math.min(S.subs.length - 1, S.subIdx + (b.dataset.sub === "next" ? 1 : -1)));
      else if (g) S.subIdx = +g.dataset.subGo; else return;
      renderSub();
    });
    $("#wildcard_results").addEventListener("click", (e) => {
      const b = e.target.closest("[data-wc]"), g = e.target.closest("[data-wc-go]");
      if (b) S.wcIdx = Math.max(0, Math.min(S.wc.length - 1, S.wcIdx + (b.dataset.wc === "next" ? 1 : -1)));
      else if (g) S.wcIdx = +g.dataset.wcGo; else return;
      renderWildcard();
    });
    $("#best_team_results").innerHTML = placeholder("trophy", "Set your salary cap and press “Get Best Team”.");
    $("#biweekly_results").innerHTML = placeholder("calendar", "Pick your options and press “Get Bi-Weekly Teams”.");
    $("#subs_results").innerHTML = placeholder("swap", "Save your team on the right, then press “Get Best Substitutions”.");
    $("#wildcard_results").innerHTML = placeholder("cards", "Set a budget and press “Find Best Wildcard Teams”.");
    $("#weekly_schedule_results").innerHTML = placeholder("table", "Save your team, then press “Show weekly schedule”.");

    if (window.DEMO_MODE || window.STATIC_DEMO) { if (window.STATIC_DEMO) $("#demo_badge_js").hidden = false; }
    Promise.all([loadWeeks(), loadTeams(), loadScoreWeights(), loadPool()]).catch((e) => toast("Could not load initial data: " + e.message, "error"));
    document.addEventListener("click", (e) => { const d = $("#blend_pop"); if (d && d.open && !d.contains(e.target)) d.open = false; });
  }
  window.addEventListener("DOMContentLoaded", () => { window.FM_READY ? window.FM_READY.then(init) : init(); });
})();
