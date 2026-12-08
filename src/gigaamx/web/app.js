"use strict";

const PHASES = ["Подготовка", "Диаризация", "Очистка", "Распознавание", "Выравнивание"];
const BACKCHANNELS = [["compact", "Вставкой"], ["drop", "Убрать"], ["keep", "Оставить"]];
const SPEAKER_CHOICES = [[null, "Авто"], [1, "1"], [2, "2"], [3, "3"], [4, "4"], [5, "5"], [6, "6"]];
const native = Boolean(window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.gigaamx);

const $ = (sel) => document.querySelector(sel);
const state = {
  env: null,
  jobs: [],
  selected: null, // id
  job: null, // полный вид выбранной расшифровки
  progress: {}, // id → {phase, percent, done: {name: {seconds, cached}}}
  query: "",
  matchIndex: 0,
  playingIndex: -1,
  tuning: false,
  voices: { enabled: false, profiles: [] },
};

// ---------- утилиты ----------

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const num = (x, d = 1) => x.toFixed(d).replace(".", ",");

function plural(n, one, few, many) {
  const a = n % 10, b = n % 100;
  if (a === 1 && b !== 11) return one;
  if (a >= 2 && a <= 4 && (b < 12 || b > 14)) return few;
  return many;
}

function fmtDuration(s) {
  if (s == null) return "";
  s = Math.round(s);
  if (s < 60) return `${s} с`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m} мин`;
  return `${Math.floor(m / 60)} ч ${m % 60} мин`;
}

function fmtClock(s) {
  s = Math.floor(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  const mm = String(m).padStart(h ? 2 : 1, "0"), ss = String(sec).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function fmtDate(ts) {
  const d = new Date(ts * 1000), now = new Date();
  if (d.toDateString() === now.toDateString()) return d.toLocaleTimeString("ru", { hour: "2-digit", minute: "2-digit" });
  return d.toLocaleDateString("ru", { day: "numeric", month: "short" });
}

async function api(method, url, body) {
  const opts = { method, headers: {} };
  if (method !== "GET") opts.headers["X-Gigaamx"] = "1";
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* не JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.status === 204 ? null : res.json();
}

let toastTimer;
function toast(text, action) {
  const el = $("#toast");
  el.innerHTML = `<span>${esc(text)}</span>`;
  if (action) {
    const b = document.createElement("button");
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.hidden = true; };
    el.append(b);
  }
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, action ? 6000 : 2500);
}

function show(view) {
  for (const id of ["start", "setup", "job"]) $(`#view-${id}`).hidden = id !== view;
}

// ---------- имена и цвета спикеров ----------

function speakerOrder() {
  return (state.job?.transcript?.speakers || []).map((s) => s.label);
}
function nameOf(label) {
  return (state.job?.names || {})[label] || label;
}
function colorOf(label) {
  const i = speakerOrder().indexOf(label);
  return `var(--c${(i < 0 ? 0 : i) % 8})`;
}

// ---------- история ----------

function jobSub(j) {
  if (j.status === "queued") return ["В очереди", "run"];
  if (j.status === "running") {
    const p = state.progress[j.id];
    const pct = p && p.percent != null ? ` ${Math.round(p.percent)}%` : "";
    return [`${p?.phase || "Запуск"}${pct}`, "run"];
  }
  if (j.status === "error") return ["Ошибка", "err"];
  const parts = [fmtDuration(j.duration)];
  if (j.speakers) parts.push(`${j.speakers} ${plural(j.speakers, "спикер", "спикера", "спикеров")}`);
  parts.push(fmtDate(j.created));
  return [parts.filter(Boolean).join(" · "), ""];
}

function renderHistory() {
  const ul = $("#history");
  ul.innerHTML = "";
  for (const j of state.jobs) {
    const li = document.createElement("li");
    li.dataset.id = j.id;
    li.className = j.id === state.selected ? "active" : "";
    const [sub, cls] = jobSub(j);
    li.innerHTML = `<span class="title">${esc(j.title)}</span><span class="sub ${cls}">${esc(sub)}</span>
      <button class="del" type="button" aria-label="Удалить">✕</button>`;
    li.onclick = (e) => {
      if (e.target.closest(".del")) return;
      openJob(j.id);
    };
    li.querySelector(".del").onclick = (e) => askDelete(e, li, j);
    ul.append(li);
  }
}

function askDelete(e, li, job) {
  e.stopPropagation();
  const btn = li.querySelector(".del");
  if (!li.classList.contains("confirm")) {
    li.classList.add("confirm");
    btn.textContent = "Удалить";
    const reset = () => { li.classList.remove("confirm"); btn.textContent = "✕"; };
    li.addEventListener("mouseleave", reset, { once: true });
    setTimeout(reset, 4000);
    return;
  }
  api("DELETE", `/api/jobs/${job.id}`).catch((err) => toast(err.message));
}

function upsertJob(summary) {
  const i = state.jobs.findIndex((j) => j.id === summary.id);
  if (i >= 0) state.jobs[i] = summary;
  else state.jobs.unshift(summary);
  state.jobs.sort((a, b) => b.created - a.created);
}

async function loadJobs() {
  state.jobs = await api("GET", "/api/jobs");
  renderHistory();
}

// ---------- открытие расшифровки ----------

async function openJob(id) {
  state.selected = id;
  localStorage.setItem("gigaamx.selected", id);
  renderHistory();
  try {
    state.job = await api("GET", `/api/jobs/${id}`);
  } catch (err) {
    toast(err.message);
    return showStart();
  }
  if (state.job.live) {
    const p = (state.progress[id] ||= { done: {} });
    Object.assign(p, state.job.live, { done: { ...state.job.live.done, ...p.done } });
  }
  state.query = "";
  $("#search").value = "";
  renderJob(true);
}

function showStart() {
  state.selected = null;
  state.job = null;
  localStorage.removeItem("gigaamx.selected");
  renderHistory();
  if (state.env && !state.env.ready) return renderSetup();
  show("start");
}

function renderJob(fresh = false) {
  const job = state.job;
  if (!job) return;
  show("job");
  $("#job-title").textContent = job.title;
  const meta = [];
  if (job.duration) meta.push(fmtDuration(job.duration));
  if (job.speakers) meta.push(`${job.speakers} ${plural(job.speakers, "спикер", "спикера", "спикеров")}`);
  meta.push(fmtDate(job.created));
  if (!job.source_exists) meta.push("исходный файл перемещён");
  $("#job-meta").textContent = meta.join(" · ");

  const done = job.status === "done" && job.transcript;
  $("#job-tools").hidden = !done;
  $("#job-body").hidden = !done;
  $("#job-progress").hidden = !(job.status === "queued" || job.status === "running");
  $("#job-error").hidden = job.status !== "error";
  $("#player").hidden = !done;

  if (job.status === "error") $("#job-error-text").textContent = job.error || "";
  if (!done) {
    renderPhases();
    return;
  }
  if (fresh) {
    const audio = $("#audio");
    audio.pause();
    audio.src = `/api/jobs/${job.id}/audio`;
    state.playingIndex = -1;
  }
  renderFeed();
  renderInspector();
}

// ---------- ход расшифровки ----------

function renderPhases() {
  const p = state.progress[state.selected] || { done: {} };
  const current = PHASES.indexOf(p.phase);
  const ol = $("#phases");
  ol.innerHTML = "";
  PHASES.forEach((name, i) => {
    const li = document.createElement("li");
    const doneInfo = p.done?.[name];
    let cls = "phase", right = "";
    if (doneInfo) {
      cls += " done";
      right = doneInfo.cached ? "из кэша" : `${num(doneInfo.seconds)} с`;
    } else if (i === current && p.state !== "end") {
      cls += " active";
      right = p.percent != null ? `${Math.round(p.percent)}%` : "";
    } else if (current > i) {
      cls += " skipped";
    }
    li.className = cls;
    li.innerHTML = `<span class="icon"></span><span>${name}</span><span class="secs">${right}</span>`;
    if (cls.includes("active") && p.percent != null) {
      li.insertAdjacentHTML("beforeend", `<div class="bar"><span style="width:${p.percent}%"></span></div>`);
    }
    ol.append(li);
  });
}

// ---------- лента ----------

let matchSeq = 0;
function matchRanges(text) {
  if (!state.query) return [];
  const re = new RegExp(state.query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
  return [...text.matchAll(re)].map((m) => [m.index, m.index + m[0].length, matchSeq++]);
}

// кусок общей строки с позиции offset: <mark> там, где он пересекается с найденным
function marked(text, offset, ranges) {
  let out = "", pos = 0;
  for (const [a, b, id] of ranges) {
    const s = Math.max(a - offset, pos), e = Math.min(b - offset, text.length);
    if (e <= s) continue;
    out += esc(text.slice(pos, s)) + `<mark data-m="${id}">${esc(text.slice(s, e))}</mark>`;
    pos = e;
  }
  return out + esc(text.slice(pos));
}

function partHTML(p) {
  if (p.aside) return `<span class="aside">(${esc(nameOf(p.aside))}: ${marked(p.t, 0, matchRanges(p.t))})</span>`;
  const ranges = matchRanges(p.w.map((w) => w[0]).join(" "));
  const doubt = state.job.transcript.doubt ?? 0;
  let offset = 0;
  return p.w.map(([t, s, e, c]) => {
    const cls = c != null && c < doubt ? "w doubt" : "w";
    const html = `<span class="${cls}" data-s="${s}" data-e="${e}">${marked(t, offset, ranges)}</span>`;
    offset += t.length + 1;
    return html;
  }).join(" ");
}

const editable = () => Boolean(state.job?.transcript?.report?.labels) && !state.job.settings.stereo_split;

function renderFeed() {
  const t = state.job.transcript;
  const feed = $("#feed");
  if (!t.utterances.length) {
    feed.innerHTML = `<p class="feed-empty">В записи не нашлось речи.</p>`;
    return;
  }
  matchSeq = 0;
  feed.classList.toggle("editable", editable());
  feed.innerHTML = t.utterances.map((u, i) => `<div class="utt${i === state.playingIndex ? " playing" : ""}" data-i="${i}">
      <button class="time" type="button" data-t="${u.start}">${fmtClock(u.start)}</button>
      <button class="who" type="button" style="color:${colorOf(u.speaker)}"${editable() ? "" : " disabled"}>${esc(nameOf(u.speaker))}</button>
      <div class="text">${u.parts.map(partHTML).join(" ")}</div></div>`).join("");
  updateMatches(false);
}

function updateMatches(scroll = true) {
  const marks = [...document.querySelectorAll("#feed mark")];
  const ids = [...new Set(marks.map((m) => m.dataset.m))];
  const count = $("#search-count");
  if (!state.query) { count.textContent = ""; return; }
  if (!ids.length) { count.textContent = "нет"; return; }
  state.matchIndex = ((state.matchIndex % ids.length) + ids.length) % ids.length;
  const cur = ids[state.matchIndex];
  marks.forEach((m) => m.classList.toggle("current", m.dataset.m === cur));
  count.textContent = `${state.matchIndex + 1} из ${ids.length}`;
  if (scroll) marks.find((m) => m.dataset.m === cur).scrollIntoView({ block: "center", behavior: "smooth" });
}

$("#search").addEventListener("input", (e) => {
  state.query = e.target.value.trim();
  state.matchIndex = 0;
  renderFeed();
  updateMatches(true);
});
$("#search").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    state.matchIndex += e.shiftKey ? -1 : 1;
    updateMatches(true);
  } else if (e.key === "Escape") {
    e.target.value = "";
    state.query = "";
    renderFeed();
    e.target.blur();
  }
});

function seek(t) {
  const audio = $("#audio");
  audio.currentTime = Number(t);
  audio.play().catch(() => {});
}

$("#feed").addEventListener("click", (e) => {
  const b = e.target.closest(".time");
  if (b) return seek(b.dataset.t);
  if (!editable()) return;
  const utts = state.job.transcript.utterances;
  const who = e.target.closest(".who");
  if (who) {
    const u = utts[Number(who.closest(".utt").dataset.i)];
    openMoveMenu({ start: u.start, end: u.end, from: u.speaker, title: "Чья реплика?" }, who.getBoundingClientRect());
    return;
  }
  const w = e.target.closest(".w.doubt");
  if (!w || !window.getSelection().isCollapsed) return;
  // сомнительные слова подряд — одним куском
  let a = w, z = w;
  while (a.previousElementSibling?.classList.contains("doubt")) a = a.previousElementSibling;
  while (z.nextElementSibling?.classList.contains("doubt")) z = z.nextElementSibling;
  const range = document.createRange();
  range.setStartBefore(a);
  range.setEndAfter(z);
  const sel = window.getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
  const u = utts[Number(w.closest(".utt").dataset.i)];
  openMoveMenu({ start: Number(a.dataset.s), end: Number(z.dataset.e), from: u.speaker, title: "Чьи слова?" }, range.getBoundingClientRect());
});

$("#feed").addEventListener("mouseup", () => {
  if (!editable()) return;
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return;
  const words = [...document.querySelectorAll("#feed .w")].filter((w) => sel.containsNode(w, true));
  if (!words.length) return;
  const utts = new Set(words.map((w) => w.closest(".utt").dataset.i));
  const u = utts.size === 1 ? state.job.transcript.utterances[Number([...utts][0])] : null;
  openMoveMenu(
    { start: Number(words[0].dataset.s), end: Number(words.at(-1).dataset.e), from: u?.speaker, title: "Чьи слова?" },
    sel.getRangeAt(0).getBoundingClientRect(),
  );
});

// ---------- правки: перенос, слияние, отмена ----------

const moveMenu = $("#move-menu"), speakerMenu = $("#speaker-menu");
let moveTarget = null;

const editsOf = () => state.job?.settings?.edits || [];
const rawLabel = (label) => state.job.transcript.report.labels?.[label] || label;

function newLabel() {
  const used = [...Object.values(state.job.transcript.report.labels || {}), ...editsOf().map((e) => e.to || "")]
    .filter((x) => x.startsWith("NEW_"))
    .map((x) => Number(x.slice(4)));
  return `NEW_${Math.max(0, ...used) + 1}`;
}

function place(menu, rect) {
  menu.hidden = false;
  const w = menu.offsetWidth, h = menu.offsetHeight;
  const x = Math.min(rect.left, window.innerWidth - w - 8);
  const y = rect.bottom + 6 + h > window.innerHeight ? rect.top - h - 6 : rect.bottom + 6;
  menu.style.left = `${Math.max(8, x)}px`;
  menu.style.top = `${Math.max(8, y)}px`;
  menu.querySelector("button")?.focus({ preventScroll: true });
}

function closeMenus() {
  moveMenu.hidden = true;
  speakerMenu.hidden = true;
}

function speakerItem(label, attr) {
  return `<button role="menuitem" ${attr}="${esc(label)}"><span class="dot" style="background:${colorOf(label)}"></span>${esc(nameOf(label))}</button>`;
}

function openMoveMenu(target, rect) {
  closeMenus();
  moveTarget = target;
  const others = speakerOrder().filter((l) => l !== target.from);
  moveMenu.innerHTML = `<p class="menu-title">${esc(target.title)}</p>`
    + others.map((l) => speakerItem(l, "data-to")).join("")
    + `<button role="menuitem" data-to="">Новый говорящий</button>`;
  place(moveMenu, rect);
}

moveMenu.addEventListener("click", (e) => {
  const b = e.target.closest("[data-to]");
  if (!b) return;
  const edit = { op: "move", start: moveTarget.start, end: moveTarget.end, to: b.dataset.to ? rawLabel(b.dataset.to) : newLabel() };
  if (moveTarget.from) edit.from = rawLabel(moveTarget.from);
  closeMenus();
  window.getSelection().removeAllRanges();
  saveEdits([...editsOf(), edit]);
});

function openSpeakerMenu(label, rect) {
  closeMenus();
  const items = [];
  if (editable()) {
    const others = speakerOrder().filter((l) => l !== label);
    if (others.length) items.push(`<p class="menu-title">Слить с</p>`, ...others.map((l) => speakerItem(l, "data-merge")));
  }
  if (state.voices.enabled && (state.job.names || {})[label]) {
    if (items.length) items.push("<hr>");
    items.push(`<button role="menuitem" data-remember>Запомнить голос</button>`);
  }
  if (!items.length) return;
  speakerMenu.dataset.label = label;
  speakerMenu.innerHTML = items.join("");
  place(speakerMenu, rect);
}

speakerMenu.addEventListener("click", (e) => {
  const label = speakerMenu.dataset.label;
  const merge = e.target.closest("[data-merge]");
  const remember = e.target.closest("[data-remember]");
  if (!merge && !remember) return;
  closeMenus();
  if (merge) saveEdits([...editsOf(), { op: "merge", source: rawLabel(label), target: rawLabel(merge.dataset.merge) }]);
  else rememberVoice(label);
});

document.addEventListener("mousedown", (e) => {
  if (!moveMenu.contains(e.target) && !speakerMenu.contains(e.target)) closeMenus();
});
$("#feed").addEventListener("scroll", closeMenus, { passive: true });

function saveEdits(edits) {
  return recompute(() => api("PUT", `/api/jobs/${state.job.id}/edits`, { edits }));
}
$("#edits-undo").addEventListener("click", () => saveEdits(editsOf().slice(0, -1)));
$("#edits-reset").addEventListener("click", () => saveEdits([]));

$("#audio").addEventListener("timeupdate", () => {
  const utts = state.job?.transcript?.utterances;
  if (!utts) return;
  const t = $("#audio").currentTime;
  let lo = 0, hi = utts.length - 1, idx = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (utts[mid].start <= t) { idx = mid; lo = mid + 1; } else hi = mid - 1;
  }
  if (idx >= 0 && t > utts[idx].end + 1.5) idx = -1;
  if (idx === state.playingIndex) return;
  document.querySelector(`.utt[data-i="${state.playingIndex}"]`)?.classList.remove("playing");
  document.querySelector(`.utt[data-i="${idx}"]`)?.classList.add("playing");
  state.playingIndex = idx;
});
$("#audio").addEventListener("error", () => { $("#player").hidden = true; });

// ---------- спикеры и пересчёт ----------

function suggestionsFor(label) {
  if ((state.job.names || {})[label]) return [];
  const r = state.job.transcript.report || {};
  const out = (r.voice_matches || []).filter((m) => m.speaker === label).map((m) => ({ name: m.name }));
  for (const x of r.name_suggestions || []) {
    if (x.speaker === label && !out.some((o) => o.name === x.name)) out.push(x);
  }
  return out;
}

function renderInspector() {
  const job = state.job, t = job.transcript;
  $("#speakers").innerHTML = t.speakers.map((s) => {
    const sug = suggestionsFor(s.label).map((x) => `<div class="suggest">
        <button class="accept" type="button" data-name="${esc(x.name)}" aria-label="Назвать: ${esc(x.name)}">${esc(x.name)}</button>
        ${x.quote
          ? `<button class="evidence" type="button" data-t="${x.start}" title="${esc(x.quote)}">«${esc(x.quote)}»</button>`
          : `<span class="evidence">по голосу</span>`}
      </div>`).join("");
    return `
    <li class="speaker" data-label="${esc(s.label)}">
      <span class="dot" style="background:${colorOf(s.label)}"></span>
      <input value="${esc(nameOf(s.label))}" data-label="${esc(s.label)}" aria-label="Имя: ${esc(s.label)}" spellcheck="false">
      <span class="share">${Math.round(s.share * 100)}%</span>
      <button class="more" type="button" aria-haspopup="menu" aria-label="Действия: ${esc(nameOf(s.label))}"${editable() || state.voices.enabled ? "" : " hidden"}>⋯</button>
      <span class="meter"><span style="width:${(s.share * 100).toFixed(1)}%;background:${colorOf(s.label)}"></span></span>
      ${sug}
    </li>`;
  }).join("");

  const r = t.report || {};
  const notes = [];
  for (const m of r.merges || []) {
    const why = m.method === "голос" ? `голос похож (${num(m.similarity, 2)})` : "по соседним репликам";
    notes.push(`Лишний голос слит со спикером «${nameOf(m.target)}»: ${why}, ${fmtDuration(m.duration)} речи`);
  }
  if (r.speakers_raw && r.speakers_final && r.speakers_raw !== r.speakers_final && !(r.merges || []).length) {
    notes.push(`Найдено ${r.speakers_raw}, в диалоге ${r.speakers_final}`);
  }
  for (const n of r.notes || []) notes.push(n);
  $("#merges").innerHTML = notes.map((n) => `<p>${esc(n)}</p>`).join("");

  const edits = editsOf();
  $("#edits-line").hidden = !edits.length;
  $("#edits-count").textContent = `Правок: ${edits.length}`;

  $("#match-voices").hidden = !(state.voices.enabled && state.voices.profiles.length && !(r.voice_matches || []).length && !job.settings.stereo_split);

  renderSummary(r.summary);

  const s = job.settings;
  const hint = job.settings.stereo_split ? null : r.speaker_hint;
  const mark = (v) => (v == null || !hint ? "" : v === hint.likely ? "likely" : v === hint.possible ? "possible" : "");
  segmented($("#seg-speakers"), SPEAKER_CHOICES, s.num_speakers ?? null, (v) => tune({ num_speakers: v }), mark);
  segmented($("#seg-backchannels"), BACKCHANNELS, s.backchannels, (v) => tune({ backchannels: v }));
  $("#preset").value = s.preset;
  $("#stereo").setAttribute("aria-checked", String(Boolean(s.stereo_split)));
  renderVoices();
}

function renderSummary(sum) {
  const items = [];
  const pair = (x) => `${esc(nameOf(x.who))} → ${esc(nameOf(x.whom))}: ${x.count}`;
  if (sum?.interruptions?.length) items.push(`<li><span class="k">Перебивания:</span> ${sum.interruptions.slice(0, 2).map(pair).join("; ")}</li>`);
  if (sum?.backchannels?.length) items.push(`<li><span class="k">Поддакивания:</span> ${sum.backchannels.slice(0, 2).map(pair).join("; ")}</li>`);
  if (sum?.longest && sum.longest.seconds >= 30) {
    const l = sum.longest;
    items.push(`<li><span class="k">Самый длинный монолог:</span> ${esc(nameOf(l.speaker))}, <button type="button" data-t="${l.start}">${fmtDuration(l.seconds)} с ${fmtClock(l.start)}</button></li>`);
  }
  $("#summary").innerHTML = items.join("");
  $("#summary").hidden = $("#summary-title").hidden = !items.length;
}
$("#summary").addEventListener("click", (e) => {
  const b = e.target.closest("[data-t]");
  if (b) seek(b.dataset.t);
});

const HINT_TITLE = { likely: "по голосам скорее всего", possible: "по голосам возможно" };

function segmented(el, choices, value, onPick, mark = () => "") {
  el.innerHTML = "";
  for (const [v, label] of choices) {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(v === value));
    b.textContent = label;
    const hint = mark(v);
    if (hint) {
      b.dataset.hint = hint;
      b.title = HINT_TITLE[hint];
      b.setAttribute("aria-label", `${label}, ${HINT_TITLE[hint]}`);
    }
    b.onclick = () => { if (v !== value) onPick(v); };
    el.append(b);
  }
}

$("#speakers").addEventListener("change", (e) => saveName(e.target));
$("#speakers").addEventListener("click", (e) => {
  const li = e.target.closest(".speaker");
  if (!li) return;
  const accept = e.target.closest(".accept");
  const evidence = e.target.closest("button.evidence");
  const more = e.target.closest(".more");
  if (accept) {
    const input = li.querySelector("input");
    input.value = accept.dataset.name;
    saveName(input);
  } else if (evidence) seek(evidence.dataset.t);
  else if (more) openSpeakerMenu(li.dataset.label, more.getBoundingClientRect());
});
$("#speakers").addEventListener("keydown", (e) => {
  if (e.key === "Enter") e.target.blur();
  if (e.key === "Escape") { e.target.value = nameOf(e.target.dataset.label); e.target.blur(); }
});

async function saveName(input) {
  const label = input.dataset.label;
  const names = { ...state.job.names, [label]: input.value.trim() };
  try {
    const res = await api("PUT", `/api/jobs/${state.job.id}/names`, { names });
    state.job.names = res.names;
    input.value = nameOf(label);
    renderFeed();
    renderInspector();
  } catch (err) { toast(err.message); }
}

$("#preset").addEventListener("change", (e) => tune({ preset: e.target.value }));
$("#stereo").addEventListener("click", () => tune({ stereo_split: !state.job.settings.stereo_split }));

async function recompute(request) {
  if (state.tuning || !state.job) return null;
  const id = state.job.id;
  const status = $("#tune-status");
  state.tuning = true;
  document.querySelector(".inspector").classList.add("busy");
  status.className = "tune-status";
  status.textContent = "Пересчитываем…";
  try {
    const view = await request();
    if (state.selected !== id) return null;
    state.job = view;
    upsertJob(view);
    renderHistory();
    renderJob();
    status.textContent = view.tuned_in < 0.1 ? "Пересчитано" : `Пересчитано за ${num(view.tuned_in)} с`;
    return view;
  } catch (err) {
    status.className = "tune-status err";
    status.textContent = err.message;
    renderInspector();
    return null;
  } finally {
    state.tuning = false;
    document.querySelector(".inspector").classList.remove("busy");
  }
}

async function tune(change) {
  if (!state.job) return;
  const before = { ...state.job.settings };
  const settings = { ...before, ...change };
  delete settings.edits;
  const view = await recompute(() => api("POST", `/api/jobs/${state.job.id}/tune`, settings));
  if (view?.edits_dropped) {
    toast(`Правки сброшены: ${view.edits_dropped}`, {
      label: "Вернуть",
      run: async () => {
        const { edits, ...old } = before;
        if (await recompute(() => api("POST", `/api/jobs/${state.job.id}/tune`, old))) saveEdits(edits);
      },
    });
  }
}

// ---------- голоса ----------

async function loadVoices() {
  try { state.voices = await api("GET", "/api/voices"); } catch { /* окно работает и без голосов */ }
}

function renderVoices() {
  const v = state.voices;
  $("#voices").setAttribute("aria-checked", String(v.enabled));
  $("#voices-line").hidden = !v.profiles.length;
  const n = v.profiles.length;
  $("#voices-count").textContent = `Сохранено ${n} ${plural(n, "голос", "голоса", "голосов")}`;
}

$("#voices").addEventListener("click", async () => {
  try {
    state.voices = await api("PUT", "/api/voices", { enabled: !state.voices.enabled });
    renderInspector();
  } catch (err) { toast(err.message); }
});

$("#voices-forget").addEventListener("click", async (e) => {
  const b = e.target;
  if (!b.classList.contains("confirm")) {
    b.classList.add("confirm");
    b.textContent = "Точно забыть?";
    setTimeout(() => { b.classList.remove("confirm"); b.textContent = "Забыть все"; }, 4000);
    return;
  }
  try {
    state.voices = await api("DELETE", "/api/voices");
    toast("Голоса удалены");
    renderInspector();
  } catch (err) { toast(err.message); }
});

async function rememberVoice(label) {
  try {
    state.voices = await api("POST", `/api/jobs/${state.job.id}/voices`, { speaker: label, name: nameOf(label) });
    toast(`Голос «${nameOf(label)}» сохранён на этом Mac`);
    renderInspector();
  } catch (err) { toast(err.message); }
}

$("#match-voices").addEventListener("click", async () => {
  const view = await recompute(() => api("POST", `/api/jobs/${state.job.id}/voices/match`));
  if (view && !(view.transcript.report.voice_matches || []).length) toast("Знакомых голосов нет");
});

// ---------- копирование и экспорт ----------

$("#copy").addEventListener("click", async () => {
  try {
    await api("POST", `/api/jobs/${state.job.id}/copy`, { format: "txt" });
    toast("Текст скопирован");
  } catch (err) { toast(err.message); }
});

const exportMenu = $("#export-menu");
$("#export").addEventListener("click", (e) => {
  e.stopPropagation();
  exportMenu.hidden = !exportMenu.hidden;
  $("#export").setAttribute("aria-expanded", String(!exportMenu.hidden));
});
document.addEventListener("click", () => { exportMenu.hidden = true; });
exportMenu.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-format]");
  if (!b) return;
  try {
    const { path } = await api("POST", `/api/jobs/${state.job.id}/export`, { format: b.dataset.format });
    const name = path.split("/").pop();
    toast(`Сохранено в «Загрузки»: ${name}`, {
      label: "Показать",
      run: () => api("POST", "/api/reveal", { path }).catch(() => {}),
    });
  } catch (err) { toast(err.message); }
});

$("#retry").addEventListener("click", async () => {
  try {
    const summary = await api("POST", `/api/jobs/${state.job.id}/retry`);
    upsertJob(summary);
    state.progress[summary.id] = { done: {} };
    openJob(summary.id);
  } catch (err) { toast(err.message); }
});

// ---------- добавление записей ----------

async function openPaths(paths) {
  hideOverlay();
  if (!paths || !paths.length) return;
  if (!(await ensureEnv())?.ready) return renderSetup();
  try {
    const jobs = await api("POST", "/api/jobs", { paths });
    jobs.forEach(upsertJob);
    renderHistory();
    openJob(jobs[0].id);
  } catch (err) { toast(err.message); }
}
window.gigaamxOpenPaths = openPaths; // из нативного окна: перетаскивание, Dock, «Открыть с помощью»
window.gigaamxDragEnd = () => hideOverlay();

function uploadFile(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const status = $("#upload-status");
    xhr.open("POST", `/api/upload?name=${encodeURIComponent(file.name)}`);
    xhr.setRequestHeader("X-Gigaamx", "1");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) status.textContent = `Загружаем ${file.name}: ${Math.round((100 * e.loaded) / e.total)}%`;
    };
    xhr.onload = () => {
      if (xhr.status < 300) resolve(JSON.parse(xhr.responseText));
      else reject(new Error(xhr.responseText || xhr.statusText));
    };
    xhr.onerror = () => reject(new Error("Не удалось передать файл"));
    status.hidden = false;
    status.textContent = `Загружаем ${file.name}…`;
    xhr.send(file);
  });
}

async function uploadFiles(files) {
  hideOverlay();
  if (!files.length) return;
  if (!(await ensureEnv())?.ready) return renderSetup();
  show("start");
  let first = null;
  for (const f of files) {
    try {
      const summary = await uploadFile(f);
      upsertJob(summary);
      first ||= summary.id;
    } catch (err) { toast(err.message); }
  }
  $("#upload-status").hidden = true;
  renderHistory();
  if (first) openJob(first);
}

function pickFiles() {
  if (native) window.webkit.messageHandlers.gigaamx.postMessage({ type: "pick" });
  else $("#file-input").click();
}
$("#pick").addEventListener("click", pickFiles);
$("#new").addEventListener("click", showStart);
$("#file-input").addEventListener("change", (e) => { uploadFiles([...e.target.files]); e.target.value = ""; });

let dragDepth = 0;
function hideOverlay() {
  dragDepth = 0;
  $("#drop-overlay").hidden = true;
  $("#dropzone").classList.remove("over");
}
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth += 1;
  if ($("#view-start").hidden) $("#drop-overlay").hidden = false;
  else $("#dropzone").classList.add("over");
});
window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("dragleave", () => { dragDepth -= 1; if (dragDepth <= 0) hideOverlay(); });
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  uploadFiles([...e.dataTransfer.files]);
});

// ---------- настройка: ffmpeg и модели ----------

let envLoaded = null; // окно может получить файл из Dock раньше, чем узнает, готовы ли модели
function loadEnv() {
  envLoaded = api("GET", "/api/env").then((env) => (state.env = env));
  return envLoaded;
}
async function ensureEnv() {
  try { await (envLoaded || loadEnv()); } catch { /* покажем ошибку при запросе */ }
  return state.env;
}

function renderSetup() {
  const env = state.env;
  show("setup");
  const ff = $("#step-ffmpeg");
  ff.classList.toggle("done", env.ffmpeg);
  ff.querySelector(".step-body").innerHTML = env.ffmpeg
    ? `<p class="ok">Установлен</p>`
    : `<p>Нужен для чтения аудио и видео. Установите в Терминале:</p>
       <div class="code-row"><code class="code">brew install ffmpeg</code>
       <button id="ffmpeg-check" class="btn" type="button">Проверить снова</button></div>`;
  $("#ffmpeg-check")?.addEventListener("click", refreshEnv);

  const needGated = env.gated.length > 0;
  $("#step-access").hidden = !needGated;
  $("#step-token").hidden = !needGated;
  $("#gated-links").innerHTML = env.gated
    .map((u) => `<li><a href="${esc(u)}" target="_blank" rel="noreferrer">${esc(u.replace("https://huggingface.co/", ""))}</a></li>`)
    .join("");
  $("#token-saved").hidden = !env.token_saved;

  const dl = $("#download");
  dl.hidden = env.missing.length === 0;
  dl.textContent = `Скачать модели · ${env.download_mb >= 1000 ? num(env.download_mb / 1000) + " ГБ" : env.download_mb + " МБ"}`;
}

async function refreshEnv() {
  await loadEnv();
  if (state.env.ready) {
    toast("Всё готово: можно расшифровывать");
    return state.selected ? openJob(state.selected) : showStart();
  }
  renderSetup();
}

$("#download").addEventListener("click", async () => {
  $("#download").disabled = true;
  $("#download-problems").hidden = true;
  try {
    const token = $("#token").value.trim() || null;
    renderDownload(await api("POST", "/api/models/download", { token }));
  } catch (err) {
    $("#download").disabled = false;
    toast(err.message);
  }
});

function renderDownload(d) {
  const box = $("#download-progress");
  if (d.status === "running") {
    box.hidden = false;
    $("#download").disabled = true;
    const pct = d.total_mb ? Math.min(100, (100 * d.done_mb) / d.total_mb) : 0;
    box.querySelector(".bar span").style.width = `${pct}%`;
    box.querySelector(".hint").textContent = `${d.done_mb} из ${d.total_mb} МБ${d.current ? " · " + d.current : ""}`;
    return;
  }
  box.hidden = true;
  $("#download").disabled = false;
  if (d.status === "error") {
    const pre = $("#download-problems");
    pre.textContent = d.problems.join("\n\n");
    pre.hidden = false;
    loadEnv().then(renderSetup);
  } else if (d.status === "done") {
    $("#token").value = "";
    refreshEnv();
  }
}

// ---------- события сервера ----------

function connectEvents() {
  const es = new EventSource("/api/events");
  es.addEventListener("hello", () => loadJobs().catch(() => {}));
  es.addEventListener("job", (e) => {
    const { job } = JSON.parse(e.data);
    upsertJob(job);
    renderHistory();
    if (job.id === state.selected && state.job && state.job.status !== job.status && !state.tuning) openJob(job.id);
  });
  es.addEventListener("progress", (e) => {
    const ev = JSON.parse(e.data);
    if (ev.tuning) return;
    const p = (state.progress[ev.id] ||= { done: {} });
    if (ev.state === "end") p.done[ev.phase] = { seconds: ev.seconds, cached: ev.cached };
    Object.assign(p, { phase: ev.phase, state: ev.state, percent: ev.state === "progress" ? ev.percent : ev.state === "start" ? null : p.percent });
    const li = document.querySelector(`#history li[data-id="${ev.id}"] .sub`);
    const job = state.jobs.find((j) => j.id === ev.id);
    if (li && job) li.textContent = jobSub(job)[0];
    if (ev.id === state.selected && state.job && state.job.status !== "done") renderPhases();
  });
  es.addEventListener("deleted", (e) => {
    const { id } = JSON.parse(e.data);
    state.jobs = state.jobs.filter((j) => j.id !== id);
    delete state.progress[id];
    if (state.selected === id) showStart();
    else renderHistory();
  });
  es.addEventListener("download", (e) => renderDownload(JSON.parse(e.data)));
}

// ---------- клавиатура ----------

document.addEventListener("keydown", (e) => {
  const typing = e.target.closest("input, select, textarea");
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "f" && !$("#job-body").hidden) {
    e.preventDefault();
    $("#search").focus();
    $("#search").select();
  } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "o") {
    e.preventDefault();
    pickFiles();
  } else if (e.key === " " && !typing && !$("#player").hidden) {
    e.preventDefault();
    const a = $("#audio");
    if (a.paused) a.play().catch(() => {});
    else a.pause();
  } else if (e.key === "Escape") {
    exportMenu.hidden = true;
    closeMenus();
  }
});

// ---------- запуск ----------

(async function init() {
  try {
    await Promise.all([loadEnv(), loadJobs(), loadVoices()]);
  } catch (err) {
    toast(err.message);
  }
  connectEvents();
  const last = localStorage.getItem("gigaamx.selected");
  if (state.env && !state.env.ready) renderSetup();
  else if (last && state.jobs.some((j) => j.id === last)) openJob(last);
  else showStart();
})();
