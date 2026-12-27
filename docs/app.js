const arenaName = document.title;
const uiFont = getComputedStyle(document.body).fontFamily;
const $ = (id) => document.getElementById(id);
const paths = {
  forward: "M5 12h14m-6-6 6 6-6 6",
  chat: "M21 15a3 3 0 0 1-3 3H9l-6 4V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3zM7 8h10M7 13h6",
  chevron: "M6 9l6 6 6-6",
  back: "M19 12H5m6-6-6 6 6 6",
  sun: "M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0Z",
  pawn: "M9 10a4.2 4.2 0 1 1 6 0l2 2H7l2-2m1 2c0 4-2 5-4 6v3h12v-3c-2-1-4-2-4-6M6 18h12",
  film: "M3 4h18v16H3zM3 9h18M9 4 6 9m10-5-3 5",
  bars: "M4 20v-8h4v8zM10 20V4h4v16zM16 20V9h4v11z",
  layers: "M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  search: "M17 17l4 4M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0",
  filter:
    "M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0",
  close: "M6 6l12 12M18 6 6 18",
  play: "M6 4l13 8-13 8z",
  pause: "M6 5h4v14H6zM14 5h4v14h-4z",
  prev: "M18 5 8 12l10 7zM5 5v14",
  next: "M6 5l10 7-10 7zM19 5v14",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l4 2",
  camera: "M3 6h11v12H3zM14 10l7-4v12l-7-4z",
  full: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  download: "M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5",
  arm: "M3 20h11m-9-1 3-8m5 8-3-9m1-3 5-2 3 4-5 4-4-3M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7M19 9l2 4-2 3m-4-4 1 4",
};
function icon(name) {
  const i = document.createElement("i");
  i.setAttribute("aria-hidden", "true");
  const fill = ["play", "pause", "next", "prev"].includes(name) ? "currentColor" : "none";
  i.innerHTML =
    '<svg viewBox="0 0 24 24" width="18" height="18" fill="' +
    fill +
    '" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>';
  return i;
}
document.querySelectorAll("[data-icon]").forEach((i) => i.replaceWith(icon(i.dataset.icon)));
function add(parent, tag, cls = "", text = "") {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = text;
  parent.append(el);
  return el;
}
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "");
const designName = key => data.sets?.find(set => set.key === key)?.name || cap(key);
const pieceLabel = s =>
  designName(s.pieces) +
  " " + Number(((s.piece_scale ?? 1) * 100).toFixed(2)) + "%" +
  (s.piece_weight ? ", " + s.piece_weight : "");
const clean = (s) => cap((s || "").replaceAll("_", " "));
const arm = (s) =>
  ({
    so101: "SO-101",
    ur5e: "UR5e",
    franka: "Franka Panda",
    aloha: "ALOHA 2",
    piper: "AgileX PiPER",
    iiwa: "KUKA iiwa 14 + Shadow Hand",
  })[s] || s;
const engines = data.simulators;
const engineName = (s) => engines[s.simulator] || s.simulator;
for (const [id, label] of Object.entries(engines)) $("physics").add(new Option(label, id));
const rendererName = (name = "mujoco") => (name === "mujoco" ? "MuJoCo" : cap(name));
const lightingName = (name = "venue") => (name === "venue" ? "Venue lighting" : cap(name));
const look = (s) => rendererName(s.renderer) + (s.simulator === "isaac" ? " replay" : "") + ", " + lightingName(s.lighting) +
  ({afternoon:", afternoon",clouds:", passing clouds"}[s.light_cycle] || "");
const rigs = { stereo: "3 cameras", overhead: "Overhead + wrist", corner: "Oblique + wrist" };
const clock = (t) => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const resultKey = (r) => r.display_reason || r.reason;
const reason = (r) => {
  const key = resultKey(r);
  return ({ ply_limit: "Move limit", seventyfive_moves: "75-move rule" })[key] || clean(key);
};
const score = (r) => (r.score === "1/2-1/2" ? "½ – ½" : r.score.replace("-", " – "));
const displayName = (id) => {
  const key = id.replace(/^(codex|claude|antigravity|muse):/, "");
  return Object.hasOwn(data.modelNames, key) ? data.modelNames[key] : key;
};
const playerName = (r, side) => displayName(r.players[side]);
const title = (g) => ["white", "black"].map((s) => playerName(g.report, s) + " (" + cap(s) + ")").join(" vs ");
function modelLabel(parent, r, side) {
  add(parent, "span", "model", playerName(r, side)).title = r.players[side];
}
function playerLabel(parent, r, side) {
  const row = add(parent, "span", "player");
  add(row, "span", "side " + side, cap(side)).title = cap(side);
  modelLabel(row, r, side);
  return row;
}
const v = $("video");
// A result is final before the four replay movies finish rendering. The
// publisher lists an ID only after verifying all four public streams.
const rendering = new Set(data.pendingReplays);
const playable = game => !rendering.has(game.id);
let checkingReplays = false;
async function updateReplays() {
  if (checkingReplays || !rendering.size || section !== "games") return;
  checkingReplays = true;
  try {
    const result = await fetch(data.replayStatus, { signal: AbortSignal.timeout(8000) });
    if (!result.ok) return;
    const available = await result.json();
    if (!Array.isArray(available)) return;
    const before = rendering.size;
    for (const id of available) rendering.delete(id);
    if (rendering.size === before) return;
    if (current && $("stage").hidden && playable(current)) {
      $("stage").hidden = false;
      $("renderStatus").hidden = true;
      loadCamera("overview", current.timing.chapters[position - 1]?.verdict || 0, false);
      display();
    }
    if (section === "games") buildShelf();
  } catch {
    // Keep the bundled replays and every game's move record available offline.
  } finally {
    checkingReplays = false;
  }
}
let current = null,
  position = 0,
  camera = "overview",
  loadingCamera = null,
  section = "";
// Keep the native video visible at every width. Copying a hidden video to
// a canvas can give mobile browsers an empty frame even during playback.
const small = matchMedia("(max-width:650px)");
const narrowLibrary = matchMedia("(max-width:900px)");
const freeze = $("freeze"), mobile = $("mobile");
let shelfScroll = 0;
function bankTime(seconds) {
  const n = Math.ceil(Math.max(0, seconds));
  const hours = Math.floor(n / 3600);
  return (hours ? hours + ":" : "") + clock(n % 3600).padStart(5, "0");
}
function mobileStatus(t, committed) {
  if (mobile.hidden || !review) return;
  // Use only adjudicated positions. The last attempted move can be illegal.
  const ply = Math.min(committed, review.moves.length);
  const board = $("mobileBoard"), pos = review.positions[ply], move = review.moves[ply - 1];
  if (sprites.naturalWidth && board.dataset.ply !== String(ply)) {
    diagram(pos.fen, move?.uci, null, board, current.tiles, /[+#]$/.test(move?.san));
    board.dataset.ply = ply;
  }
  const { timing, turns, report } = current;
  const practice = timing.exploration.find(p => t >= p.start && t < p.reset);
  const chapter = timing.chapters[committed];
  const running = chapter && t >= chapter.start && t < chapter.verdict;
  const active = practice?.side ?? (running ? turns[committed].side : null);
  for (const side of ["black", "white"]) {
    let seconds = turns[committed - 1]?.clocks_s[side] ?? report.limits.seconds;
    if (side === active) {
      // Stop charging when play ends, including the hold before the verdict.
      if (practice) seconds = report.limits.exploration_seconds;
      const start = practice?.start ?? chapter.start;
      const elapsed = practice?.elapsed_s ?? turns[committed].elapsed_s;
      seconds -= Math.min(elapsed, t - start);
    }
    const bank = $(side + "Bank"), text = bankTime(seconds);
    if (bank.textContent !== text) bank.textContent = text;
    bank.classList.toggle("active", side === active);
  }
}
function layout() {
  // A visitor with older cached game data still gets the full native movie.
  const stack = small.matches && !document.fullscreenElement && !!review && !$("stage").hidden &&
    current?.report.limits.exploration_seconds != null &&
    current.turns.every(turn => turn.clocks_s && turn.elapsed_s != null);
  $("screen").classList.toggle("portrait", stack);
  mobile.hidden = !stack;
  if (stack) progress();
}
small.addEventListener("change", layout);
document.addEventListener("fullscreenchange", layout);
function initShelfResize() {
  const games = $("games"), shelf = $("shelf"), handle = $("splitter");
  const key = "physicalChessArena.shelfWidth";
  let preferred, start;
  try {
    preferred = Number(localStorage.getItem(key)) || undefined;
  } catch {} // Storage may be disabled for local archives.

  function resize(width) {
    if (!games.clientWidth || innerWidth <= 900) return;
    const min = 246, max = Math.max(min, Math.min(640, games.clientWidth - 566));
    const normal = Math.max(320, Math.min(370, innerWidth / 4));
    const size = Math.round(Math.min(max, Math.max(min, width ?? normal)));
    games.style.setProperty("--shelf-width", size + "px");
    handle.setAttribute("aria-valuemin", min);
    handle.setAttribute("aria-valuemax", max);
    handle.setAttribute("aria-valuenow", size);
    handle.setAttribute("aria-valuetext", size + " pixels");
  }
  function save(reset = false) {
    preferred = reset ? undefined : shelf.offsetWidth;
    try {
      if (reset) localStorage.removeItem(key);
      else localStorage.setItem(key, preferred);
    } catch {}
    resize(preferred);
  }
  handle.onpointerdown = (event) => {
    if (event.button !== 0 || !event.isPrimary) return;
    handle.setPointerCapture(event.pointerId);
    start = shelf.offsetWidth - event.clientX;
    handle.classList.add("dragging");
  };
  handle.onpointermove = (event) => {
    if (handle.hasPointerCapture(event.pointerId)) resize(start + event.clientX);
  };
  handle.onlostpointercapture = () => {
    handle.classList.remove("dragging");
    save();
  };
  handle.ondblclick = () => save(true);
  handle.onkeydown = (event) => {
    const delta = { ArrowLeft: -16, ArrowRight: 16, Home: -Infinity, End: Infinity };
    if (event.key !== "Enter" && !Object.hasOwn(delta, event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    if (event.key === "Enter") save(true);
    else {
      resize(shelf.offsetWidth + delta[event.key]);
      save();
    }
  };
  resize(preferred);
  new ResizeObserver(() => {
    if (!handle.classList.contains("dragging")) resize(preferred);
  }).observe(games);
}
function fillSetupFilter(id, values, label) {
  const codes = [...new Set(values.filter(Boolean))];
  codes.sort((a, b) => label(a).localeCompare(label(b)));
  for (const code of codes) $(id).add(new Option(label(code), code));
}
function buildShelf() {
  const q = $("query").value.trim().toLowerCase();
  const target = $("why").value;
  const embodiment = $("embodimentFilter").value;
  const pieces = $("pieceFilter").value;
  const simulator = $("physics").value;
  const renderer = $("rendererFilter").value;
  const light = $("lightFilter").value;
  const list = $("library");
  const scroll = list.scrollTop;
  list.replaceChildren();
  const filtered = data.games.filter((g) => {
    const r = g.report;
    if (embodiment && r.setup.white !== embodiment && r.setup.black !== embodiment) return false;
    if (pieces && r.setup.pieces !== pieces) return false;
    if (simulator && simulator !== r.setup.simulator) return false;
    if (renderer && renderer !== (r.setup.renderer ?? "mujoco")) return false;
    if (light && light !== (r.setup.lighting ?? "venue")) return false;
    const text = [
      title(g),
      ...Object.values(r.players),
      reason(r),
      r.winner,
      engineName(r.setup),
      look(r.setup),
      r.setup.room,
      pieceLabel(r.setup),
      g.venue,
      arm(r.setup.white),
      arm(r.setup.black),
      g.id,
      r.finished_at,
    ]
      .join(" ")
      .toLowerCase();
    return (!target || resultKey(r) === target) && text.includes(q);
  });
  if (filtered.length) {
    // Keep playable games first while preserving the order within each group.
    if (rendering.size) filtered.sort((a, b) => Number(playable(b)) - Number(playable(a)));
    for (const g of filtered) {
      const r = g.report;
      const item = add(list, "button", "game");
      item.classList.toggle("active", g.id === current?.id);
      item.setAttribute("aria-pressed", String(g.id === current?.id));
      item.title = [title(g), engineName(r.setup), new Date(r.finished_at).toLocaleString()].join("\n");
      const image = add(item, "img");
      image.loading = "lazy";
      image.alt = "";
      image.src = "data/" + g.id + "/thumb.webp";
      const names = add(item, "div", "names");
      const points = r.score === "1/2-1/2" ? ["0.5", "0.5"] : r.score.split("-");
      for (const [i, side] of ["white", "black"].entries()) {
        const row = playerLabel(names, r, side);
        add(row, "span", "points", points[i]);
      }
      add(names, "small", "", reason(r) + (playable(g) ? "" : " · Rendering replay"));
      item.onclick = () => {
        if (narrowLibrary.matches) shelfScroll = window.scrollY;
        location.hash = "games/" + g.id;
      };
    }
  }
  if (!filtered.length)
    add(
      list,
      "p",
      "miniNote",
      data.games.length ? "No games match these filters." : "No finished games yet.",
    );
  list.scrollTop = scroll;
}
function reasoningEffort(model) {
  if (model.model === "Expert Policy") return { label: "", detail: "" };
  const counts = model.effort_counts ?? {};
  const efforts = model.efforts ?? Object.keys(counts);
  const names = efforts.map(level => level === "xhigh" ? "Extra high" : cap(level));
  return {
    label: names.join(", ").toLowerCase(),
    detail: model.efforts ? "Awaiting first result" : efforts.map((level, i) => {
      const n = counts[level];
      return names[i] + " in " + n + (n === 1 ? " game" : " games");
    }).join("\n"),
  };
}
function displayPools() {
  const { pools, pending = [] } = data.ratings;
  if (!pending.length) return pools;
  if (pools.length > 1) return [...pools, { title: "Awaiting first result", models: pending }];
  return [{ models: [...(pools[0]?.models ?? []), ...pending] }];
}
function ratings() {
  const pools = displayPools();
  const tables = $("tables");
  tables.replaceChildren();
  if (!pools.length) {
    const div = add(tables, "div", "empty");
    div.append(icon("bars"));
    add(div, "h2", "", "No rated games yet");
    add(div, "p", "", "Ratings appear after the first completed game between two different models.");
  }

  pools.forEach((p, index) => {
    add(tables, "h3", "", p.title ?? (pools.length > 1 ? "Pool " + (index + 1) : "Standings"));
    const table = add(tables, "table");
    table.setAttribute("aria-label", "Model ratings");
    const header = table.createTHead();
    const headers = header.insertRow();
    const stats = ["Rank", "Model", "Rating", "W–D–L"];
    for (const text of stats) {
      const th = add(headers, "th", "", text);
      th.rowSpan = 2;
      th.scope = "col";
    }
    headers.cells[3].title = "Wins, draws and losses";
    const success = add(headers, "th", "averages", "Successful moves");
    success.colSpan = 2;
    success.scope = "colgroup";
    const group = add(headers, "th", "averages", "Average per move");
    group.colSpan = 3;
    group.scope = "colgroup";
    group.title = "Competitive turns, including failed attempts. Practice is excluded.";
    const metrics = header.insertRow();
    const perGame = "Moves accepted by the referee divided by all rated games, including games with no turn.";
    const perTurn = "Accepted moves divided by turns attempted, including failures and timeouts. Practice is excluded.";
    const average = add(metrics, "th", "", "Per game");
    average.scope = "col";
    average.title = perGame;
    const rate = add(metrics, "th", "", "% of turns");
    rate.scope = "col";
    rate.title = perTurn;
    const labels = ["Output tokens", "Cost", "Time"];
    const rowLabels = [...stats, "Moves / game", "Turn success", ...labels.map(label => label + " / move")];
    for (const text of labels)
      add(metrics, "th", "", text).scope = "col";
    const body = table.createTBody();
    const tokens = (v) => v == null ? "—" : Math.round(v).toLocaleString("en-US");
    // Each measure has its own scale. Turn success always runs from 0 to 100%.
    const bars = [
      [2, "rating", "rating"],
      [4, "moves", "avg_successful_moves_per_game"],
      [5, "success", "move_success_rate", 1],
      [6, "tokens", "avg_output_tokens"],
      [7, "cost", "avg_cost_usd"],
      [8, "time", "avg_time_s"],
    ].map(([column, name, key, limit]) => ({
      column, name, key, max: limit ?? Math.max(0, ...p.models.map(m => m[key] ?? 0)),
    }));
    let rank = 1;
    p.models.forEach((m, i) => {
      if (i && p.models[i - 1].rating !== m.rating) rank = i + 1;
      const row = body.insertRow();
      const effort = reasoningEffort(m);
      for (const text of [
        m.rating == null ? "—" : rank,
        displayName(m.model),
        m.rating?.toFixed(1) ?? "Pending",
        m.rating == null ? "—" : [m.wins, m.draws, m.losses].join("–"),
        m.avg_successful_moves_per_game?.toFixed(1) ?? "—",
        m.move_success_rate == null ? "—" : (100 * m.move_success_rate).toFixed(1) + "%",
        tokens(m.avg_output_tokens),
        m.avg_cost_usd == null ? "—" : "$" + m.avg_cost_usd.toFixed(m.avg_cost_usd < 0.01 ? 4 : 2),
        m.avg_time_s == null ? "—" : clock(Math.round(m.avg_time_s)),
      ])
        row.insertCell().textContent = text;
      row.cells[1].title = m.model === "Expert Policy"
        ? "Stockfish 19 plays the position reconstructed from camera images."
        : m.model;
      if (effort.label) add(row.cells[1], "span", "effort", " (" + effort.label + ")").title = effort.detail;
      rowLabels.forEach((label, j) => {
        row.cells[j].dataset.label = label;
      });
      const details = add(row.cells[1], "button", "ratingToggle");
      details.setAttribute("aria-label", "Statistics for " + displayName(m.model));
      details.setAttribute("aria-expanded", "false");
      details.append(icon("chevron"));
      details.onclick = () => {
        details.setAttribute("aria-expanded", String(row.classList.toggle("expanded")));
      };
      if (m.rating == null) return;
      for (const {column, name, key, max} of bars) {
        if (!(m[key] > 0 && max > 0)) continue;
        const cell = row.cells[column];
        cell.dataset.bar = name;
        cell.style.setProperty("--share", Math.min(m[key] / max, 1));
      }
      const coverage = m.metered_moves + " of " + m.moves + " turns measured";
      const cache = m.cache_hit_rate == null ? "" : ", " + (m.cache_hit_rate * 100).toFixed(1) + "% of input served from cache";
      const [avg, pct, output, cost, time] = Array.from(row.cells).slice(stats.length);
      row.cells[3].title = "Wins " + m.wins + " · Draws " + m.draws + " · Losses " + m.losses;
      if (m.successful_moves != null) {
        const noTurn = m.wins_without_turn === 1 ? "1 win" : m.wins_without_turn + " wins";
        avg.title = m.successful_moves + " accepted moves in " + m.games + " rated " +
          (m.games === 1 ? "game" : "games") + "\n" + noTurn + " before taking a turn";
        pct.title = m.moves ? m.successful_moves + " of " + m.moves + " turns completed.\n" + perTurn
          : "No turns attempted";
      } else {
        avg.title = pct.title = "Incomplete move history";
      }
      output.title = coverage + ", including billed reasoning";
      const costBasis = m.model === "claude:openrouter/deepseek/deepseek-v4.1-flash-1214"
        ? "Estimated at DeepSeek’s peak API rates at all hours"
        : "Estimated at standard API rates";
      cost.title = costBasis + " for " + m.priced_moves + " of " + m.moves +
        " turns, including " + m.long_requests + " long-context requests" + cache;
      time.title = "Minutes and seconds on the game clock, excluding practice";
    });
  });
}
let replayReplies = [];
function setReplies(g) {
  const start = g.report.setup.fen.split(" ");
  const offset = start[1] === "b" ? 1 : 0;
  replayReplies = (g.messages || []).map(m => ({
    ...m, number: Number(start[5]) + Math.floor((m.ply - 1 + offset) / 2),
  }));
}
const gameMessages = messagePanel("gameMessages", row => {
  if (row.at == null || $("stage").hidden) return jump(row.ply);
  v.pause();
  seekVideo(row.at);
  display();
});
function followsPlayback() {
  return !!current?.timing && !$("stage").hidden && !v.error;
}
function progress() {
  if (!current) return;
  const t = v.currentTime || loadingCamera?.time || 0,
    len = current.timing?.duration || 0,
    timed = followsPlayback();
  if (len) {
    $("seek").value = Math.min(len, t);
    $("seek").style.setProperty("--fraction", (100 * t) / len + "%");
    $("time").replaceChildren();
    add($("time"), "span", "", clock(t));
    $("time").append(" / " + clock(len));
    if (timed)
      position = current.timing.chapters.filter((c) => c.start <= t + 0.005).length;
    const parts = $("chapters").children;
    for (let i = 0; i < parts.length; i++) {
      const active = (i === 0 || t >= Number(parts[i].dataset.start)) &&
        (i + 1 === parts.length || t < Number(parts[i + 1].dataset.start));
      parts[i].setAttribute("aria-pressed", String(active));
    }
  }
  const committed = timed
    ? current.timing.chapters.filter((c) => c.verdict <= t + 0.005).length
    : position;
  gameMessages(current, replayReplies, timed ? t : position, !timed);
  syncReview(committed);
  mobileStatus(t, committed);
  $("prev").disabled = !position;
  $("next").disabled = position === current.turns.length;
  const practicing = timed && t < (current.timing.game_start || 0);
  const moves = $("moves");
  Array.from(moves.children).forEach((b, i) => {
    const active = !practicing && i === position;
    if (active && !b.classList.contains("active") && small.matches) {
      moves.scrollLeft = b.offsetLeft - (moves.clientWidth - b.offsetWidth) / 2;
    }
    b.classList.toggle("active", active);
  });
}
function placementText(p) {
  return cap(p.piece) + " " + p.overhang_mm.toFixed(2) + " mm past the edge of " + p.square;
}
function limitText(p) {
  return p.allowance_mm ? p.allowance_mm.toFixed(2) + " mm allowed" : "No overhang allowed in this game";
}
function stabilityText(p) {
  const piece = p.square ? cap(p.piece) + " on " + p.square : "Captured " + p.piece;
  if (p.cause === "contact") return piece + " still touching the arm";
  if (p.cause === "height") return piece + " off the board surface";
  if (p.cause === "window") return piece + " hadn’t settled";
  return piece + " still moving";
}
function playState() {
  if (v.readyState >= 2 && !v.seeking) {
    freeze.hidden = true;
    loadingCamera = null;
  }
  const paused = v.paused || v.ended;
  $("play").replaceChildren(icon(paused ? "play" : "pause"));
  $("play").setAttribute("aria-label", paused ? "Play" : "Pause");
  $("start").hidden = !paused || !followsPlayback() || (v.currentTime > 0 && !v.ended);
}
function cameraOptions() {
  $("cameraBar").hidden = !current.timing;
  for (const button of $("views").children) {
    const view = button.dataset.camera;
    button.hidden = view !== "overview" && !current.views?.[view];
    const active = camera === view;
    button.setAttribute("aria-pressed", String(active));
    if (view === camera) {
      v.setAttribute("aria-label", button.textContent + " camera, chessboard and clocks");
      $("download").title = "Open " + button.textContent + " MP4";
      $("download").setAttribute("aria-label", $("download").title);
    }
  }
}
function loadCamera(view, time, resume) {
  loadingCamera = { time, resume };
  camera = view;
  const filename = current.views?.[view] || "game.mp4";
  $("mediaError").hidden = true;
  $("download").href = v.src = current.base + filename;
  v.defaultPlaybackRate = v.playbackRate = Number($("speed").value);
  // Set the default start position before metadata arrives. This also preserves
  // the playhead across rapid switches while the previous request is pending.
  if (time) v.currentTime = time;
  if (resume) playVideo();
}
function chooseCamera(view) {
  if (view !== "overview" && !current.views?.[view]) return;
  if (view !== camera || v.error) {
    // Keep the diagram and clocks visible until the new angle reaches this frame.
    if (mobile.hidden && freeze.hidden && v.readyState >= 2) {
      try {
        freeze.getContext("2d").drawImage(v, 0, 0, freeze.width, freeze.height);
        freeze.hidden = false;
      } catch { /* Snapshotting is optional. Always allow the camera switch. */ }
    }
    v.removeAttribute("poster");
    v.preload = "auto";
    loadCamera(view, v.currentTime || loadingCamera?.time || 0, !v.paused && !v.ended);
  }
  display();
}
function display() {
  if (!current) return;
  cameraOptions();
  layout();
  playState();
  progress();
}
function seekVideo(seconds) {
  // A browser with preload="none" can update currentTime without fetching a
  // frame. Start loading on the first seek, even when the replay is paused.
  if (v.preload === "none") v.preload = "auto";
  if (loadingCamera) loadingCamera.time = seconds;
  v.currentTime = seconds;
}
function jump(i) {
  if (!current) return;
  position = Math.min(current.turns.length, Math.max(0, i));
  if (followsPlayback()) {
    const chapter = current.timing.chapters[position - 1];
    seekVideo(chapter ? (v.paused ? chapter.verdict + 0.05 : chapter.start) : current.timing.game_start || 0);
  }
  display();
}
function select(g) {
  v.pause();
  current = g;
  position = 0;
  $("empty").hidden = !!g;
  $("match").hidden = !g;
  if (!g) {
    loadingCamera = null;
    mobile.hidden = true;
    review = null;
    return;
  }
  const r = g.report,
    s = r.setup;
  const heading = $("title");
  heading.replaceChildren();
  modelLabel(heading, r, "white");
  add(heading, "span", "versus", "vs");
  modelLabel(heading, r, "black");
  $("score").textContent = score(r);
  $("finish").textContent = reason(r);
  const last = g.turns.at(-1);
  const miss = last?.rejected_placement;
  const unstable = resultKey(r) === "unsettled_piece" && last?.rejected_stability;
  $("placement").hidden = !miss && !unstable;
  if (unstable) {
    const details = unstable.pieces.map(stabilityText);
    $("placement").textContent = details.length === 1 ? details[0] : details.length + " unsettled pieces";
    const at = last.settle_s == null ? " at the original check" : " after " + last.settle_s.toFixed(2) + " s";
    $("placement").title = [unstable.san + " rejected" + at, ...details, "Show final board"].join("\n");
  } else if (miss) {
    $("placement").textContent = placementText(miss);
    $("placement").title = miss.san + " rejected\n" + limitText(miss) + "\nShow final board";
  }
  const info = $("meta");
  $("setupToggle").setAttribute("aria-expanded", "false");
  info.replaceChildren();
  const infoItems = [
    ["film", g.venue],
    ["arm", s.white === s.black ? arm(s.white) : arm(s.white) + " / " + arm(s.black)],
    ["layers", engineName(s) + " physics"],
    ["sun", look(s)],
    ["pawn", pieceLabel(s)],
    ["grid", s.square_mm + " mm"],
    ["camera", rigs[s.cameras]],
    ["clock", clock(r.limits.seconds) + " + " + r.limits.increment + "s"],
  ];
  if (r.expert?.position_source) {
    const source = r.expert.position_source === "referee_board" ? "referee board" : "camera position";
    infoItems.push(["grid", r.expert.engine + " · " + source]);
  }
  for (const [key, text] of infoItems) {
    const el = add(info, "span");
    el.append(icon(key), text);
  }
  $("mediaError").hidden = true;
  $("ticks").replaceChildren();
  const chapters = $("chapters");
  chapters.replaceChildren();
  chapters.hidden = !g.timing?.exploration?.length;
  $("moves").replaceChildren();
  freeze.hidden = true;
  v.preload = "none";
  delete $("mobileBoard").dataset.ply;
  for (const side of ["black", "white"]) {
    const name = $(side + "Player");
    name.replaceChildren();
    playerLabel(name, r, side);
  }
  v.poster = "data/" + g.id + "/poster.webp";
  $("stage").hidden = !playable(g);
  $("renderStatus").hidden = playable(g);
  if (playable(g)) loadCamera("overview", 0, false);
  else {
    loadingCamera = null;
    v.removeAttribute("src");
    v.load();
  }
  $("seek").max = g.timing.duration;
  if (!chapters.hidden) {
    const part = (label, start) => {
      const button = add(chapters, "button", "", label);
      button.dataset.start = start;
      button.onclick = () => {
        seekVideo(start);
        display();
      };
    };
    for (const c of g.timing.exploration) part(cap(c.side) + " practice", c.start);
    part("Game", g.timing.game_start);
  }
  for (const c of g.timing.chapters)
    add($("ticks"), "b").style.left = (100 * c.start) / g.timing.duration + "%";
  add($("moves"), "button", "", "Start").onclick = () => jump(0);
  setReplies(g);
  let fullMove = Number(s.fen.split(" ")[5] || 1);
  g.turns.forEach((t, i) => {
    const b = add($("moves"), "button");
    add(b, "span", "", fullMove + (t.side === "white" ? "." : "…"));
    b.append(t.san || reason(r));
    b.title = t.uci || reason(r);
    b.onclick = () => jump(i + 1);
    if (t.side === "black") fullMove++;
  });
  loadReview(g);
  display();
}
const launchFilm = $("launchFilm");
$("startFilm").onclick = () => {
  $("startFilm").hidden = true;
  launchFilm.controls = true;
  launchFilm.focus({ preventScroll: true });
  launchFilm.play().catch(() => {}); // The native controls remain available.
};
let navigation = 0;
async function route() {
  const token = ++navigation;
  const [tab, id] = location.hash.slice(1).split("/");
  section = ["games", "blog"].includes(tab) ? tab : "home";
  if (section !== "blog") launchFilm.pause();
  else if (!launchFilm.poster) launchFilm.poster = launchFilm.dataset.poster;
  for (const name of ["home", "games", "blog"]) $(name).hidden = section !== name;
  for (const link of document.querySelectorAll("[data-tab]")) {
    const selected = section === link.dataset.tab;
    link.classList.toggle("active", selected);
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const listed = data.games.find(g => g.id === id);
  const browsing = narrowLibrary.matches && !listed;
  document.title = section === "home" ? arenaName : cap(section) + " | " + arenaName;
  if (section !== "games") {
    v.pause();
    return;
  }
  $("games").classList.toggle("browsing", browsing);
  updateReplays();
  if (browsing) {
    v.pause();
    buildShelf();
    return;
  }
  const choice = listed || current || data.games.find(playable) || data.games[0];
  if (choice.id !== current?.id) {
    select(null);
    $("loading").textContent = "Loading game…";
    $("retry").hidden = true;
    buildShelf();
    try {
      const response = await fetch("data/" + choice.id + "/game.json?v=2");
      if (!response.ok) throw Error(response.status);
      const payload = await response.json();
      // Do not let a slow response replace a more recent game selection.
      if (token !== navigation) return;
      select({ ...choice, ...payload, views: data.views, base: data.media + choice.id + "/" });
    } catch (error) {
      if (token !== navigation) return;
      select(null);
      $("loading").textContent = "Couldn’t load this game.";
      $("retry").hidden = false;
      console.error(error);
      return;
    }
  }
  buildShelf();
  const item = $("library").querySelector(".game.active");
  if (item && !narrowLibrary.matches) {
    const bounds = $("library").getBoundingClientRect(), rect = item.getBoundingClientRect();
    if (rect.top < bounds.top || rect.bottom > bounds.bottom) {
      $("library").scrollTop += rect.top - bounds.top - (bounds.height - rect.height) / 2;
    }
  }
  layout();
  progress();
  document.title = title(current) + " | " + arenaName;
}
async function toggle() {
  if (!current?.timing || $("stage").hidden) return;
  if (!v.paused) {
    v.pause();
    progress();
    return;
  }
  if (v.error) chooseCamera(camera);
  if (v.ended) v.currentTime = 0;
  await playVideo();
}
async function playVideo() {
  try {
    await v.play();
  } catch (e) {
    // The error event handles an unreadable source. Changing cameras while
    // play() is pending cancels the old request with an AbortError.
    if (e.name !== "AbortError" && !v.error) mediaError();
  }
}
function mediaError() {
  if (!current?.timing) return;
  if (camera !== "overview" && v.error) {
    const { time, resume } = loadingCamera || { time: v.currentTime, resume: !v.paused };
    loadCamera("overview", time, resume);
    display();
    $("mediaError").textContent = "That angle is unavailable. Showing Overview.";
  } else {
    $("mediaError").textContent = "Video unavailable. Press play to retry or explore the moves below.";
    $("start").hidden = true;
  }
  $("mediaError").hidden = false;
}
function disclosure(button) {
  button.onclick = () => {
    button.setAttribute("aria-expanded", String(button.getAttribute("aria-expanded") !== "true"));
  };
}
disclosure($("setupToggle"));
function filterGames() {
  $("library").scrollTop = 0;
  buildShelf();
}
$("query").oninput = filterGames;
$("filterbar").onchange = filterGames;
$("filters").onclick = () => {
  $("filterbar").hidden = !$("filterbar").hidden;
  $("filters").setAttribute("aria-expanded", String(!$("filterbar").hidden));
};
$("clear").onclick = () => {
  $("query").value = "";
  for (const filter of $("filterbar").querySelectorAll("select")) filter.value = "";
  filterGames();
};
$("prev").onclick = () => jump(position - 1);
$("next").onclick = () => jump(position + 1);
$("speed").onchange = () => (v.playbackRate = Number($("speed").value));
$("seek").oninput = () => {
  seekVideo(Number($("seek").value));
  progress();
};
$("play").onclick = $("start").onclick = mobile.onclick = v.onclick = toggle;
$("fullscreen").onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : $("stage").requestFullscreen?.() || v.webkitEnterFullscreen?.();
for (const button of $("views").children)
  button.onclick = () => chooseCamera(button.dataset.camera);
$("placement").onclick = () => {
  v.pause();
  jump(current.turns.length);
};
v.ontimeupdate = progress;
v.onerror = mediaError;
v.onpause = v.onplay = v.onended = v.onseeked = v.onloadeddata = playState;
window.onhashchange = () => {
  if ($("highlight").open) $("highlight").close();
  route();
  const browse = section === "games" && $("games").classList.contains("browsing");
  window.scrollTo(0, browse ? shelfScroll : 0);
};
narrowLibrary.addEventListener("change", route);
document.onkeydown = (e) => {
  if (
    $("highlight").open ||
    section !== "games" ||
    $("games").classList.contains("browsing") ||
    !current ||
    e.altKey ||
    e.metaKey ||
    e.ctrlKey ||
    ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)
  )
    return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    const offset = e.key === "ArrowRight" ? 1 : -1;
    if (e.target === $("evaluation") && review)
      seekPosition(Math.max(0, Math.min(review.moves.length, reviewIndex + offset)));
    else jump(position + offset);
  }
  if (e.key === " " && e.target.tagName !== "BUTTON") {
    e.preventDefault();
    toggle();
  }
};
initReview();
let citationTimer;
$("copyCitation").onclick = async () => {
  const button = $("copyCitation"), source = $("bibtex");
  clearTimeout(citationTimer);
  try {
    await navigator.clipboard.writeText(source.textContent);
    button.textContent = "Copied";
  } catch {
    // Keep the citation selectable when clipboard access is turned off.
    window.getSelection().selectAllChildren(source);
    button.textContent = "Selected for copying";
  }
  citationTimer = setTimeout(() => { button.textContent = "Copy BibTeX"; }, 2200);
};
const highlight = $("highlight");
highlight.append(document.querySelector("#match .pieceCredit").cloneNode(true));
const clip = $("clipVideo");
for (const link of document.querySelectorAll("a[data-game]")) {
  link.onclick = (event) => {
    if (!highlight.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    launchFilm.pause();
    $("clipTitle").textContent = link.dataset.title;
    $("fullGame").href = "#games/" + link.dataset.game;
    clip.src = link.href;
    highlight.showModal();
    clip.play().catch(() => {}); // Native controls remain available.
  };
}
$("closeClip").onclick = () => highlight.close();
highlight.onclick = event => {
  if (event.target === highlight) highlight.close();
};
highlight.onclose = () => {
  clip.pause();
  clip.removeAttribute("src");
  clip.load();
};
$("retry").onclick = route;
const setups = data.games.map(game => game.report.setup);
fillSetupFilter("embodimentFilter", setups.flatMap(s => [s.white, s.black]),
  code => code === "iiwa" ? "iiwa + Shadow Hand" : arm(code));
fillSetupFilter("pieceFilter", setups.map(s => s.pieces), designName);
$("why").add(new Option("All results", ""));
for (const result of [...new Set(data.games.map(g => resultKey(g.report)))].sort()) {
  $("why").add(new Option(reason({ reason: result }), result));
}
initShelfResize();
if (rendering.size) {
  const timer = setInterval(() => {
    if (!rendering.size) clearInterval(timer);
    else if (!document.hidden) updateReplays();
  }, 60000);
}
ratings();
route();
