const arenaName = document.title;
const $ = (id) => document.getElementById(id);
const paths = {
  book: "M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14",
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
  expand: "M7 5h12v12m0-12L5 19",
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
let current = null,
  position = 0,
  camera = "overview",
  loadingCamera = null,
  section = "";
// Stack the same MP4 panels on narrow screens. Keep a single playback clock.
const small = matchMedia("(max-width:650px)");
const narrowLibrary = matchMedia("(max-width:900px)");
let shelfScroll = 0;
const freeze = $("freeze"),
  canvas = $("mobile"),
  ctx = canvas.getContext("2d");
const poster = new Image();
let nextFrame = null;
function composeMobile() {
  if (canvas.hidden || !current) return;
  const source = !freeze.hidden ? freeze : v.readyState >= 2 ? v : poster;
  if (source === poster && (!poster.complete || !poster.naturalWidth)) return;
  // Source rectangles are specified on the original 1632 × 704 layout.
  // The poster, frozen canvas and smaller web movies use different resolutions.
  const sx = (source.videoWidth || source.naturalWidth || source.width) / 1632;
  const sy = (source.videoHeight || source.naturalHeight || source.height) / 704;
  const panel = (x, y, w, h, ...dest) => ctx.drawImage(source, x*sx, y*sy, w*sx, h*sy, ...dest);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, 1152, 1376);
  panel(0, 0, 1152, 704, 0, 0, 1152, 704);
  panel(1176, 136, 432, 432, 24, 736, 610, 610);
  // The name strips in the wide video are too small to read on a phone.
  // Keep the actual recorded clocks and re-typeset the two names beside the board.
  for (const [i, side] of ["black", "white"].entries()) {
    const y = 876 + i * 290;
    const name = playerName(current.report, side);
    ctx.beginPath();
    ctx.arc(689, y, 13, 0, Math.PI * 2);
    ctx.fillStyle = i ? "#f5f4ef" : "#090a0c";
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#000";
    ctx.stroke();
    ctx.font = "600 39px system-ui, sans-serif";
    ctx.fillStyle = "#000";
    ctx.textBaseline = "middle";
    ctx.fillText(name, 722, y, 410);
    panel(1374, i * 568 + 57, 236, 64, 675, y + 42, 380, 103);
  }
  if (!v.paused && !v.ended && nextFrame === null) {
    const draw = () => {
      nextFrame = null;
      composeMobile();
    };
    nextFrame = v.requestVideoFrameCallback
      ? v.requestVideoFrameCallback(draw)
      : requestAnimationFrame(draw);
  }
}
function layout() {
  const stack = small.matches && !!current?.timing && !document.fullscreenElement;
  $("screen").classList.toggle("portrait", stack);
  canvas.hidden = !stack;
  if (!stack) cancelMobileFrame();
  composeMobile();
}
function cancelMobileFrame() {
  if (nextFrame === null) return;
  if (v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(nextFrame);
  else cancelAnimationFrame(nextFrame);
  nextFrame = null;
}
poster.onload = composeMobile;
small.addEventListener("change", layout);
document.addEventListener("fullscreenchange", layout);
v.addEventListener("loadeddata", composeMobile);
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
function buildShelf() {
  const q = $("query").value.trim().toLowerCase();
  const target = $("why").value;
  const simulator = $("physics").value;
  const renderer = $("rendererFilter").value;
  const light = $("lightFilter").value;
  const list = $("library");
  const scroll = list.scrollTop;
  list.replaceChildren();
  const filtered = data.games.filter((g) => {
    const r = g.report;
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
    const head = add(list, "div", "group row", "Finished games");
    add(head, "span", "count", filtered.length);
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
        const value = add(row, "strong", "points", points[i]);
        value.classList.toggle("won", points[i] === "1");
      }
      add(names, "small", "", reason(r));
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
    const header = table.createTHead();
    const headers = header.insertRow();
    const stats = ["Rank", "Model", "Rating", "Games", "W–D–L"];
    for (const text of stats) {
      const th = add(headers, "th", "", text);
      th.rowSpan = 2;
      th.scope = "col";
    }
    headers.cells[4].title = "Wins, draws and losses";
    const success = add(headers, "th", "averages", "Successful moves");
    success.colSpan = 2;
    success.scope = "colgroup";
    const group = add(headers, "th", "averages", "Average per move");
    group.colSpan = 4;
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
    const labels = ["Robot actions", "Output tokens", "Cost", "Time"];
    const rowLabels = [...stats, "Moves / game", "Turn success", ...labels.map(label => label + " / move")];
    for (const text of labels)
      add(metrics, "th", "", text).scope = "col";
    const actionHint = "Each accepted move(), joints() or grip() counts as one action. " +
      "Excludes state(), observe() and practice. Failed turns and timeouts count toward the average.";
    metrics.cells[2].title = actionHint;
    const body = table.createTBody();
    const tokens = (v) => v == null ? "—" : Math.round(v).toLocaleString("en-US");
    let rank = 1;
    p.models.forEach((m, i) => {
      if (i && p.models[i - 1].rating !== m.rating) rank = i + 1;
      const row = body.insertRow();
      const effort = reasoningEffort(m);
      for (const text of [
        m.rating == null ? "—" : rank,
        displayName(m.model),
        m.rating?.toFixed(1) ?? "Pending",
        m.games ?? 0,
        m.rating == null ? "—" : [m.wins, m.draws, m.losses].join("–"),
        m.avg_successful_moves_per_game?.toFixed(1) ?? "—",
        m.move_success_rate == null ? "—" : (100 * m.move_success_rate).toFixed(1) + "%",
        m.avg_robot_commands == null ? "—" : m.avg_robot_commands.toFixed(1),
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
      const coverage = m.metered_moves + " of " + m.moves + " turns measured";
      const cache = m.cache_hit_rate == null ? "" : ", " + (m.cache_hit_rate * 100).toFixed(1) + "% of input served from cache";
      const [avg, pct, actions, output, cost, time] = Array.from(row.cells).slice(stats.length);
      row.cells[4].title = "Wins " + m.wins + " · Draws " + m.draws + " · Losses " + m.losses;
      if (m.successful_moves != null) {
        const noTurn = m.wins_without_turn === 1 ? "1 win" : m.wins_without_turn + " wins";
        avg.title = m.successful_moves + " accepted moves in " + m.games + " rated " +
          (m.games === 1 ? "game" : "games") + "\n" + noTurn + " before taking a turn";
        pct.title = m.moves ? m.successful_moves + " of " + m.moves + " turns completed.\n" + perTurn
          : "No turns attempted";
      } else {
        avg.title = pct.title = "Incomplete move history";
      }
      actions.title = actionHint + "\n" + m.command_moves + " of " + m.moves + " turns measured";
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
  if (row.at == null) return jump(row.ply);
  v.pause();
  seekVideo(row.at);
  display();
});
function followsPlayback() {
  return !!current?.timing && !v.error;
}
function progress() {
  if (!current) return;
  const t = v.currentTime || 0,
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
  composeMobile();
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
  cancelMobileFrame();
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
    if (freeze.hidden && v.readyState >= 2) {
      freeze.getContext("2d").drawImage(v, 0, 0, freeze.width, freeze.height);
      freeze.hidden = false;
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
    cancelMobileFrame();
    loadingCamera = null;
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
  $("reviewToggle").setAttribute("aria-expanded", "false");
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
  poster.src = v.poster = "data/" + g.id + "/poster.webp";
  loadCamera("overview", 0, false);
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
let navigation = 0;
async function route() {
  const token = ++navigation;
  const [tab, id] = location.hash.slice(1).split("/");
  section = ["games", "blog"].includes(tab) ? tab : "home";
  for (const name of ["home", "games", "blog"]) $(name).hidden = section !== name;
  for (const link of document.querySelectorAll("[data-tab]")) {
    const selected = section === link.dataset.tab;
    link.classList.toggle("active", selected);
    if (selected) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const listed = data.games.find(g => g.id === id);
  const browsing = narrowLibrary.matches && !listed;
  $("engineToggle").hidden = section !== "games" || browsing;
  document.title = section === "home" ? arenaName : cap(section) + " | " + arenaName;
  if (section !== "games") {
    v.pause();
    return;
  }
  $("games").classList.toggle("browsing", browsing);
  if (browsing) {
    v.pause();
    buildShelf();
    return;
  }
  const choice = listed || current || data.games[0];
  if (choice.id !== current?.id) {
    select(null);
    $("loading").textContent = "Loading game…";
    $("retry").hidden = true;
    buildShelf();
    try {
      const response = await fetch("data/" + choice.id + "/game.json");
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
  if (!current?.timing) return;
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
disclosure($("reviewToggle"));
$("query").oninput = buildShelf;
$("filterbar").onchange = buildShelf;
$("filters").onclick = () => {
  $("filterbar").hidden = !$("filterbar").hidden;
  $("filters").setAttribute("aria-expanded", String(!$("filterbar").hidden));
};
$("clear").onclick = () => {
  $("query").value = "";
  for (const filter of $("filterbar").querySelectorAll("select")) filter.value = "";
  buildShelf();
};
$("prev").onclick = () => jump(position - 1);
$("next").onclick = () => jump(position + 1);
$("speed").onchange = () => (v.playbackRate = Number($("speed").value));
$("seek").oninput = () => {
  seekVideo(Number($("seek").value));
  progress();
};
$("play").onclick = $("start").onclick = canvas.onclick = v.onclick = toggle;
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
const enginePreference = "physicalChessArena.engine";
let engineEnabled = true;
try {
  engineEnabled = localStorage.getItem(enginePreference) !== "off";
} catch {}
$("engineToggle").setAttribute("aria-checked", String(engineEnabled));
function switchEngine(enabled) {
  if (enabled === engineEnabled) return;
  engineEnabled = enabled;
  $("engineToggle").setAttribute("aria-checked", String(enabled));
  if (current) loadReview(current);
}
$("engineToggle").onclick = () => {
  switchEngine(!engineEnabled);
  try {
    localStorage.setItem(enginePreference, engineEnabled ? "on" : "off");
  } catch {}
};
window.addEventListener("storage", (e) => {
  if (e.key === enginePreference) switchEngine(e.newValue !== "off");
});
initReview();
const highlight = $("highlight");
const clip = $("clipVideo");
for (const link of document.querySelectorAll("a[data-game]")) {
  link.onclick = (event) => {
    if (!highlight.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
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
$("why").add(new Option("All results", ""));
for (const result of [...new Set(data.games.map(g => resultKey(g.report)))].sort()) {
  $("why").add(new Option(reason({ reason: result }), result));
}
$("count").textContent = data.ratings.games + " rated games";
initShelfResize();
ratings();
route();
