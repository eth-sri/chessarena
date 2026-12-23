let review = null,
  reviewIndex = -1,
  hover = -1;
const sprites = new Image();
const gradeStyle = {
  Best: ["★", "#7ed8ae"],
  Good: ["", "#a7b4c7"],
  Inaccuracy: ["?!", "#a9d4ff"],
  Mistake: ["?", "#9280d5"],
  Blunder: ["??", "#d85267"],
};
const notation = (m) => (m ? m.number + (m.side === "white" ? ". " : "… ") + m.san : "Start");
function evaluation(p) {
  const top = p.lines?.[0] || p;
  if (p.terminal) return p.terminal === "checkmate" ? (p.white_score ? "1–0" : "0–1") : "½–½";
  if (top.mate != null) return (top.mate > 0 ? "+M" : "−M") + Math.abs(top.mate);
  return (top.cp > 0 ? "+" : top.cp < 0 ? "−" : "") + (Math.abs(top.cp) / 100).toFixed(2);
}
function seekPosition(i) {
  v.pause();
  jump(i);
  syncReview(i);
}
function initReview() {
  sprites.onload = () => {
    if (review) showPosition();
  };
  sprites.src = "pieces.png";
  const graph = $("evaluation");
  const pick = (e) =>
    Math.max(
      0,
      Math.min(
        review.moves.length,
        Math.round(
          ((e.clientX - graph.getBoundingClientRect().left - 10) / (graph.clientWidth - 20)) *
            review.moves.length,
        ),
      ),
    );
  graph.onclick = (e) => seekPosition(pick(e));
  graph.onpointermove = (e) => {
    hover = pick(e);
    drawPlot();
  };
  graph.onpointerleave = () => {
    hover = -1;
    drawPlot();
  };
  new ResizeObserver(() => {
    if (review) drawPlot();
  }).observe(graph);
  $("earlier").onclick = () => seekPosition(reviewIndex - 1);
  $("later").onclick = () => seekPosition(reviewIndex + 1);
  $("actual").onclick = showPosition;
}
function loadReview(game) {
  review = null;
  reviewIndex = -1;
  hover = -1;
  $("reviewPane").hidden = true;
  for (const mark of $("moves").querySelectorAll("b.grade")) mark.remove();
  game.turns.forEach((turn, i) => {
    $("moves").children[i + 1].title = turn.uci || reason(game.report);
  });
  $("reviewScore").textContent = "";
  $("reviewToggle").hidden = true;
  $("review").hidden = !engineEnabled || !game.analysis;
  if ($("review").hidden) return;
  $("reviewStatus").textContent = "Loading analysis…";
  try {
    const data = game.analysis;
    if (
      data.moves.length !== game.report.legal_plies ||
      data.positions.length !== game.report.legal_plies + 1 ||
      data.positions.at(-1).fen !== game.report.fen ||
      data.moves.some((m, i) => m.uci !== game.turns[i]?.uci)
    )
      throw Error();
    review = data;
    $("reviewStatus").textContent = "";
    $("reviewPane").hidden = false;
    $("reviewToggle").hidden = false;
    $("evaluation").setAttribute("aria-valuemax", data.moves.length);
    data.moves.forEach((m, i) => {
      const b = $("moves").children[i + 1];
      const [symbol] = gradeStyle[m.grade];
      if (symbol) add(b, "b", "grade", symbol);
      b.title = m.grade + " (" + evaluation(data.positions[i + 1]) + ")\nBest move " + m.best;
    });
    progress();
  } catch {
    if (game === current) {
      review = null;
      $("reviewPane").hidden = true;
      $("reviewStatus").textContent = "This analysis could not be read.";
    }
  }
}
function syncReview(committed) {
  if (!review) return;
  if (committed === reviewIndex) return;
  reviewIndex = committed;
  showPosition();
}
function drawPlot() {
  if (!review) return;
  const chart = $("evaluation"),
    w = chart.clientWidth,
    h = chart.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(devicePixelRatio, 2),
    c = chart.getContext("2d");
  chart.width = w * ratio;
  chart.height = h * ratio;
  c.scale(ratio, ratio);
  const n = review.moves.length,
    active = Math.min(n, reviewIndex);
  const x = (i) => (n ? 10 + ((w - 20) * i) / n : w / 2);
  const y = (p) => {
    const top = p.lines[0];
    const value = p.terminal
      ? p.white_score * 2 - 1
      : top.mate
        ? Math.sign(top.mate)
        : Math.tanh(top.cp / 350);
    return h / 2 - (h / 2 - 10) * value;
  };
  c.fillStyle = "#dce1e7";
  c.fillRect(0, 0, w, h);
  function line() {
    c.beginPath();
    c.moveTo(0, y(review.positions[0]));
    review.positions.forEach((p, i) => c.lineTo(x(i), y(p)));
    c.lineTo(w, y(review.positions.at(-1)));
  }
  line();
  c.lineTo(w, h);
  c.lineTo(0, h);
  c.closePath();
  c.fillStyle = "#fff";
  c.fill();
  c.strokeStyle = "#888b91";
  c.lineWidth = 1;
  c.setLineDash([4, 5]);
  c.beginPath();
  c.moveTo(0, h / 2);
  c.lineTo(w, h / 2);
  c.stroke();
  c.setLineDash([]);
  c.fillStyle = "#000";
  c.font = "600 12px system-ui";
  c.fillText("White", 14, 20);
  c.fillText("Black", 14, h - 12);
  line();
  c.strokeStyle = "#343b43";
  c.lineWidth = 2;
  c.stroke();
  review.positions.forEach((p, i) => {
    if (n > 50 && i !== active && i !== hover && !(review.moves[i - 1]?.loss >= 10)) return;
    c.fillStyle = i ? gradeStyle[review.moves[i - 1].grade][1] : "#ddd";
    c.strokeStyle = "#26282f";
    c.lineWidth = 1.5;
    c.beginPath();
    c.arc(x(i), y(p), i === active ? 5.5 : n > 50 ? 2.5 : 4, 0, 2 * Math.PI);
    c.fill();
    c.stroke();
  });
  for (const i of [active, hover]) {
    if (i < 0) continue;
    c.beginPath();
    c.moveTo(x(i), 0);
    c.lineTo(x(i), h);
    c.strokeStyle = i === active ? "#000" : "#737b87";
    c.lineWidth = i === active ? 2 : 1;
    c.stroke();
  }
  const tip = $("plotTip");
  tip.hidden = hover < 0;
  const label = (i) => notation(review.moves[i - 1]) + " (" + evaluation(review.positions[i]) + ")";
  if (hover >= 0) {
    tip.textContent = label(hover);
    tip.style.left = Math.min(w - 76, Math.max(76, x(hover))) + "px";
    tip.style.top = y(review.positions[hover]) < h / 2 ? "63%" : "10%";
  }
  chart.setAttribute("aria-valuenow", active);
  chart.setAttribute("aria-valuetext", label(active));
}
function diagram(fen, move, arrow, canvas = $("diagram"), colors = current.tiles) {
  const [pale, deep] = colors;
  const c = canvas.getContext("2d"),
    cells = fen.split(" ")[0].split("/");
  const files = "abcdefgh";
  const at = (s) => [files.indexOf(s[0]) * 80 + 40, (8 - Number(s[1])) * 80 + 40];
  canvas.setAttribute(
    "aria-label",
    "Position " + cells.join("/") + (arrow ? " with best move " + arrow : ""),
  );
  cells.forEach((row, j) => {
    const pieces = row.replace(/[1-8]/g, (n) => " ".repeat(Number(n)));
    for (let i = 0; i < 8; i++) {
      const name = files[i] + (8 - j),
        light = (j + i) % 2 === 0;
      c.fillStyle = move?.includes(name) ? (light ? "#b2f5ef" : "#5ccecb") : light ? pale : deep;
      c.fillRect(i * 80, j * 80, 80, 80);
      const piece = pieces[i],
        k = "pnbrqk".indexOf(piece.toLowerCase());
      if (k >= 0 && sprites.naturalWidth)
        c.drawImage(
          sprites,
          128 * k,
          piece === piece.toUpperCase() ? 128 : 0,
          128,
          128,
          i * 80,
          j * 80,
          80,
          80,
        );
      c.fillStyle = "#000";
      c.font = "bold 17px system-ui";
      if (!i) c.fillText(8 - j, 3, j * 80 + 18);
      if (j === 7) c.fillText(files[i], i * 80 + 66, 636);
    }
  });
  if (!arrow) return;
  const [ax, ay] = at(arrow),
    [bx, by] = at(arrow.slice(2));
  c.save();
  c.translate(ax, ay);
  c.rotate(Math.atan2(by - ay, bx - ax));
  const d = Math.hypot(bx - ax, by - ay);
  c.beginPath();
  c.moveTo(0, -8);
  c.lineTo(d - 34, -8);
  c.lineTo(d - 34, -23);
  c.lineTo(d, 0);
  c.lineTo(d - 34, 23);
  c.lineTo(d - 34, 8);
  c.lineTo(0, 8);
  c.closePath();
  c.fillStyle = "#159266e0";
  c.fill();
  c.restore();
}
function showPosition() {
  const { positions, moves } = review;
  const i = Math.min(moves.length, reviewIndex),
    m = moves[i - 1],
    p = positions[i];
  const previous = positions[i - 1],
    stopped = reviewIndex > moves.length;
  $("earlier").disabled = i === 0 && !stopped;
  $("later").disabled = reviewIndex >= current.turns.length;
  const header = $("moveTitle");
  header.replaceChildren();
  add(header, "strong", "", stopped ? reason(current.report) : m ? notation(m) : "Initial position");
  if (m && !stopped) add(header, "span", "grade", m.grade);
  $("numberEval").textContent =
    (previous && !stopped ? evaluation(previous) + " → " : "") + evaluation(p);
  $("reviewScore").textContent = evaluation(p);
  $("turnLabel").textContent = p.terminal
    ? clean(p.terminal)
    : (p.fen.split(" ")[1] === "w" ? "White" : "Black") + " to play";
  const list = $("variations");
  list.replaceChildren();
  const reset = () => {
    $("actual").textContent = notation(m);
    diagram(p.fen, m?.uci, p.lines[0]?.steps[0][0]);
    for (const b of list.querySelectorAll("button")) b.classList.remove("active");
  };
  reset();
  variations(list, p, (button, label, fen, uci, arrow) => {
    v.pause();
    reset();
    button.classList.add("active");
    $("actual").textContent = "Back to game";
    diagram(fen, uci, arrow);
    $("turnLabel").textContent = "Previewing " + label;
  });
  drawPlot();
}
function variations(list, source, preview) {
  source.lines.forEach((line) => {
    const row = add(list, "div", "pv");
    add(row, "strong", "", evaluation(line)).title = "Depth " + line.depth;
    let index = Number(source.fen.split(" ")[5]) * 2 + (source.fen.split(" ")[1] === "b" ? 1 : 0);
    for (const [j, [uci, san, fen]] of line.steps.entries()) {
      const label =
        (index % 2 === 0 ? index / 2 + ". " : j === 0 ? Math.floor(index / 2) + "… " : "") + san;
      const b = add(row, "button", "", label);
      b.onclick = () => preview(b, label, fen, uci, line.steps[j + 1]?.[0]);
      index++;
    }
  });
}
