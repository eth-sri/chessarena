// Only interpret bold and inline code. Player text must never become HTML or links.
function replyText(parent, text) {
  let start = 0;
  for (const match of text.matchAll(/\*\*([^*\n]+)\*\*|`([^`\n]+)`/g)) {
    parent.append(text.slice(start, match.index));
    add(parent, match[1] ? "strong" : "code", "", match[1] || match[2]);
    start = match.index + match[0].length;
  }
  parent.append(text.slice(start));
}

// Keep the transcript synchronized when paused or scrubbing.
function messagePanel(id, jumpToMessage, timestamp = clock) {
  const panel = $(id), head = add(panel, "div", "replyHead");
  const label = add(head, "h3", "replyTitle", "Player messages");
  label.prepend(icon("chat"));
  const speaker = add(head, "div", "replyMeta");
  const toggle = add(head, "button", "replyToggle");
  const preview = add(panel, "div", "replyPreview");
  const body = add(preview, "div", "replyText");
  body.setAttribute("aria-live", "polite");
  const more = add(preview, "button", "replyMore");
  const history = add(panel, "div", "replyHistory");
  history.id = id + "History";
  toggle.setAttribute("aria-controls", history.id);
  let match, rows, latest, count, selected, open = false;

  function clamp() {
    if (!preview.hidden && body.clientHeight)
      more.hidden = !body.classList.contains("expanded") && body.scrollHeight <= body.clientHeight + 1;
  }
  new ResizeObserver(clamp).observe(body);
  more.onclick = () => {
    const full = body.classList.toggle("expanded");
    more.textContent = full ? "Show less" : "Read more";
    more.setAttribute("aria-expanded", String(full));
  };

  function describe(parent, row) {
    playerLabel(parent, match.report || match, row.side);
    const turn = row.ply ? "Move " + row.number : "Practice";
    add(parent, "span", "replyTurn", turn);
    if (row.at == null && !row.ply) return;
    const seek = add(parent, "button", "replyTime", row.at == null ? "View move" : timestamp(row.at));
    seek.title = "Jump to " + (row.at == null ? turn : seek.textContent);
    seek.setAttribute("aria-label", seek.title);
    seek.onclick = () => {
      if (open) toggle.click();
      // Several replies can share one timestamp.
      selected = row;
      jumpToMessage(row);
    };
  }

  function render() {
    const row = rows[latest];
    label.hidden = !open && !!row;
    speaker.hidden = preview.hidden = open || !row;
    history.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    toggle.replaceChildren(open ? "Collapse" : (row ? "Messages" : "Show all") + " (" + count + ")", icon("chevron"));
    if (!open) history.replaceChildren();
    if (open) {
      const scroll = history.scrollTop, height = history.scrollHeight;
      history.replaceChildren();
      for (let i = count - 1; i >= 0; i--) {
        const entry = add(history, "div", "replyEntry");
        entry.classList.toggle("current", i === latest);
        describe(add(entry, "div", "replyMeta"), rows[i]);
        replyText(add(entry, "div", "replyText"), rows[i].text);
      }
      // Keep the text being read in place when the playback position changes.
      history.scrollTop = scroll ? scroll + history.scrollHeight - height : 0;
    } else if (row) {
      speaker.replaceChildren();
      describe(speaker, row);
      body.replaceChildren();
      replyText(body, row.text);
      body.classList.remove("expanded");
      more.setAttribute("aria-expanded", "false");
      more.textContent = "Read more";
      clamp();
    }
  }

  toggle.onclick = () => {
    open = !open;
    history.scrollTop = 0;
    render();
    if (open && latest >= 0) {
      const active = history.children[count - latest - 1];
      history.scrollTop = active.offsetTop;
    }
  };

  return (game, messages, cursor, boardMode = false) => {
    const changed = match?.id !== game.id;
    if (selected && (changed || (boardMode ? selected.ply !== cursor : Math.abs(selected.at - cursor) > .005)))
      selected = null;
    const index = selected ? messages.indexOf(selected)
      : messages.findLastIndex(m => boardMode ? m.ply <= cursor : m.at <= cursor + .005);
    const available = messages.length;
    if (!changed && latest === index && count === available && rows === messages) return;
    if (changed || !available) open = false;
    match = game;
    const sameHistory = !changed && count === available && rows === messages;
    rows = messages;
    latest = index;
    count = available;
    panel.hidden = !count;
    if (!count) return;
    if (open && sameHistory) {
      history.querySelector(".current")?.classList.remove("current");
      if (index >= 0) history.children[count - index - 1].classList.add("current");
    } else render();
  };
}
