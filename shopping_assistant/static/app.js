"use strict";
const $ = (id) => document.getElementById(id);
const ORDINAL = ["first", "second", "third", "fourth", "fifth"];
const SWATCH = { blue: "#2f62c9", red: "#c43131", green: "#3b8750", gray: "#8a9099", brown: "#7a5236", black: "#1b1b1d", white: "#fff", beige: "#dccbaa", tan: "#cda878", pink: "#e79ab2", purple: "#7b52a8", orange: "#e07b2c", yellow: "#ecc93f", navy: "#1f2f57", silver: "#c3c8ce", gold: "#c9a145", ivory: "#f5f0df", cream: "#f3ead0", teal: "#2a7f80" };
let chat = null, log = [], state = {}, busy = false;

// Every piece of data goes through here, and only ever as text.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k in node) node[k] = v;
    else node.setAttribute(k, v);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== ""));
  return node;
}

async function api(action, data) {
  let res;
  try {
    res = await fetch(`/api/${action}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ chat, ...data }) });
  } catch {
    throw new Error("Can't reach the assistant. Is it still running in your terminal?");
  }
  const body = await res.json();
  if (!res.ok) throw new Error(body.error);
  return body;
}

function lines(text) {
  return text ? text.split("\n").filter(Boolean).map((t) => el("p", {}, t)) : [];
}

function card(c, i, usable) {
  const look = [c.color, c.material].filter(Boolean).join(" ");
  const swatch = SWATCH[c.color] ? el("span", { className: "swatch", ariaHidden: "true" }) : null;
  if (swatch) swatch.style.background = SWATCH[c.color];
  return el("li", { className: "card" },
    el("h3", { title: c.name }, c.name),
    el("div", { className: c.priced ? "price" : "price unknown" }, c.priced ? c.price : "Price not listed"),
    look ? el("div", { className: "look" }, swatch, look) : null,
    c.features.length ? el("p", { className: "facts" }, c.features.join(", ")) : null,
    c.sizes.length ? el("p", { className: "facts" }, `In stock: ${c.sizes.join(", ")}`) : null,
    c.reason ? el("p", { className: "why" }, c.reason) : null,
    usable ? el("div", { className: "tools" },
      el("button", { type: "button", disabled: busy, ariaLabel: `Details of ${c.name}`, onclick: () => send(`tell me more about the ${ORDINAL[i]} one`) }, "Details"),
      el("label", {}, el("input", { type: "checkbox", className: "pick", ariaLabel: `Compare ${c.name}`, value: String(i + 1), onchange: updateCompare }), "Compare")) : null);
}

function updateCompare() {
  const picked = [...document.querySelectorAll(".pick:checked")];
  $("compare").hidden = picked.length < 2;
  $("compare").textContent = `Compare these ${picked.length}`;
  if (picked.length > 1) $("compare").scrollIntoView({ block: "nearest" });
  $("compare").onclick = () => send(`compare ${picked.map((p) => p.value).join(" and ")}`);
}

function turnView(t, last, usable) {
  const out = [];
  if (t.you) out.push(el("div", { className: "you" }, el("p", {}, t.you)));
  if (t.did) out.push(el("div", { className: "did" }, t.did));
  if (t.error) return [...out, el("div", { className: "reply", role: "alert" }, el("p", { className: "error" }, t.error))];
  if (t.waiting) return [...out, el("div", { className: "reply did" }, "Looking\u2026")];
  out.push(el("div", { className: "reply" },
    t.warning ? el("p", { className: "warning" }, t.warning) : null,
    ...lines(t.before),
    t.cards.length ? el("ul", { className: "cards" }, ...t.cards.map((c, i) => card(c, i, usable))) : null,
    usable && t.cards.length > 1 ? el("button", { id: "compare", type: "button", hidden: true, disabled: busy }) : null,
    ...lines(t.after),
    last && state.question ? el("div", { className: "answers" }, ...state.question.answers.map((a) =>
      el("button", { type: "button", disabled: busy, onclick: () => send(a) }, a[0].toUpperCase() + a.slice(1)))) : null));
  return out;
}

function welcome() {
  return el("div", { className: "welcome" },
    el("h2", {}, "What are you shopping for?"),
    el("p", {}, "Describe it in your own words. Mention limits like a budget or a material you avoid, and they'll be respected."),
    el("div", { className: "examples" }, ...state.examples.map((x) => el("button", { type: "button", disabled: busy, onclick: () => send(x) }, x))));
}

function preference(p) {
  return el("li", {}, el("strong", {}, p.label), el("q", {}, p.said),
    el("button", { type: "button", disabled: busy, ariaLabel: `Remove ${p.label}`, onclick: () => run("forget", { slot: p.slot, value: p.value, polarity: p.polarity, scope: p.scope }) }, "Remove"));
}

const SOURCE = { memory: "saved", visit: "this chat" };

function render(scroll = true) {
  // Numbers in "compare 1 and 3" refer to the latest search, so only its cards have buttons.
  const latest = log.findLastIndex((t) => t.searched);
  $("log").replaceChildren(...(log.length ? log.flatMap((t, i) => turnView(t, i === log.length - 1, i === latest)) : [welcome()]));

  $("filters").hidden = !state.filters.length && !state.topic;
  $("filters").replaceChildren(
    state.topic ? el("span", { className: "topic" }, `Searching: ${state.topic}`) : "",
    ...state.filters.map((f) => el("span", { className: `chip ${f.source}` }, f.label,
      SOURCE[f.source] ? el("small", {}, SOURCE[f.source]) : null,
      el("button", { type: "button", disabled: busy, ariaLabel: `Remove filter ${f.label}`, title: SOURCE[f.source] ? "Set aside for this search" : "Remove", onclick: () => run("drop_filter", { slot: f.slot, value: f.value }) }, "\u00d7"))));

  $("saved").replaceChildren(...state.saved.map(preference));
  $("none").hidden = state.saved.length > 0;
  $("visit").replaceChildren(...state.visit.map(preference));
  $("visit-part").hidden = !state.visit.length;
  $("count").textContent = state.saved.length || "";
  for (const id of ["send", "new", "erase"]) $(id).disabled = busy;

  if (scroll) {
    const mine = [...document.querySelectorAll(".you, .did")].filter((n) => !n.classList.contains("reply")).pop();
    if (mine) mine.scrollIntoView({ block: "start" });
  }
}

function accept(body) {
  const { turn, log: whole, chat: id, ...rest } = body;
  if (id) { chat = id; sessionStorage.setItem("chat", id); }
  if (whole) log = whole;
  if (turn) log.push(turn);
  state = { ...state, ...rest };
}

async function run(action, data = {}, waiting = null) {
  if (busy) return;
  busy = true;
  if (waiting) log.push(waiting);
  render(Boolean(waiting));
  let error = null;
  try {
    const body = await api(action, data);
    if (waiting) log.pop();
    accept(body);
  } catch (e) {
    error = e;
    if (waiting) log.pop();
    log.push({ you: waiting?.you, error: e.message });
  }
  busy = false;
  render(Boolean(waiting) || action === "drop_filter" || action === "open" || Boolean(error));
  return !error;
}

async function send(text) {
  const box = $("message");
  text = text.trim();
  if (!text || busy) return;
  if (box.value.trim() === text) { box.value = ""; grow(); }
  const ok = await run("message", { message: text }, { you: text, waiting: true });
  if (!ok && !box.value) { box.value = text; grow(); }
  if (matchMedia("(hover: hover)").matches) box.focus();
}

function grow() {
  const box = $("message");
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight + 2}px`;
}

function memoryPanel(open) {
  $("memory").classList.toggle("open", open);
  $("show-memory").setAttribute("aria-expanded", String(open));
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); send($("message").value); });
$("message").addEventListener("input", grow);
$("message").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send($("message").value); }
});
$("show-memory").addEventListener("click", () => memoryPanel(!$("memory").classList.contains("open")));
$("new").addEventListener("click", async () => { memoryPanel(false); await run("open", { chat: null }); $("message").focus(); });
$("erase").addEventListener("click", () => $("confirm").showModal());
$("confirm").addEventListener("close", () => {
  if ($("confirm").returnValue === "erase") { memoryPanel(false); run("erase"); }
  $("confirm").returnValue = "";
});

(async () => {
  try {
    chat = sessionStorage.getItem("chat");
    accept(await api("open", {}));
    $("about").textContent = state.about === "rules" ? "No language model" : state.about;
    render();
  } catch (e) {
    $("log").replaceChildren(el("p", { className: "error", role: "alert" }, e.message));
  }
})();
