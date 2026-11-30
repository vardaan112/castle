"use strict";

import { renderLanes } from "./lanes.js";
import { renderMap } from "./map.js";
import { foldEvents } from "./projection.js";

const DEFAULT_CHAT_ID = "demo";

function chatIdFromUrl() {
  const asked = new URLSearchParams(window.location.search).get("chat");
  return asked && asked.trim() !== "" ? asked.trim() : DEFAULT_CHAT_ID;
}

const CHAT_ID = chatIdFromUrl();
const POLL_MS = 400;
const STATUS_PREFIXES = ["On it", "Updated", "Quick take", "Still working"];
const ACK_EMOJI = "\u{1F440}";
const CANCEL_EMOJI = "\u{1F44C}";
const BOT_NAME = "Rook";
const PAYLOAD_FIELDS_SHOWN_ALREADY = ["chat_id", "request_id", "version", "type"];

const state = {
  sender: null,
  users: [],
  feedAfter: 0,
  eventsAfter: 0,
  replyTo: null,
  replyText: "",
  entriesById: new Map(),
  reactionsFor: new Map(),
  colourForRequest: new Map(),
  eventsByRequest: new Map(),
  requestForPostKey: new Map(),
  projectionById: new Map(),
  lastRequestRows: [],
  eventRows: [],
  inspecting: null,
};

function el(id) {
  return document.getElementById(id);
}

async function getJson(path) {
  const answered = await fetch(path, { headers: { Accept: "application/json" } });
  if (!answered.ok) {
    throw new Error(path + " answered " + answered.status);
  }
  return answered.json();
}

async function postJson(path, body) {
  const answered = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!answered.ok) {
    throw new Error(path + " answered " + answered.status);
  }
  return answered.json();
}

function timeOf(stamp) {
  const when = new Date(stamp);
  if (Number.isNaN(when.getTime())) {
    return "";
  }
  return when.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function looksLikeAStatus(text) {
  for (const one of STATUS_PREFIXES) {
    if (text.startsWith(one)) {
      return true;
    }
  }
  return false;
}

function colourFor(requestId) {
  if (requestId === null || requestId === undefined) {
    return "transparent";
  }
  if (!state.colourForRequest.has(requestId)) {
    const taken = state.colourForRequest.size;
    const hue = (taken * 67 + 200) % 360;
    state.colourForRequest.set(requestId, "hsl(" + hue + " 62% 55%)");
  }
  return state.colourForRequest.get(requestId);
}

function renderUsers() {
  const holder = el("userSwitcher");
  holder.replaceChildren();
  for (const one of state.users) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = one;
    button.setAttribute("aria-pressed", String(one === state.sender));
    button.addEventListener("click", function () {
      state.sender = one;
      renderUsers();
      el("message").focus();
    });
    holder.append(button);
  }
}

function displayNameFor(entry) {
  return entry.kind === "post" ? BOT_NAME : entry.sender;
}

function quotedTextFor(entry) {
  if (!entry.reply_to) {
    return null;
  }
  const quoted = state.entriesById.get(entry.reply_to);
  if (!quoted) {
    return null;
  }
  return displayNameFor(quoted) + ": " + quoted.text;
}

function buildTurn(entry) {
  const item = document.createElement("li");
  const fromBot = entry.kind === "post";
  const isStatus = fromBot && looksLikeAStatus(entry.text);
  item.className = "turn " + (fromBot ? "fromBot" : "fromMember") + (isStatus ? " status" : "");
  item.dataset.messageId = entry.message_id;

  const meta = document.createElement("div");
  meta.className = "meta";
  const who = document.createElement("span");
  who.className = "sender";
  who.textContent = displayNameFor(entry);
  const when = document.createElement("span");
  when.textContent = timeOf(entry.at);
  meta.append(who, when);

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const quoted = quotedTextFor(entry);
  if (quoted !== null) {
    const quote = document.createElement("div");
    quote.className = "quote";
    quote.textContent = quoted;
    bubble.append(quote);
  }
  const body = document.createElement("span");
  body.textContent = entry.text;
  bubble.append(body);

  const reply = document.createElement("button");
  reply.type = "button";
  reply.className = "replyButton";
  reply.textContent = "Reply";
  reply.addEventListener("click", function () {
    state.replyTo = entry.message_id;
    state.replyText = displayNameFor(entry) + ": " + entry.text;
    renderReplyingTo();
    el("message").focus();
  });

  const foot = document.createElement("div");
  foot.className = "footRow";
  foot.append(reply);

  const emojis = state.reactionsFor.get(entry.message_id);
  if (emojis && emojis.size > 0) {
    const reactions = document.createElement("div");
    reactions.className = "reactions";
    for (const one of emojis) {
      const chip = document.createElement("span");
      chip.className = "reaction";
      chip.textContent = one;
      chip.title = one === ACK_EMOJI ? "seen" : one === CANCEL_EMOJI ? "cancelled" : one;
      reactions.append(chip);
    }
    foot.append(reactions);
  }

  item.append(meta, bubble, foot);
  return item;
}

function renderTranscript() {
  const holder = el("transcript");
  const shown = [];
  for (const entry of state.entriesById.values()) {
    if (entry.kind !== "reaction") {
      shown.push(entry);
    }
  }
  if (shown.length === 0) {
    return;
  }
  const atBottom = holder.scrollHeight - holder.scrollTop - holder.clientHeight < 80;
  const inner = document.createElement("div");
  inner.className = "transcriptInner";
  for (const entry of shown) {
    inner.append(buildTurn(entry));
  }
  holder.replaceChildren(inner);
  if (atBottom) {
    holder.scrollTop = holder.scrollHeight;
  }
}

function renderReplyingTo() {
  const holder = el("replyingTo");
  if (state.replyTo === null) {
    holder.classList.add("hidden");
    return;
  }
  holder.classList.remove("hidden");
  el("replyingText").textContent = "Replying to " + state.replyText;
}

function renderRequests(rows) {
  const holder = el("requestRows");
  state.lastRequestRows = rows;
  holder.replaceChildren();
  if (rows.length === 0) {
    const empty = document.createElement("tr");
    empty.className = "empty";
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.textContent = "Nothing running.";
    empty.append(cell);
    holder.append(empty);
    return;
  }
  for (const row of rows) {
    const line = document.createElement("tr");
    const shortId = row.request_id.slice(-8);
    const cells = [shortId, row.requester, null, row.revision, row.cost_class, row.attempts];
    for (const value of cells) {
      const cell = document.createElement("td");
      if (value === null) {
        const badge = document.createElement("span");
        badge.className = "state " + row.state;
        badge.textContent = row.state;
        cell.append(badge);
      } else {
        cell.textContent = String(value);
      }
      line.append(cell);
    }
    line.title = row.question;
    line.className = "pick";
    line.tabIndex = 0;
    if (row.request_id === state.inspecting) {
      line.classList.add("picked");
    }
    line.addEventListener("click", function () {
      openInspector(row.request_id);
    });
    line.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openInspector(row.request_id);
      }
    });
    holder.append(line);
  }
}

function appendEvents(rows) {
  const holder = el("events");
  if (rows.length > 0) {
    const placeholder = holder.querySelector(".empty");
    if (placeholder) {
      placeholder.remove();
    }
  }
  for (const row of rows) {
    rememberEvent(row);
    const item = document.createElement("li");
    item.style.borderLeftColor = colourFor(row.request_id);
    const version = document.createElement("span");
    version.className = "version";
    version.textContent = row.version;
    const kind = document.createElement("span");
    kind.textContent = row.kind;
    item.append(version, kind);
    if (row.request_id) {
      item.title = row.request_id;
    }
    holder.append(item);
  }
  holder.scrollTop = holder.scrollHeight;
}

function ownerOf(row) {
  const payload = row.payload;
  let postKey = null;
  if (payload !== null && typeof payload === "object" && payload.post_key) {
    postKey = String(payload.post_key);
  }
  if (row.request_id) {
    if (postKey !== null) {
      state.requestForPostKey.set(postKey, row.request_id);
    }
    return row.request_id;
  }
  if (postKey !== null && state.requestForPostKey.has(postKey)) {
    return state.requestForPostKey.get(postKey);
  }
  return null;
}

function rememberEvent(row) {
  const owner = ownerOf(row);
  if (owner === null) {
    return;
  }
  if (!state.eventsByRequest.has(owner)) {
    state.eventsByRequest.set(owner, []);
  }
  state.eventsByRequest.get(owner).push(row);
}

function shortIdOf(requestId) {
  return requestId.slice(-8);
}

function describeScalar(value) {
  if (value === null || value === undefined) {
    return "";
  }
  if (typeof value === "object") {
    return JSON.stringify(value);
  }
  return String(value);
}

function flattenInto(details, path, value) {
  if (path.endsWith("chat_id")) {
    return;
  }
  if (value === null || value === undefined) {
    return;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return;
    }
    const parts = [];
    for (const one of value) {
      parts.push(describeScalar(one));
    }
    details.push([path, parts.join(", ")]);
    return;
  }
  if (typeof value === "object") {
    for (const name of Object.keys(value)) {
      flattenInto(details, path + "." + name, value[name]);
    }
    return;
  }
  const described = String(value);
  if (described === "") {
    return;
  }
  details.push([path, described]);
}

function payloadDetailsOf(row) {
  const details = [];
  const payload = row.payload;
  if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
    return details;
  }
  for (const name of Object.keys(payload)) {
    if (PAYLOAD_FIELDS_SHOWN_ALREADY.includes(name)) {
      continue;
    }
    flattenInto(details, name, payload[name]);
  }
  return details;
}

function factsFor(projection) {
  const facts = [];
  facts.push(["Who", projection.requester]);
  facts.push(["Arrived", "#" + projection.seq]);
  facts.push(["State", projection.state]);
  facts.push(["Revision", String(projection.revision)]);
  let posted = "not posted yet";
  if (projection.posted_revision !== null) {
    posted = "revision " + projection.posted_revision;
  }
  facts.push(["Posted", posted]);
  facts.push(["Cost class", projection.cost_class]);
  let workers = "none";
  if (projection.active_workers.length > 0) {
    workers = projection.active_workers.join(", ");
  }
  facts.push(["Workers now", workers]);
  let waitsOn = "nothing";
  if (projection.depends_on.length > 0) {
    const shortened = [];
    for (const one of projection.depends_on) {
      shortened.push(shortIdOf(one));
    }
    waitsOn = shortened.join(", ");
  }
  facts.push(["Waits on", waitsOn]);
  return facts;
}

function renderInspectorFacts() {
  const question = el("inspectorQuestion");
  const holder = el("inspectorFacts");
  holder.replaceChildren();
  const projection = state.projectionById.get(state.inspecting);
  if (!projection) {
    question.textContent = "";
    return;
  }
  question.textContent = projection.question;
  for (const pair of factsFor(projection)) {
    const name = document.createElement("dt");
    name.textContent = pair[0];
    const value = document.createElement("dd");
    value.textContent = pair[1];
    holder.append(name, value);
  }
}

function renderInspectorSteps() {
  const holder = el("inspectorEvents");
  holder.replaceChildren();
  const rows = state.eventsByRequest.get(state.inspecting);
  if (!rows || rows.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Nothing recorded against this request yet.";
    holder.append(empty);
    return;
  }
  for (const row of rows) {
    const item = document.createElement("li");
    item.className = "step";
    item.style.borderLeftColor = colourFor(state.inspecting);
    const head = document.createElement("div");
    head.className = "stepHead";
    const version = document.createElement("span");
    version.className = "version";
    version.textContent = row.version;
    const kind = document.createElement("span");
    kind.className = "stepKind";
    kind.textContent = row.kind;
    head.append(version, kind);
    item.append(head);
    const details = payloadDetailsOf(row);
    if (details.length > 0) {
      const sheet = document.createElement("dl");
      sheet.className = "stepFields";
      for (const pair of details) {
        const name = document.createElement("dt");
        name.textContent = pair[0];
        const value = document.createElement("dd");
        value.textContent = pair[1];
        sheet.append(name, value);
      }
      item.append(sheet);
    }
    holder.append(item);
  }
}

function renderInspector() {
  const holder = el("inspector");
  if (state.inspecting === null) {
    holder.classList.add("hidden");
    return;
  }
  holder.classList.remove("hidden");
  el("inspectorId").textContent = shortIdOf(state.inspecting);
  renderInspectorFacts();
  renderInspectorSteps();
}

async function refreshProjections() {
  try {
    const page = await getJson("/chats/" + CHAT_ID + "/requests");
    state.projectionById.clear();
    for (const one of page.requests) {
      state.projectionById.set(one.request_id, one);
    }
  } catch (failure) {
    console.error("[rook] request projections failed", failure);
  }
}

async function openInspector(requestId) {
  state.inspecting = requestId;
  renderRequests(state.lastRequestRows);
  renderInspector();
  await refreshProjections();
  renderInspector();
}

function closeInspector() {
  state.inspecting = null;
  renderRequests(state.lastRequestRows);
  renderInspector();
}

function renderControls(controls) {
  el("speed").value = String(controls.fake_speed);
  el("speedOut").textContent = Number(controls.fake_speed).toFixed(2) + "×";
  const holder = el("readOnlyControls");
  holder.replaceChildren();
  const shown = [
    ["Mode", controls.mode],
    ["Store", controls.store],
    ["Require mention", controls.require_mention ? "on" : "off"],
    ["Hedging", controls.hedging_on ? "on" : "off"],
    ["Fast take", controls.fast_take_on ? "on" : "off"],
  ];
  for (const pair of shown) {
    const name = document.createElement("dt");
    name.textContent = pair[0];
    const value = document.createElement("dd");
    value.textContent = pair[1];
    holder.append(name, value);
  }
}

function renderLiveSystem() {
  const folded = foldEvents(state.eventRows);

  const rows = [];
  for (const one of state.projectionById.values()) {
    rows.push(one);
  }

  renderMap(el("pipelineMap"), folded, rows);
  renderLanes(el("requestLanes"), folded, rows);
}

async function pollOnce() {
  const feed = await getJson("/chats/" + CHAT_ID + "/feed?after=" + state.feedAfter);
  if (feed.entries.length > 0) {
    const placeholder = el("emptyState");
    if (placeholder) {
      placeholder.remove();
    }
    for (const entry of feed.entries) {
      if (entry.kind === "reaction") {
        if (!state.reactionsFor.has(entry.message_id)) {
          state.reactionsFor.set(entry.message_id, new Set());
        }
        state.reactionsFor.get(entry.message_id).add(entry.text);
      } else {
        state.entriesById.set(entry.message_id, entry);
      }
    }
    state.feedAfter = feed.next_after;
    renderTranscript();
  }

  const chatState = await getJson("/chats/" + CHAT_ID + "/state");
  renderRequests(chatState.requests);

  const events = await getJson("/chats/" + CHAT_ID + "/events?after=" + state.eventsAfter);
  if (events.events.length > 0) {
    appendEvents(events.events);
    state.eventsAfter = events.next_after;
    for (const one of events.events) {
      state.eventRows.push(one);
    }
  }

  await refreshProjections();

  renderLiveSystem();

  if (state.inspecting !== null) {
    renderInspector();
  }
}

async function poll() {
  try {
    await pollOnce();
  } catch (failure) {
    console.error("[rook] poll failed", failure);
  }
  window.setTimeout(poll, POLL_MS);
}

async function send() {
  const box = el("message");
  const text = box.value.trim();
  if (text === "" || state.sender === null) {
    return;
  }
  const body = { sender: state.sender, text: text };
  if (state.replyTo !== null) {
    body.reply_to = state.replyTo;
  }
  box.value = "";
  state.replyTo = null;
  state.replyText = "";
  renderReplyingTo();
  await postJson("/chats/" + CHAT_ID + "/messages", body);
  await pollOnce();
}

function wire() {
  el("composer").addEventListener("submit", function (event) {
    event.preventDefault();
    send();
  });

  el("message").addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      send();
    }
  });

  el("inspectorClose").addEventListener("click", function () {
    closeInspector();
  });

  el("cancelReply").addEventListener("click", function () {
    state.replyTo = null;
    state.replyText = "";
    renderReplyingTo();
  });

  el("addUserForm").addEventListener("submit", function (event) {
    event.preventDefault();
    const box = el("newUser");
    const name = box.value.trim().toLowerCase();
    if (name === "" || state.users.includes(name)) {
      return;
    }
    state.users.push(name);
    state.sender = name;
    box.value = "";
    renderUsers();
  });

  el("panelToggle").addEventListener("click", function () {
    const shell = document.querySelector(".shell");
    const hidden = shell.classList.toggle("panelHidden");
    this.setAttribute("aria-expanded", String(!hidden));
    this.textContent = hidden ? "Show events" : "Hide events";
  });

  const speed = el("speed");
  speed.addEventListener("input", function () {
    el("speedOut").textContent = Number(speed.value).toFixed(2) + "×";
  });
  speed.addEventListener("change", async function () {
    const controls = await postJson("/controls/speed", { fake_speed: Number(speed.value) });
    renderControls(controls);
  });
}

async function start() {
  wire();
  const known = await getJson("/users");
  state.users = known.users.slice();
  if (state.users.length > 0) {
    state.sender = state.users[0];
  }
  renderUsers();
  renderControls(await getJson("/controls"));
  renderLiveSystem();
  poll();
}

start();
