const GATEWAY_STATION = "gateway";

const INTAKE_STATION = "intake";

const LEDGER_STATION = "ledger";

const SCHEDULER_STATION = "scheduler";

const WORKERS_STATION = "workers";

const OUTBOX_STATION = "outbox";

const DONE_STATION = "done";

const WAITING_STATE = "WAITING";

const QUEUED_STATE = "QUEUED";

const RUNNING_STATE = "RUNNING";

const READY_STATE = "READY";

const POSTED_STATE = "POSTED";

const CANCELLED_STATE = "CANCELLED";

const FAILED_STATE = "FAILED";

const STATIONS = [
  {
    key: GATEWAY_STATION,
    label: "Gateway",
    module: "adapters/gateway_web.py",
    note: "a typed line becomes a message; requests do not live here"
  },
  {
    key: INTAKE_STATION,
    label: "Intake",
    module: "intake/rules.py",
    note: "a burst is read as new, amend, cancel, answer or chatter"
  },
  {
    key: LEDGER_STATION,
    label: "Ledger",
    module: "domain/chat_state.py",
    note: "the fold and the state machine; a request waiting on another parks here"
  },
  {
    key: SCHEDULER_STATION,
    label: "Scheduler",
    module: "actor/scheduler.py",
    note: "queued, in priority order, until a slot is free"
  },
  {
    key: WORKERS_STATION,
    label: "Workers",
    module: "workers/worker.py",
    note: "running, one token per request and two when it is hedged"
  },
  {
    key: OUTBOX_STATION,
    label: "Outbox",
    module: "outbox/outbox.py",
    note: "ready; the revision fence decides, then the post goes out"
  }
];

const MAX_TOKENS_SHOWN = 3;

const SHORT_ID_LENGTH = 8;

const NO_TOKENS = 0;

function shortIdOf(requestId) {
  const shortened = requestId.slice(-SHORT_ID_LENGTH);

  return shortened;
}

export function stationForState(stateName) {
  let station = LEDGER_STATION;

  if (stateName === WAITING_STATE) {
    station = LEDGER_STATION;
  }

  if (stateName === QUEUED_STATE) {
    station = SCHEDULER_STATION;
  }

  if (stateName === RUNNING_STATE) {
    station = WORKERS_STATION;
  }

  if (stateName === READY_STATE) {
    station = OUTBOX_STATION;
  }

  if (stateName === POSTED_STATE) {
    station = DONE_STATION;
  }

  if (stateName === CANCELLED_STATE) {
    station = DONE_STATION;
  }

  if (stateName === FAILED_STATE) {
    station = DONE_STATION;
  }

  return station;
}

function serverRowsById(rows) {
  const byId = {};

  for (let index = 0; index < rows.length; index = index + 1) {
    const one = rows[index];

    byId[String(one.request_id)] = one;
  }

  return byId;
}

export function tokensFor(projection, rows) {
  const byId = serverRowsById(rows);

  const tokens = [];

  for (let index = 0; index < projection.requests.length; index = index + 1) {
    const one = projection.requests[index];

    const served = byId[one.requestId];

    let stateName = "";

    let revision = "";

    let station = INTAKE_STATION;

    if (served === undefined) {
      if (one.kind !== null) {
        station = LEDGER_STATION;
      }
    } else {
      stateName = String(served.state);

      revision = String(served.revision);

      station = stationForState(stateName);
    }

    const token = {
      requestId: one.requestId,
      seq: one.seq,
      requester: one.requester,
      question: one.question,
      kind: one.kind,
      state: stateName,
      revision: revision,
      station: station
    };

    tokens.push(token);
  }

  return tokens;
}

function tokensAt(tokens, station) {
  const here = [];

  for (let index = 0; index < tokens.length; index = index + 1) {
    const one = tokens[index];

    if (one.station === station) {
      here.push(one);
    }
  }

  return here;
}

function buildToken(token) {
  const chip = document.createElement("span");

  chip.className = "token";

  chip.dataset.requestId = token.requestId;

  chip.dataset.station = token.station;

  chip.dataset.state = token.state;

  chip.dataset.revision = token.revision;

  chip.dataset.seq = String(token.seq);

  if (token.kind !== null) {
    chip.dataset.kind = token.kind;
  }

  chip.title = token.requester + ": " + token.question;

  chip.textContent = "#" + token.seq + " " + shortIdOf(token.requestId);

  return chip;
}

function fillTray(tray, here) {
  let shown = 0;

  while (shown < here.length && shown < MAX_TOKENS_SHOWN) {
    const one = here[shown];

    tray.append(buildToken(one));

    shown = shown + 1;
  }

  const hidden = here.length - shown;

  if (hidden > NO_TOKENS) {
    const more = document.createElement("span");

    more.className = "moreTokens";

    more.dataset.hidden = String(hidden);

    more.textContent = "+" + hidden;

    tray.append(more);
  }
}

function buildStation(station, here) {
  const box = document.createElement("div");

  box.className = "station";

  if (here.length === NO_TOKENS) {
    box.classList.add("stationEmpty");
  }

  box.dataset.station = station.key;

  box.dataset.count = String(here.length);

  box.dataset.module = station.module;

  box.title = station.note;

  const head = document.createElement("div");

  head.className = "stationHead";

  const name = document.createElement("span");

  name.className = "stationName";

  name.textContent = station.label;

  const count = document.createElement("span");

  count.className = "stationCount";

  count.textContent = String(here.length);

  head.append(name, count);

  const where = document.createElement("code");

  where.className = "stationModule";

  where.textContent = station.module;

  const tray = document.createElement("div");

  tray.className = "stationTokens";

  fillTray(tray, here);

  box.append(head, where, tray);

  return box;
}

function buildDoneRail(finished) {
  const rail = document.createElement("div");

  rail.className = "doneRail";

  rail.dataset.station = DONE_STATION;

  rail.dataset.count = String(finished.length);

  const label = document.createElement("span");

  label.className = "doneLabel";

  label.textContent = "Left the map";

  rail.append(label);

  if (finished.length === NO_TOKENS) {
    const empty = document.createElement("span");

    empty.className = "doneEmpty";

    empty.textContent = "nothing finished yet";

    rail.append(empty);

    return rail;
  }

  for (let index = 0; index < finished.length; index = index + 1) {
    const one = finished[index];

    const chip = buildToken(one);

    chip.classList.add("tokenDone");

    rail.append(chip);
  }

  return rail;
}

export function renderMap(holder, projection, rows) {
  const tokens = tokensFor(projection, rows);

  holder.replaceChildren();

  const rail = document.createElement("div");

  rail.className = "stationRail";

  for (let index = 0; index < STATIONS.length; index = index + 1) {
    const station = STATIONS[index];

    const here = tokensAt(tokens, station.key);

    rail.append(buildStation(station, here));
  }

  const finished = tokensAt(tokens, DONE_STATION);

  holder.append(rail, buildDoneRail(finished));
}
