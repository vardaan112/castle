const SVG_NAMESPACE = "http://www.w3.org/2000/svg";

const WAITING_STATE = "WAITING";

const ARROW_HEAD_ID = "laneArrowHead";

const ARROW_GUTTER = 10;

const ARROW_BEND = 7;

const HALF = 2;

const FULL_PART = "full";

const MILESTONES = [
  { key: "RequestCreated", kind: "RequestCreated", part: null, label: "created" },
  { key: "RequestUnblocked", kind: "RequestUnblocked", part: null, label: "unblocked" },
  { key: "WorkerStarted", kind: "WorkerStarted", part: null, label: "running" },
  { key: "ResultReady", kind: "ResultReady", part: null, label: "ready" },
  { key: "PostedFull", kind: null, part: FULL_PART, label: "answered" }
];

const FLASH_RENDERS = 4;

const NO_DISCARDS = 0;

const NOTHING = 0;

const SHORT_ID_LENGTH = 8;

const seenDiscardsById = new Map();

const flashesLeftById = new Map();

function shortIdOf(requestId) {
  const shortened = requestId.slice(-SHORT_ID_LENGTH);

  return shortened;
}

function serverRowsById(rows) {
  const byId = {};

  for (let index = 0; index < rows.length; index = index + 1) {
    const one = rows[index];

    byId[String(one.request_id)] = one;
  }

  return byId;
}

function shouldFlash(requestId, discarded) {
  const seenBefore = seenDiscardsById.get(requestId);

  seenDiscardsById.set(requestId, discarded);

  if (seenBefore !== undefined && discarded > seenBefore) {
    flashesLeftById.set(requestId, FLASH_RENDERS);
  }

  const left = flashesLeftById.get(requestId);

  if (left === undefined || left <= NOTHING) {
    const quiet = false;

    return quiet;
  }

  flashesLeftById.set(requestId, left - 1);

  const flashing = true;

  return flashing;
}

function buildHeadChip(className, text) {
  const chip = document.createElement("span");

  chip.className = className;

  chip.textContent = text;

  return chip;
}

function buildLaneHead(request, served) {
  const head = document.createElement("div");

  head.className = "laneHead";

  head.append(buildHeadChip("laneSeq", "#" + request.seq));

  head.append(buildHeadChip("laneWho", request.requester));

  head.append(buildHeadChip("laneId", shortIdOf(request.requestId)));

  let stateName = "";

  let stateText = "not folded yet";

  let revisionText = "rev ?";

  if (served !== undefined) {
    stateName = String(served.state);

    stateText = stateName;

    revisionText = "rev " + served.revision;
  }

  const badge = buildHeadChip("state " + stateName, stateText);

  head.append(badge);

  if (request.kind !== null) {
    head.append(buildHeadChip("laneKind", request.kind));
  }

  head.append(buildHeadChip("laneRevision", revisionText));

  if (served !== undefined && served.posted_revision !== null) {
    head.append(buildHeadChip("lanePosted", "posted at " + served.posted_revision));
  }

  head.append(buildHeadChip("laneCost", request.costClass));

  return head;
}

function buildTrack(request) {
  const track = document.createElement("div");

  track.className = "laneTrack";

  for (let index = 0; index < MILESTONES.length; index = index + 1) {
    const milestone = MILESTONES[index];

    const stop = document.createElement("span");

    stop.className = "laneStop";

    stop.dataset.stop = milestone.key;

    stop.textContent = milestone.label;

    let reached = false;

    let told = milestone.label;

    if (milestone.kind !== null) {
      const when = request.enteredAt[milestone.kind];

      if (when !== undefined) {
        reached = true;

        told = milestone.kind + " at " + when;
      }
    }

    if (milestone.part !== null) {
      reached = request.postedParts.includes(milestone.part);

      told = "the " + milestone.part + " answer has gone out";
    }

    stop.dataset.reached = String(reached);

    stop.title = told;

    track.append(stop);
  }

  return track;
}

function buildParts(request) {
  const parts = document.createElement("div");

  parts.className = "laneParts";

  for (let index = 0; index < request.postedParts.length; index = index + 1) {
    const one = request.postedParts[index];

    const chip = document.createElement("span");

    chip.className = "lanePart";

    chip.dataset.part = one;

    chip.textContent = one;

    parts.append(chip);
  }

  return parts;
}

function buildFence(request, flashing) {
  const fence = document.createElement("span");

  fence.className = "laneFence";

  fence.dataset.discarded = String(request.discardedResults);

  fence.textContent = "fenced ×" + request.discardedResults;

  fence.title = "the revision fence threw away " + request.discardedResults + " result(s)";

  if (flashing) {
    fence.classList.add("flashing");
  }

  return fence;
}

function buildWaits(request, served) {
  const waits = document.createElement("span");

  waits.className = "laneWaits";

  const shortened = [];

  for (let index = 0; index < request.dependsOn.length; index = index + 1) {
    shortened.push(shortIdOf(request.dependsOn[index]));
  }

  let lead = "after ";

  if (served !== undefined && String(served.state) === WAITING_STATE) {
    lead = "waits on ";
  }

  waits.textContent = lead + shortened.join(", ");

  return waits;
}

function buildLane(request, served) {
  const lane = document.createElement("li");

  lane.className = "lane";

  lane.dataset.requestId = request.requestId;

  lane.dataset.seq = String(request.seq);

  lane.dataset.discarded = String(request.discardedResults);

  lane.dataset.dependsOn = request.dependsOn.join(",");

  if (request.kind !== null) {
    lane.dataset.kind = request.kind;
  }

  if (served !== undefined) {
    lane.dataset.state = String(served.state);

    lane.dataset.revision = String(served.revision);
  }

  lane.append(buildLaneHead(request, served));

  const question = document.createElement("p");

  question.className = "laneQuestion";

  question.textContent = request.question;

  lane.append(question);

  lane.append(buildTrack(request));

  const foot = document.createElement("div");

  foot.className = "laneFoot";

  foot.append(buildParts(request));

  const flashing = shouldFlash(request.requestId, request.discardedResults);

  if (request.discardedResults > NO_DISCARDS) {
    lane.classList.add("fenced");

    foot.append(buildFence(request, flashing));
  }

  if (request.dependsOn.length > NOTHING) {
    lane.classList.add("dependent");

    foot.append(buildWaits(request, served));
  }

  lane.append(foot);

  return lane;
}

function buildArrowHead() {
  const defs = document.createElementNS(SVG_NAMESPACE, "defs");

  const marker = document.createElementNS(SVG_NAMESPACE, "marker");

  marker.setAttribute("id", ARROW_HEAD_ID);

  marker.setAttribute("viewBox", "0 0 8 8");

  marker.setAttribute("refX", "7");

  marker.setAttribute("refY", "4");

  marker.setAttribute("markerWidth", "5");

  marker.setAttribute("markerHeight", "5");

  marker.setAttribute("orient", "auto-start-reverse");

  const head = document.createElementNS(SVG_NAMESPACE, "path");

  head.setAttribute("d", "M 0 0 L 8 4 L 0 8 z");

  head.setAttribute("class", "laneArrowHead");

  marker.append(head);

  defs.append(marker);

  return defs;
}

function buildArrow(fromY, toY, fromId, toId) {
  const path = document.createElementNS(SVG_NAMESPACE, "path");

  const bend = ARROW_GUTTER - ARROW_BEND;

  const start = "M " + ARROW_GUTTER + " " + fromY;

  const curve =
    " C " + bend + " " + fromY + ", " + bend + " " + toY + ", " + ARROW_GUTTER + " " + toY;

  path.setAttribute("d", start + curve);

  path.setAttribute("class", "laneArrow");

  path.setAttribute("marker-end", "url(#" + ARROW_HEAD_ID + ")");

  path.dataset.from = fromId;

  path.dataset.to = toId;

  return path;
}

function middleOf(lane, frame) {
  const box = lane.getBoundingClientRect();

  const offset = box.top - frame.top;

  const middle = offset + box.height / HALF;

  return middle;
}

function buildArrows(stack, projection, laneById) {
  const svg = document.createElementNS(SVG_NAMESPACE, "svg");

  svg.setAttribute("class", "laneArrows");

  svg.append(buildArrowHead());

  const frame = stack.getBoundingClientRect();

  for (let index = 0; index < projection.requests.length; index = index + 1) {
    const one = projection.requests[index];

    const waiter = laneById[one.requestId];

    for (let other = 0; other < one.dependsOn.length; other = other + 1) {
      const dependencyId = one.dependsOn[other];

      const target = laneById[dependencyId];

      if (target === undefined) {
        continue;
      }

      const fromY = middleOf(waiter, frame);

      const toY = middleOf(target, frame);

      svg.append(buildArrow(fromY, toY, one.requestId, dependencyId));
    }
  }

  return svg;
}

export function renderLanes(holder, projection, rows) {
  const byId = serverRowsById(rows);

  holder.replaceChildren();

  if (projection.requests.length === NOTHING) {
    const empty = document.createElement("p");

    empty.className = "empty";

    empty.textContent = "No requests yet.";

    holder.append(empty);

    return;
  }

  const stack = document.createElement("div");

  stack.className = "laneStack";

  const list = document.createElement("ol");

  list.className = "laneList";

  const laneById = {};

  for (let index = 0; index < projection.requests.length; index = index + 1) {
    const one = projection.requests[index];

    const served = byId[one.requestId];

    const lane = buildLane(one, served);

    laneById[one.requestId] = lane;

    list.append(lane);
  }

  stack.append(list);

  holder.append(stack);

  stack.append(buildArrows(stack, projection, laneById));
}
