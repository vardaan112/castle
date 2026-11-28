const REQUEST_CREATED = "RequestCreated";
const INTAKE_DECIDED = "IntakeDecided";
const POST_INTENDED = "PostIntended";
const RESULT_DISCARDED = "ResultDiscarded";
const CLARIFICATION_ASKED = "ClarificationAsked";

const NO_DISCARDS = 0;

export function emptyProjection() {
  return { version: 0, requests: [], clarifications: [] };
}

function blankRequest(created) {
  const request = created.request;
  const dependsOn = [];
  const names = Array.from(request.depends_on === null ? [] : request.depends_on);
  names.sort();
  for (let index = 0; index < names.length; index = index + 1) {
    dependsOn.push(String(names[index]));
  }
  return {
    requestId: String(request.request_id),
    requester: String(request.requester),
    seq: Number(request.seq),
    costClass: String(request.spec.cost_class),
    question: String(request.spec.question),
    originMessageId: String(request.origin_message_id),
    dependsOn: dependsOn,
    kind: null,
    postedParts: [],
    discardedResults: NO_DISCARDS,
    enteredAt: {}
  };
}

function recordEntry(request, kind, at) {
  if (request.enteredAt[kind] === undefined) {
    request.enteredAt[kind] = at;
  }
}

export function foldEvents(rows) {
  const projection = emptyProjection();
  const byId = {};
  const kindByMessage = {};

  for (let index = 0; index < rows.length; index = index + 1) {
    const row = rows[index];
    const payload = row.payload;
    const at = payload === null ? null : payload.at;

    if (row.kind === INTAKE_DECIDED) {
      const messageIds = payload.message_ids;
      for (let other = 0; other < messageIds.length; other = other + 1) {
        kindByMessage[String(messageIds[other])] = String(payload.decision.kind);
      }
    }

    if (row.kind === CLARIFICATION_ASKED) {
      projection.clarifications.push({
        userId: String(payload.user_id),
        about: String(payload.about),
        askedByTheModel: payload.model_call_id !== null,
        at: at
      });
    }

    if (row.kind === REQUEST_CREATED) {
      const made = blankRequest(payload);
      const known = kindByMessage[made.originMessageId];
      if (known !== undefined) {
        made.kind = known;
      }
      recordEntry(made, REQUEST_CREATED, at);
      byId[made.requestId] = made;
      projection.requests.push(made);
    }

    if (row.request_id !== null && row.request_id !== undefined) {
      const held = byId[String(row.request_id)];
      if (held !== undefined) {
        recordEntry(held, row.kind, at);

        if (row.kind === POST_INTENDED) {
          held.postedParts.push(String(payload.part));
        }

        if (row.kind === RESULT_DISCARDED) {
          held.discardedResults = held.discardedResults + 1;
        }
      }
    }

    projection.version = Number(row.version);
  }

  projection.requests.sort(function compareSeq(left, right) {
    return left.seq - right.seq;
  });

  return projection;
}
