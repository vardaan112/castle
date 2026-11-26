"""The three fields every log line carries, and the stand-in for one that does not exist yet.

A log line is only useful if it can be joined to the chat, the request and the revision it belongs
to, so every call site names all three. Some call sites genuinely cannot supply one: intake runs
before a burst has become a request, and one model client serves every chat, so there is no chat to
name. Those write ``MISSING_FIELD`` rather than omit the key, which keeps the shape of a log line
the same wherever it was written and makes an absence searchable instead of invisible.

The sentinel lived in four modules as four private copies before this; one definition is what lets
a test hold every call site to the convention.
"""

MISSING_FIELD = "-"
"""What a log line writes where a chat id, request id or revision does not exist."""

LOG_FIELD_KEYS = ("chat_id", "request_id", "revision")
"""The keys every log call under ``src/`` names, in this order, held by ``test_conventions.py``."""
