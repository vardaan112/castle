"""What is true of the SQLite event store and of no other one.

The contract every store satisfies lives in ``tests/contracts/event_store_contract.py`` and runs
against this adapter from there, so nothing about appends, reads, versions or subscriptions in
general is repeated here. What is left is everything that only a store writing to a file can get
wrong: the schema it writes, the file surviving a close, what a row looks like at rest, two
instances of the store on one file, a refused batch leaving nothing behind, a file written by a
schema this build does not know, and how long five thousand appends take.

Every check on the file itself goes through a second, ordinary ``sqlite3`` connection rather than
through the store's own internals, because the file is the part of this adapter other processes
see. Every comparison between events goes through ``canonical_json``: ``model_dump_json`` is not
canonical, since a ``frozenset`` field serialises in iteration order.
"""

import asyncio
import json
import pathlib
import sqlite3
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import aiosqlite
import pytest

from chatagent.adapters.store_sqlite import COMMIT_SQL, INSERT_EVENT_SQL, SqliteEventStore
from chatagent.domain.events import Event, parse_event
from chatagent.domain.fields import canonical_json
from chatagent.domain.ids import ChatId, make_chat_id
from chatagent.ports.event_store import (
    ConcurrencyError,
    CorruptEventError,
    DuplicateEventError,
    EventStore,
    EventStoreError,
)
from tests.builders import make_chatter_ignored
from tests.contracts.event_store_contract import (
    CHAT_ID,
    OTHER_CHAT_ID,
    append_one_at_a_time,
    build_event,
    build_events,
    canonical_texts,
    open_subscription,
    stored_event_ids,
    stored_events_only,
    stored_versions,
    take_stored_events,
)

DATABASE_FILE_NAME = "events.db"

SCHEMA_VERSION_KEY = "schema_version"

SUPPORTED_SCHEMA_VERSION = "1"

EXPECTED_EVENT_COLUMNS = [
    ("chat_id", "TEXT", 1),
    ("version", "INTEGER", 2),
    ("event_id", "TEXT", 0),
    ("type", "TEXT", 0),
    ("at", "TEXT", 0),
    ("payload_json", "TEXT", 0),
]

BLOCKED_PROBE_SECONDS = 0.3

INSERTS_BEFORE_THE_MIDDLE_OF_A_THREE_EVENT_BATCH = 1

PARK_ON_THE_FIRST_MATCHING_STATEMENT = 0

RACE_BUDGET_SECONDS = 30.0

BULK_APPEND_COUNT = 5000

BULK_APPEND_CEILING_SECONDS = 30.0

MICROSECOND_CASES = [123456, 0]


def database_file(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return the path one test's store writes to, which does not exist yet.

    Args:
        tmp_path: The directory pytest gave this test.

    Returns:
        The database path inside it.
    """
    database_path = tmp_path / DATABASE_FILE_NAME

    return database_path


@asynccontextmanager
async def open_store_on(database_path: pathlib.Path) -> AsyncGenerator[SqliteEventStore]:
    """Open a store on one file and close it however the block ends.

    Args:
        database_path: The file to open, which the store creates when it is missing.

    Yields:
        The open store.
    """
    store = await SqliteEventStore.open(database_path)

    try:
        yield store
    finally:
        await store.aclose()


async def open_and_close(database_path: pathlib.Path) -> None:
    """Open a store on one file and close it again, so a refusal leaves nothing behind.

    A test about a refused open calls this rather than ``open`` on its own. An aiosqlite
    connection runs on a thread that is not a daemon and that stops only when it is closed, so a
    store that was opened and not closed does not merely leak: the interpreter can never exit, and
    a run that should have ended in one failed assertion hangs with no message at all. Closing
    whatever came back turns that into the plain failure it should be.

    Args:
        database_path: The file to open.
    """
    store = await SqliteEventStore.open(database_path)

    await store.aclose()


def connect_outside(database_path: pathlib.Path) -> sqlite3.Connection:
    """Open an ordinary blocking connection to the file, the way another process would.

    Args:
        database_path: The file to open.

    Returns:
        A connection in autocommit mode, so a transaction is only the one a test asks for.
    """
    connection = sqlite3.connect(database_path, isolation_level=None)

    return connection


def query_outside(database_path: pathlib.Path, statement: str) -> list[Any]:
    """Run one read statement against the file and return every row it produced.

    Args:
        database_path: The file to read.
        statement: The SQL to run, which takes no parameters.

    Returns:
        The rows, as tuples in the order SQLite returned them.
    """
    connection = connect_outside(database_path)

    try:
        cursor = connection.execute(statement)

        rows = cursor.fetchall()
    finally:
        connection.close()

    return rows


def journal_mode_of(database_path: pathlib.Path) -> str:
    """Return the journal mode the file itself records.

    Args:
        database_path: The file to inspect.

    Returns:
        The mode, lowercased, which is ``wal`` for a file left in write-ahead logging.
    """
    rows = query_outside(database_path, "PRAGMA journal_mode")

    first_row = rows[0]

    mode_text = str(first_row[0])

    lowered_mode = mode_text.lower()

    return lowered_mode


def event_columns_of(database_path: pathlib.Path) -> list[tuple[str, str, int]]:
    """Return the ``events`` table's columns as name, declared type and primary key position.

    Args:
        database_path: The file to inspect.

    Returns:
        One triple per column, in the order the table declares them.
    """
    rows = query_outside(database_path, "PRAGMA table_info(events)")

    columns: list[tuple[str, str, int]] = []

    for one_row in rows:
        column_name = str(one_row[1])

        declared_type = str(one_row[2]).upper()

        primary_key_position = int(one_row[5])

        columns.append((column_name, declared_type, primary_key_position))

    return columns


def meta_value_of(database_path: pathlib.Path, wanted_key: str) -> str | None:
    """Return one ``meta`` row's value as text, or None when the file has no such row.

    Args:
        database_path: The file to inspect.
        wanted_key: The key to look up.

    Returns:
        The value as text, whichever SQLite type it was stored as, or None.
    """
    connection = connect_outside(database_path)

    try:
        cursor = connection.execute("SELECT value FROM meta WHERE key = ?", (wanted_key,))

        row = cursor.fetchone()
    finally:
        connection.close()

    if row is None:
        return None

    value_text = str(row[0])

    return value_text


def write_meta_value(database_path: pathlib.Path, wanted_key: str, new_value: str) -> int:
    """Overwrite one ``meta`` row from outside the store and report how many rows changed.

    Args:
        database_path: The file to edit.
        wanted_key: The key to overwrite.
        new_value: The value to write.

    Returns:
        How many rows the update touched, which a test asserts is one so that a missing row fails
        the test rather than quietly making it vacuous.
    """
    connection = connect_outside(database_path)

    try:
        cursor = connection.execute(
            "UPDATE meta SET value = ? WHERE key = ?", (new_value, wanted_key)
        )

        changed_count = cursor.rowcount
    finally:
        connection.close()

    return changed_count


def event_rows_of(database_path: pathlib.Path) -> list[Any]:
    """Return every stored row of the ``events`` table, in chat and version order.

    Args:
        database_path: The file to read.

    Returns:
        The rows as ``(chat_id, version, event_id, type, at, payload_json)`` tuples.
    """
    statement = (
        "SELECT chat_id, version, event_id, type, at, payload_json "
        "FROM events ORDER BY chat_id, version"
    )

    rows = query_outside(database_path, statement)

    return rows


def insert_event_row_outside(
    database_path: pathlib.Path, chat_id: str, version: int, event_id: str
) -> None:
    """Write one row straight into the file, to prove what the schema itself refuses.

    Every value is bound as a parameter rather than formatted into the statement.

    Args:
        database_path: The file to write to.
        chat_id: The chat column.
        version: The version column.
        event_id: The event id column, which the schema holds unique across the table.
    """
    connection = connect_outside(database_path)

    statement = (
        "INSERT INTO events (chat_id, version, event_id, type, at, payload_json) "
        "VALUES (?, ?, ?, ?, ?, ?)"
    )

    parameters = (chat_id, version, event_id, "ChatterIgnored", "at-text", "{}")

    try:
        connection.execute(statement, parameters)
    finally:
        connection.close()


def create_nocase_events_table(database_path: pathlib.Path) -> None:
    """Create an ``events`` table whose ``chat_id`` is case insensitive, as a foreign writer may.

    ``CREATE TABLE IF NOT EXISTS`` leaves a table that already exists alone, so a store opened on
    this file reads it with this collation rather than the one the adapter declares. That is the
    file the adapter's Python sort in ``chats`` exists for.

    Args:
        database_path: The file to create the table in, which must not hold one already.
    """
    connection = connect_outside(database_path)

    statement = (
        "CREATE TABLE events ("
        "chat_id TEXT NOT NULL COLLATE NOCASE, "
        "version INTEGER NOT NULL, "
        "event_id TEXT NOT NULL UNIQUE, "
        "type TEXT NOT NULL, "
        "at TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, "
        "PRIMARY KEY (chat_id, version))"
    )

    try:
        connection.execute(statement)
    finally:
        connection.close()


def chat_ids_in_file_order(database_path: pathlib.Path) -> list[str]:
    """Return the distinct chat ids in the order the file's own collation sorts them.

    Args:
        database_path: The file to read.

    Returns:
        The chat ids, as ``ORDER BY chat_id`` inside the database returned them.
    """
    statement = "SELECT DISTINCT chat_id FROM events ORDER BY chat_id"

    rows = query_outside(database_path, statement)

    chat_ids: list[str] = []

    for one_row in rows:
        chat_ids.append(str(one_row[0]))

    return chat_ids


def take_write_lock(database_path: pathlib.Path) -> sqlite3.Connection:
    """Hold the file's write lock from outside the store, the way another writer would.

    Args:
        database_path: The file to lock.

    Returns:
        The connection holding an open ``BEGIN IMMEDIATE``, which ``release_write_lock`` ends.
    """
    connection = connect_outside(database_path)

    connection.execute("BEGIN IMMEDIATE")

    return connection


def release_write_lock(connection: sqlite3.Connection) -> None:
    """Commit and close the connection that was holding the write lock.

    Args:
        connection: The connection ``take_write_lock`` returned.
    """
    try:
        connection.execute("COMMIT")
    finally:
        connection.close()


def start_append(
    store: EventStore, chat_id: ChatId, events: list[Event], expected_version: int
) -> asyncio.Task[int]:
    """Schedule one append as a task, so two of them can be in flight at once.

    Args:
        store: The store to append through.
        chat_id: The chat to append to.
        events: The batch to append.
        expected_version: The version the append claims the chat is at.

    Returns:
        The running task.
    """
    coroutine = store.append(chat_id, events, expected_version)

    append_task = asyncio.create_task(coroutine)

    return append_task


async def both_still_running(first_task: asyncio.Task[int], second_task: asyncio.Task[int]) -> bool:
    """Give two appends time to reach the point where they block, and report that they did.

    This is what keeps the racing tests from passing by accident. Two coroutines in one event loop
    interleave only where they await, so a test that merely starts two appends proves nothing
    about locking unless both of them are shown to be in flight at the same time. Waiting with a
    timeout and finding both still pending is that proof.

    Args:
        first_task: One append.
        second_task: The other append.

    Returns:
        Whether neither append had finished when the wait timed out.
    """
    await asyncio.wait([first_task, second_task], timeout=BLOCKED_PROBE_SECONDS)

    first_is_pending = not first_task.done()

    second_is_pending = not second_task.done()

    both_are_pending = first_is_pending and second_is_pending

    return both_are_pending


async def still_running(append_task: asyncio.Task[int]) -> bool:
    """Give one append time to reach the point where it blocks, and report that it did.

    A test that cancels an append, or that edits the batch an append is holding, has to know the
    append really is in flight: an append that has not started yet proves nothing about either.
    Waiting with a timeout and finding it still pending is that proof.

    Args:
        append_task: The append to watch.

    Returns:
        Whether the append was still unfinished when the wait timed out.
    """
    watched = [append_task]

    await asyncio.wait(watched, timeout=BLOCKED_PROBE_SECONDS)

    is_pending = not append_task.done()

    return is_pending


def build_parking_execute(
    sql_to_park_on: str,
    statements_to_let_through: int,
    reached: asyncio.Event,
    release: asyncio.Event,
) -> Callable[..., Any]:
    """Return a replacement ``aiosqlite`` execute that runs every statement and parks on one.

    ``aiosqlite`` queues a statement on its worker thread before its only await, so a replacement
    that runs the real statement and *then* parks puts the append exactly where a cancellation
    lands after that statement has already taken effect. Every cancellation test below is about
    one of those landing points, and none of them can be reached by timing.

    The park ends when the test sets ``release``, never on its own. A park that only a
    cancellation could end would prove nothing about an append that is supposed to keep waiting
    through one: it would hang instead.

    Args:
        sql_to_park_on: The statement text to park on, compared exactly.
        statements_to_let_through: How many matching statements to run without parking first, so a
            test can park on the second insert of a batch rather than on the first.
        reached: Set once the park has been entered, for the test to wait on.
        release: Waited on while parked, for the test to set.

    Returns:
        The replacement for ``aiosqlite.Connection.execute``.
    """
    original_execute = aiosqlite.Connection.execute

    remaining_to_let_through = statements_to_let_through

    async def execute_and_park(self: aiosqlite.Connection, sql: Any, parameters: Any = None) -> Any:
        nonlocal remaining_to_let_through

        if parameters is None:
            result = await original_execute(self, sql)
        else:
            result = await original_execute(self, sql, parameters)

        matches_the_parking_statement = str(sql) == sql_to_park_on

        if matches_the_parking_statement:
            if remaining_to_let_through > 0:
                remaining_to_let_through = remaining_to_let_through - 1
            else:
                reached.set()

                await release.wait()

        return result

    return execute_and_park


def build_failing_execute(sql_to_fail_on: str, failure_message: str) -> Callable[..., Any]:
    """Return a replacement ``aiosqlite`` execute that refuses one statement instead of running it.

    A full disk and an I/O error both reach the store as ``sqlite3.OperationalError`` from the
    statement that hit them, and a ``COMMIT`` is the statement whose failure is hardest to see,
    because everything before it succeeded.

    Args:
        sql_to_fail_on: The statement text to refuse, compared exactly.
        failure_message: The message the refusal carries.

    Returns:
        The replacement for ``aiosqlite.Connection.execute``.
    """
    original_execute = aiosqlite.Connection.execute

    async def execute_or_fail(self: aiosqlite.Connection, sql: Any, parameters: Any = None) -> Any:
        matches_the_failing_statement = str(sql) == sql_to_fail_on

        if matches_the_failing_statement:
            raise sqlite3.OperationalError(failure_message)

        if parameters is None:
            result = await original_execute(self, sql)
        else:
            result = await original_execute(self, sql, parameters)

        return result

    return execute_or_fail


async def settle_appends(
    first_task: asyncio.Task[int], second_task: asyncio.Task[int]
) -> tuple[list[int], list[BaseException]]:
    """Wait for two racing appends and split them into the versions and the refusals.

    Args:
        first_task: One append.
        second_task: The other append.

    Returns:
        The versions the appends that returned gave, and the exceptions the others raised.
    """
    both = [first_task, second_task]

    waiting = asyncio.wait(both)

    await asyncio.wait_for(waiting, RACE_BUDGET_SECONDS)

    returned_versions: list[int] = []

    refusals: list[BaseException] = []

    for one_task in both:
        raised = one_task.exception()

        if raised is not None:
            refusals.append(raised)

            continue

        returned_versions.append(one_task.result())

    outcome = (returned_versions, refusals)

    return outcome


def build_event_stamped_at(event_id: str, chat_id: str, stamped_at: datetime) -> Event:
    """Return one event carrying exactly the timestamp a test chose.

    ``build_event`` in the contract suite stamps an event by a whole number of seconds past its
    base time, and the round trip through the file is about the parts of a timestamp that are
    easiest to lose, so this names the timestamp itself.

    Args:
        event_id: The id the event carries.
        chat_id: The chat it belongs to.
        stamped_at: The timestamp it carries, which the domain requires to be aware and in UTC.

    Returns:
        The event.
    """
    one_event = make_chatter_ignored(
        event_id=event_id,
        chat_id=chat_id,
        at=stamped_at,
        causation_id=None,
        message_id="m-0",
    )

    return one_event


async def test_a_sqlite_store_satisfies_the_event_store_protocol(
    tmp_path: pathlib.Path,
) -> None:
    """The adapter is usable as an ``EventStore``, by pyright on the assignment and at runtime."""
    database_path = database_file(tmp_path)

    async with open_store_on(database_path) as opened_store:
        assert isinstance(opened_store, EventStore)

        store: EventStore = opened_store

        starting_version = await store.version(CHAT_ID)

        assert starting_version == 0

        known_chats = await store.chats()

        assert known_chats == []


async def test_opening_a_missing_file_creates_it_in_wal_mode(tmp_path: pathlib.Path) -> None:
    """A store opens on a path that holds nothing, and leaves the file in write-ahead logging."""
    database_path = database_file(tmp_path)

    assert not database_path.exists()

    async with open_store_on(database_path) as store:
        batch = build_events(CHAT_ID, 1, "a")

        new_version = await store.append(CHAT_ID, batch, 0)

        assert new_version == 1

    assert database_path.exists()

    recorded_mode = journal_mode_of(database_path)

    assert recorded_mode == "wal"


async def test_the_schema_is_the_one_this_part_specifies(tmp_path: pathlib.Path) -> None:
    """The columns, the primary key, the unique event id and the schema version are all the file's.

    The uniqueness of ``event_id`` is checked by writing a repeat straight into the file, because
    a rule the store only keeps in Python is not a rule the file keeps.
    """
    database_path = database_file(tmp_path)

    async with open_store_on(database_path) as store:
        batch = build_events(CHAT_ID, 1, "a")

        await store.append(CHAT_ID, batch, 0)

    declared_columns = event_columns_of(database_path)

    assert declared_columns == EXPECTED_EVENT_COLUMNS

    recorded_schema_version = meta_value_of(database_path, SCHEMA_VERSION_KEY)

    assert recorded_schema_version == SUPPORTED_SCHEMA_VERSION

    with pytest.raises(sqlite3.IntegrityError):
        insert_event_row_outside(database_path, OTHER_CHAT_ID, 1, "a-0")

    surviving_rows = event_rows_of(database_path)

    assert len(surviving_rows) == 1


async def test_a_row_at_rest_holds_its_type_and_its_dump_event_payload(
    tmp_path: pathlib.Path,
) -> None:
    """One appended event is one row: its ids, its version, its type and its parseable payload."""
    database_path = database_file(tmp_path)

    events = build_events(CHAT_ID, 2, "a")

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, events, 0)

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 2

    for index in range(2):
        one_row = stored_rows[index]

        one_event = events[index]

        assert one_row[0] == CHAT_ID

        assert one_row[1] == index + 1

        assert one_row[2] == one_event.event_id

        payload_text = one_row[5]

        assert isinstance(payload_text, str)

        payload_fields = json.loads(payload_text)

        assert one_row[3] == payload_fields["type"]

        parsed_event = parse_event(payload_text)

        assert canonical_json(parsed_event) == canonical_json(one_event)

        at_text = one_row[4]

        assert isinstance(at_text, str)

        assert at_text != ""


@pytest.mark.parametrize("microsecond", MICROSECOND_CASES)
async def test_a_timestamp_keeps_its_zone_and_its_microseconds_through_the_file(
    tmp_path: pathlib.Path, microsecond: int
) -> None:
    """``at`` is a text column, so the zone is the thing a reopened file is likeliest to have lost.

    A naive readback fails the domain's own validator, so a store that wrote the local time or
    dropped the offset is caught here rather than in a part that reads an old file. The two cases
    are a timestamp with fractional seconds and one without, because the two are written
    differently and a reader that handles only one of them is still broken.
    """
    database_path = database_file(tmp_path)

    stamped_at = datetime(2026, 3, 1, 12, 30, 45, microsecond, tzinfo=UTC)

    one_event = build_event_stamped_at("tz-0", CHAT_ID, stamped_at)

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, [one_event], 0)

    async with open_store_on(database_path) as reopened:
        read_back = await reopened.read(CHAT_ID)

    assert len(read_back) == 1

    read_event = stored_events_only(read_back)[0]

    assert read_event.at.tzinfo is not None

    assert read_event.at.utcoffset() == timedelta(0)

    assert read_event.at == stamped_at

    assert read_event.at.microsecond == microsecond

    assert canonical_json(read_event) == canonical_json(one_event)


async def test_everything_appended_is_still_there_after_a_close_and_reopen(
    tmp_path: pathlib.Path,
) -> None:
    """The point of this adapter: the log outlives the store object that wrote it."""
    database_path = database_file(tmp_path)

    first_events = build_events(CHAT_ID, 3, "a")

    other_events = build_events(OTHER_CHAT_ID, 2, "b")

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, first_events, 0)

        await store.append(OTHER_CHAT_ID, other_events, 0)

        before_close = await store.read(CHAT_ID)

        other_before_close = await store.read(OTHER_CHAT_ID)

        chats_before_close = await store.chats()

    async with open_store_on(database_path) as reopened:
        after_reopen = await reopened.read(CHAT_ID)

        other_after_reopen = await reopened.read(OTHER_CHAT_ID)

        chats_after_reopen = await reopened.chats()

        reopened_version = await reopened.version(CHAT_ID)

        tail_after_reopen = await reopened.read(CHAT_ID, 2)

    assert canonical_texts(after_reopen) == canonical_texts(before_close)

    assert canonical_texts(other_after_reopen) == canonical_texts(other_before_close)

    assert chats_after_reopen == chats_before_close

    assert chats_after_reopen == [CHAT_ID, OTHER_CHAT_ID]

    assert reopened_version == 3

    assert stored_versions(after_reopen) == [1, 2, 3]

    assert stored_versions(tail_after_reopen) == [3]


async def test_a_reopened_store_keeps_counting_versions_and_refusing_old_ids(
    tmp_path: pathlib.Path,
) -> None:
    """A reopened store knows where the chat got to, and knows which ids the file already holds."""
    database_path = database_file(tmp_path)

    first_events = build_events(CHAT_ID, 2, "a")

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, first_events, 0)

    async with open_store_on(database_path) as reopened:
        with pytest.raises(ConcurrencyError) as raised:
            await reopened.append(CHAT_ID, build_events(CHAT_ID, 1, "c"), 0)

        assert raised.value.actual_version == 2

        repeated_batch = [build_event("a-0", CHAT_ID, 9)]

        with pytest.raises(DuplicateEventError) as repeated:
            await reopened.append(CHAT_ID, repeated_batch, 2)

        assert repeated.value.event_id == "a-0"

        next_batch = [build_event("d-0", CHAT_ID, 9)]

        new_version = await reopened.append(CHAT_ID, next_batch, 2)

        assert new_version == 3

        final_read = await reopened.read(CHAT_ID)

        assert stored_event_ids(final_read) == ["a-0", "a-1", "d-0"]


async def test_two_instances_racing_on_one_file_have_exactly_one_winner(
    tmp_path: pathlib.Path,
) -> None:
    """Two stores, one file, one expected version: one batch lands and the other is refused."""
    database_path = database_file(tmp_path)

    first_batch = build_events(CHAT_ID, 2, "first")

    second_batch = build_events(CHAT_ID, 2, "second")

    async with (
        open_store_on(database_path) as first_store,
        open_store_on(database_path) as second_store,
    ):
        first_task = start_append(first_store, CHAT_ID, first_batch, 0)

        second_task = start_append(second_store, CHAT_ID, second_batch, 0)

        returned_versions, refusals = await settle_appends(first_task, second_task)

        assert returned_versions == [2]

        assert len(refusals) == 1

        one_refusal = refusals[0]

        assert isinstance(one_refusal, ConcurrencyError)

        assert one_refusal.expected_version == 0

        assert one_refusal.actual_version == 2

        first_sees = await first_store.version(CHAT_ID)

        second_sees = await second_store.version(CHAT_ID)

    assert first_sees == 2

    assert second_sees == 2

    async with open_store_on(database_path) as reopened:
        surviving = await reopened.read(CHAT_ID)

    assert stored_versions(surviving) == [1, 2]

    surviving_ids = stored_event_ids(surviving)

    winning_options = [["first-0", "first-1"], ["second-0", "second-1"]]

    assert surviving_ids in winning_options


async def test_two_appends_held_at_the_write_lock_still_have_one_winner(
    tmp_path: pathlib.Path,
) -> None:
    """The same race, with both appends proved to be in flight before either could commit.

    An outside writer holds the file's write lock, so both appends are started and both are still
    unfinished when the lock is released. That is the difference between testing a lock and
    testing the order the event loop happened to schedule two coroutines in: a store that reads
    the version before it takes the write lock has both appends past their version check here,
    and cannot then refuse the loser with a ``ConcurrencyError``.
    """
    database_path = database_file(tmp_path)

    async with open_store_on(database_path) as opening_store:
        seed_batch = build_events(CHAT_ID, 1, "seed")

        await opening_store.append(CHAT_ID, seed_batch, 0)

    first_batch = build_events(CHAT_ID, 2, "first")

    second_batch = build_events(CHAT_ID, 2, "second")

    async with (
        open_store_on(database_path) as first_store,
        open_store_on(database_path) as second_store,
    ):
        blocker = take_write_lock(database_path)

        first_task = start_append(first_store, CHAT_ID, first_batch, 1)

        second_task = start_append(second_store, CHAT_ID, second_batch, 1)

        were_both_blocked = await both_still_running(first_task, second_task)

        release_write_lock(blocker)

        returned_versions, refusals = await settle_appends(first_task, second_task)

    assert were_both_blocked

    assert returned_versions == [3]

    assert len(refusals) == 1

    one_refusal = refusals[0]

    assert isinstance(one_refusal, ConcurrencyError)

    assert one_refusal.expected_version == 1

    assert one_refusal.actual_version == 3

    async with open_store_on(database_path) as reopened:
        surviving = await reopened.read(CHAT_ID)

    assert stored_versions(surviving) == [1, 2, 3]

    surviving_ids = stored_event_ids(surviving)

    winning_options = [
        ["seed-0", "first-0", "first-1"],
        ["seed-0", "second-0", "second-1"],
    ]

    assert surviving_ids in winning_options


async def test_a_duplicate_event_id_as_the_last_of_five_leaves_none_of_them_in_the_file(
    tmp_path: pathlib.Path,
) -> None:
    """All or nothing, on disk: a batch refused on its fifth event writes none of the five.

    The refusal itself is not the assertion. What the file holds afterwards is: the same rows it
    held before, the same version, and no row carrying any of the four ids that were new.
    """
    database_path = database_file(tmp_path)

    seed_events = build_events(CHAT_ID, 2, "seed")

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, seed_events, 0)

        before = await store.read(CHAT_ID)

        doomed_batch = build_events(CHAT_ID, 4, "late")

        repeated_event = build_event("seed-0", CHAT_ID, 9)

        doomed_batch.append(repeated_event)

        assert len(doomed_batch) == 5

        with pytest.raises(DuplicateEventError) as raised:
            await store.append(CHAT_ID, doomed_batch, 2)

        assert raised.value.event_id == "seed-0"

        after = await store.read(CHAT_ID)

        assert canonical_texts(after) == canonical_texts(before)

        unchanged_version = await store.version(CHAT_ID)

        assert unchanged_version == 2

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 2

    for one_row in stored_rows:
        assert not str(one_row[2]).startswith("late-")

    async with open_store_on(database_path) as reopened:
        after_reopen = await reopened.read(CHAT_ID)

        reopened_version = await reopened.version(CHAT_ID)

    assert canonical_texts(after_reopen) == canonical_texts(before)

    assert stored_event_ids(after_reopen) == ["seed-0", "seed-1"]

    assert reopened_version == 2


async def test_a_refused_batch_leaves_no_transaction_open(tmp_path: pathlib.Path) -> None:
    """A rolled-back append is finished with the file: the next append starts its own transaction.

    A store that lets the failure out without rolling back leaves SQLite inside a transaction, and
    the next append fails on its own ``BEGIN`` instead of on anything the caller did wrong.
    """
    database_path = database_file(tmp_path)

    seed_events = build_events(CHAT_ID, 2, "seed")

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, seed_events, 0)

        doomed_batch = build_events(CHAT_ID, 4, "late")

        repeated_event = build_event("seed-0", CHAT_ID, 9)

        doomed_batch.append(repeated_event)

        with pytest.raises(DuplicateEventError):
            await store.append(CHAT_ID, doomed_batch, 2)

        next_batch = [build_event("next-0", CHAT_ID, 20)]

        new_version = await store.append(CHAT_ID, next_batch, 2)

        assert new_version == 3

    async with open_store_on(database_path) as reopened:
        after_reopen = await reopened.read(CHAT_ID)

    assert stored_versions(after_reopen) == [1, 2, 3]

    assert stored_event_ids(after_reopen) == ["seed-0", "seed-1", "next-0"]


@pytest.mark.parametrize("unknown_version", ["2", "7"])
async def test_open_refuses_a_file_whose_schema_version_is_unknown(
    tmp_path: pathlib.Path, unknown_version: str
) -> None:
    """A file written by a schema this build does not know is refused, not read and not migrated."""
    database_path = database_file(tmp_path)

    async with open_store_on(database_path) as store:
        batch = build_events(CHAT_ID, 1, "a")

        await store.append(CHAT_ID, batch, 0)

    changed_count = write_meta_value(database_path, SCHEMA_VERSION_KEY, unknown_version)

    assert changed_count == 1

    with pytest.raises(EventStoreError) as raised:
        await open_and_close(database_path)

    message = str(raised.value)

    assert unknown_version in message

    assert "schema" in message.lower()

    untouched_version = meta_value_of(database_path, SCHEMA_VERSION_KEY)

    assert untouched_version == unknown_version


async def test_a_subscriber_sees_only_the_appends_made_through_its_own_store(
    tmp_path: pathlib.Path,
) -> None:
    """The documented limit: a subscription is this store's, not the file's.

    The other instance's append happens first, so a subscriber that received it would have it
    first. Taking one event and finding this store's own is what shows the other one never came.
    """
    database_path = database_file(tmp_path)

    async with (
        open_store_on(database_path) as own_store,
        open_store_on(database_path) as other_store,
        open_subscription(own_store) as subscription,
    ):
        other_batch = [build_event("other-0", CHAT_ID, 0)]

        other_version = await other_store.append(CHAT_ID, other_batch, 0)

        assert other_version == 1

        own_batch = [build_event("own-0", CHAT_ID, 1)]

        own_version = await own_store.append(CHAT_ID, own_batch, 1)

        assert own_version == 2

        delivered = await take_stored_events(subscription, 1)

    assert stored_event_ids(delivered) == ["own-0"]

    assert stored_versions(delivered) == [2]


async def test_a_refused_batch_reaches_no_subscriber(tmp_path: pathlib.Path) -> None:
    """Only a commit is published: a batch that was rolled back was never anyone's event."""
    database_path = database_file(tmp_path)

    async with open_store_on(database_path) as store:
        seed_events = build_events(CHAT_ID, 1, "seed")

        await store.append(CHAT_ID, seed_events, 0)

        async with open_subscription(store) as subscription:
            doomed_batch = build_events(CHAT_ID, 4, "late")

            repeated_event = build_event("seed-0", CHAT_ID, 9)

            doomed_batch.append(repeated_event)

            with pytest.raises(DuplicateEventError):
                await store.append(CHAT_ID, doomed_batch, 1)

            legal_batch = [build_event("legal-0", CHAT_ID, 20)]

            await store.append(CHAT_ID, legal_batch, 1)

            delivered = await take_stored_events(subscription, 1)

    assert stored_event_ids(delivered) == ["legal-0"]

    assert stored_versions(delivered) == [2]


async def test_five_thousand_single_event_appends_stay_inside_a_loose_ceiling(
    tmp_path: pathlib.Path,
) -> None:
    """Five thousand appends to one chat, bounded by a ceiling no loaded laptop can trip.

    The part's target is fifteen seconds and the measurement belongs in the report, so the only
    thing asserted here is a ceiling far above any real machine: a tight assertion on a timing
    is a test that fails for reasons that have nothing to do with the store. What this ceiling
    still catches is the regression that matters, an append that waits for the disk every time,
    which costs two orders of magnitude rather than a factor of two.
    """
    database_path = database_file(tmp_path)

    started_at = time.perf_counter()

    async with open_store_on(database_path) as store:
        appending = append_one_at_a_time(store, CHAT_ID, BULK_APPEND_COUNT)

        appended_count = await asyncio.wait_for(appending, BULK_APPEND_CEILING_SECONDS)

        assert appended_count == BULK_APPEND_COUNT

        current_version = await store.version(CHAT_ID)

        assert current_version == BULK_APPEND_COUNT

    finished_at = time.perf_counter()

    elapsed_seconds = finished_at - started_at

    assert elapsed_seconds < BULK_APPEND_CEILING_SECONDS

    async with open_store_on(database_path) as reopened:
        reopened_version = await reopened.version(CHAT_ID)

        tail = await reopened.read(CHAT_ID, BULK_APPEND_COUNT - 1)

    assert reopened_version == BULK_APPEND_COUNT

    assert stored_versions(tail) == [BULK_APPEND_COUNT]


async def test_a_cancellation_at_the_commit_still_commits_and_still_fans_out(
    tmp_path: pathlib.Path,
) -> None:
    """The commit and the fan-out are one step, so a cancellation at the COMMIT loses neither.

    ``aiosqlite`` queues a statement on its worker thread before its only await, so a cancellation
    delivered at the COMMIT await lands *after* the commit has run. The batch is durable from that
    moment and nothing can take it back, so an append that unwound there would leave every
    subscriber permanently behind a log the file already holds — the defect this pins the fix for.

    Four things are asserted because they are one requirement. The append is still unfinished
    after the cancellation has been delivered, which is what proves it **waits** for its own commit
    rather than hoping the commit happens later: the park is released by the test and never by the
    cancellation, so an append that did not wait would finish while the commit was still parked.
    Every subscriber then receives the whole batch, the rows are in the file, and the caller is
    still told the append was cancelled.
    """
    database_path = tmp_path / "commit-cancel.db"

    reached_commit = asyncio.Event()

    release_commit = asyncio.Event()

    async with (
        open_store_on(database_path) as store,
        open_subscription(store) as subscription,
    ):
        batch = build_events(CHAT_ID, 3, "cancelled-commit")

        execute_and_park = build_parking_execute(
            COMMIT_SQL, PARK_ON_THE_FIRST_MATCHING_STATEMENT, reached_commit, release_commit
        )

        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(aiosqlite.Connection, "execute", execute_and_park)

            appending = start_append(store, CHAT_ID, batch, 0)

            await reached_commit.wait()

            appending.cancel()

            still_waiting_for_its_commit = await still_running(appending)

            release_commit.set()

            with pytest.raises(asyncio.CancelledError):
                await appending

        delivered = await take_stored_events(subscription, 3)

        assert stored_event_ids(delivered) == [
            "cancelled-commit-0",
            "cancelled-commit-1",
            "cancelled-commit-2",
        ]

        assert stored_versions(delivered) == [1, 2, 3]

        assert still_waiting_for_its_commit

        committed_version = await store.version(CHAT_ID)

        assert committed_version == 3

        later_version = await store.append(CHAT_ID, build_events(CHAT_ID, 1, "after-cancel"), 3)

        assert later_version == 4

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 4


async def test_a_cancellation_between_two_inserts_leaves_no_row_and_no_subscriber(
    tmp_path: pathlib.Path,
) -> None:
    """Mid-batch is the one landing point where a partial batch exists, and it rolls back whole.

    The ``BEGIN`` case parks before anything has been written, so the rollback it proves has
    nothing to discard. This parks after the second of three inserts, inside the open transaction,
    with two rows written and uncommitted. Nothing is committed, so nothing is published either:
    the legal batch appended afterwards is the first thing the subscriber hears, which is how this
    suite shows a subscriber received nothing rather than waiting to see whether it does.
    """
    database_path = database_file(tmp_path)

    reached_the_second_insert = asyncio.Event()

    never_released = asyncio.Event()

    async with (
        open_store_on(database_path) as store,
        open_subscription(store) as subscription,
    ):
        doomed_batch = build_events(CHAT_ID, 3, "doomed")

        execute_and_park = build_parking_execute(
            INSERT_EVENT_SQL,
            INSERTS_BEFORE_THE_MIDDLE_OF_A_THREE_EVENT_BATCH,
            reached_the_second_insert,
            never_released,
        )

        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(aiosqlite.Connection, "execute", execute_and_park)

            appending = start_append(store, CHAT_ID, doomed_batch, 0)

            await reached_the_second_insert.wait()

            appending.cancel()

            with pytest.raises(asyncio.CancelledError):
                await appending

        rolled_back_version = await store.version(CHAT_ID)

        assert rolled_back_version == 0

        legal_batch = [build_event("legal-0", CHAT_ID, 20)]

        legal_version = await store.append(CHAT_ID, legal_batch, 0)

        assert legal_version == 1

        delivered = await take_stored_events(subscription, 1)

        assert stored_event_ids(delivered) == ["legal-0"]

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 1

    only_row = stored_rows[0]

    assert str(only_row[2]) == "legal-0"


async def test_a_commit_that_fails_on_its_own_is_rolled_back_and_reported(
    tmp_path: pathlib.Path,
) -> None:
    """A COMMIT can fail with no cancellation at all: a full disk, an I/O error.

    That failure is why the commit sits inside the ``try`` that rolls back, and it now runs on a
    task, so the question this asks is whether its failure still comes back out: a store that lost
    it would answer with a version for a batch it never committed, and leave the transaction open
    for every later append to die on. The whole chain is asserted, because each link alone is
    satisfied by a store that is broken in a different way: the caller is told, the file holds
    nothing from that batch, no subscriber hears it, and the next append still works.
    """
    database_path = database_file(tmp_path)

    async with (
        open_store_on(database_path) as store,
        open_subscription(store) as subscription,
    ):
        doomed_batch = build_events(CHAT_ID, 2, "doomed")

        execute_or_fail = build_failing_execute(COMMIT_SQL, "disk I/O error")

        with pytest.MonkeyPatch.context() as patcher:
            patcher.setattr(aiosqlite.Connection, "execute", execute_or_fail)

            with pytest.raises(sqlite3.OperationalError) as raised:
                await store.append(CHAT_ID, doomed_batch, 0)

        assert "disk I/O error" in str(raised.value)

        rolled_back_version = await store.version(CHAT_ID)

        assert rolled_back_version == 0

        legal_batch = [build_event("legal-0", CHAT_ID, 20)]

        legal_version = await store.append(CHAT_ID, legal_batch, 0)

        assert legal_version == 1

        delivered = await take_stored_events(subscription, 1)

        assert stored_event_ids(delivered) == ["legal-0"]

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 1


async def test_an_append_cancelled_before_it_commits_leaves_the_store_usable(
    tmp_path: pathlib.Path,
) -> None:
    """A cancelled append must roll its transaction back, or this store never appends again.

    ``BEGIN IMMEDIATE`` runs on ``aiosqlite``'s worker thread, and cancelling the coroutine that
    waits for it does not stop that thread: the transaction ends up open with nobody waiting on
    it. One connection cannot hold two transactions, so an append that leaves its own open breaks
    the store for good, and every later append dies on its own ``BEGIN`` with a raw
    ``sqlite3.OperationalError`` instead of doing what the caller asked. What this test pins is
    the pair: the file keeps exactly the rows it had, and the next append still works.
    """
    database_path = database_file(tmp_path)

    seed_events = build_events(CHAT_ID, 2, "seed")

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, seed_events, 0)

        before = await store.read(CHAT_ID)

        blocker = take_write_lock(database_path)

        doomed_batch = build_events(CHAT_ID, 3, "doomed")

        doomed_task = start_append(store, CHAT_ID, doomed_batch, 2)

        was_blocked = await still_running(doomed_task)

        doomed_task.cancel()

        release_write_lock(blocker)

        with pytest.raises(asyncio.CancelledError):
            await doomed_task

        assert was_blocked

        after_cancel = await store.read(CHAT_ID)

        assert canonical_texts(after_cancel) == canonical_texts(before)

        unchanged_version = await store.version(CHAT_ID)

        assert unchanged_version == 2

        next_batch = [build_event("next-0", CHAT_ID, 20)]

        new_version = await store.append(CHAT_ID, next_batch, 2)

        assert new_version == 3

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 3

    for one_row in stored_rows:
        assert not str(one_row[2]).startswith("doomed-")

    async with open_store_on(database_path) as reopened:
        after_reopen = await reopened.read(CHAT_ID)

    assert stored_event_ids(after_reopen) == ["seed-0", "seed-1", "next-0"]


async def test_editing_the_batch_while_the_append_is_in_flight_changes_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """The batch is copied before the first ``await``, so the caller's list stays the caller's.

    This store reads the batch after several suspension points — the write lock, the version
    query, every insert — so unlike the in-memory store it really can be handed a list that
    changes underneath it. An outside writer holds the file's write lock, which parks the append
    on its ``BEGIN`` with the copy already taken; a store that kept the caller's list instead
    would write the event that was added during the wait.
    """
    database_path = database_file(tmp_path)

    batch: list[Event] = [build_event("kept-0", CHAT_ID, 0)]

    async with open_store_on(database_path) as store:
        blocker = take_write_lock(database_path)

        append_task = start_append(store, CHAT_ID, batch, 0)

        was_blocked = await still_running(append_task)

        sneaked_event = build_event("sneaked-0", CHAT_ID, 1)

        batch.append(sneaked_event)

        release_write_lock(blocker)

        new_version = await append_task

        assert was_blocked

        assert new_version == 1

        stored_events = await store.read(CHAT_ID)

        assert stored_event_ids(stored_events) == ["kept-0"]

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 1

    one_row = stored_rows[0]

    assert str(one_row[2]) == "kept-0"


async def test_the_at_column_holds_the_timestamp_an_operator_can_read(
    tmp_path: pathlib.Path,
) -> None:
    """``at`` is the one column ``read`` never looks at, so only the file can pin what it holds.

    Every event this adapter returns is rebuilt from ``payload_json``, which means a store that
    wrote nonsense into ``at`` would pass every test about appends, reads and round trips while
    the column an operator queries the table by said something else entirely. The point of the
    column is that it agrees with the payload, so that is what is asserted: it parses, it is
    aware, and it is the event's own timestamp.
    """
    database_path = database_file(tmp_path)

    stamped_at = datetime(2026, 3, 1, 12, 30, 45, 123456, tzinfo=UTC)

    one_event = build_event_stamped_at("at-0", CHAT_ID, stamped_at)

    async with open_store_on(database_path) as store:
        await store.append(CHAT_ID, [one_event], 0)

    stored_rows = event_rows_of(database_path)

    assert len(stored_rows) == 1

    one_row = stored_rows[0]

    at_text = str(one_row[4])

    recovered_at = datetime.fromisoformat(at_text)

    assert recovered_at.tzinfo is not None

    assert recovered_at.utcoffset() == timedelta(0)

    assert recovered_at == stamped_at

    payload_text = str(one_row[5])

    parsed_event = parse_event(payload_text)

    assert recovered_at == parsed_event.at


async def test_chats_is_sorted_in_python_whatever_collation_the_file_carries(
    tmp_path: pathlib.Path,
) -> None:
    """``chats`` answers in code-point order, so two stores on one file cannot disagree on it.

    SQLite's ``BINARY`` collation and Python's code-point order agree on every string either can
    hold, so a file this adapter created cannot tell the two sorts apart and an ``ORDER BY``
    would look correct. A file whose ``events.chat_id`` another writer declared ``COLLATE
    NOCASE`` can tell them apart, and ``CREATE TABLE IF NOT EXISTS`` means the store opens that
    table as it found it. The last assertion is what keeps this test honest: the database really
    does sort these two ids the other way round.
    """
    database_path = database_file(tmp_path)

    create_nocase_events_table(database_path)

    upper_chat_id = make_chat_id("CHAT-b")

    lower_chat_id = make_chat_id("chat-A")

    async with open_store_on(database_path) as store:
        upper_batch = [build_event("upper-0", upper_chat_id, 0)]

        await store.append(upper_chat_id, upper_batch, 0)

        lower_batch = [build_event("lower-0", lower_chat_id, 1)]

        await store.append(lower_chat_id, lower_batch, 0)

        listed_chats = await store.chats()

    expected_chats = [upper_chat_id, lower_chat_id]

    assert listed_chats == expected_chats

    file_order = chat_ids_in_file_order(database_path)

    assert file_order == [lower_chat_id, upper_chat_id]


async def test_closing_the_store_twice_is_allowed(tmp_path: pathlib.Path) -> None:
    """``aclose`` says a second close does nothing, and nothing else here would notice if it did.

    A store is closed by its own ``aclose`` and by whatever context manager owns it, so the two
    can both fire on one store. If the second close raised, that would surface as a failure in
    whichever teardown ran last rather than as anything about the store.
    """
    database_path = database_file(tmp_path)

    store = await SqliteEventStore.open(database_path)

    batch = build_events(CHAT_ID, 1, "a")

    await store.append(CHAT_ID, batch, 0)

    await store.aclose()

    await store.aclose()

    async with open_store_on(database_path) as reopened:
        after_reopen = await reopened.read(CHAT_ID)

    assert stored_event_ids(after_reopen) == ["a-0"]


async def test_a_row_this_adapter_cannot_decode_is_an_event_store_error(
    tmp_path: pathlib.Path,
) -> None:
    """A row the store did not write must still refuse inside the port's error hierarchy.

    A durable store can be handed back bytes it did not write — a file edited by hand, a partial
    write from an older schema, a row another process inserted. The port promises that every
    refusal is an ``EventStoreError``, and before this the read let ``pydantic``'s own
    ``ValidationError`` out raw: measured, ``isinstance(error, EventStoreError)`` was False. That
    makes crash recovery, written as ``except EventStoreError``, the one caller that crashes on the
    one failure it exists to survive.
    """
    database_path = database_file(tmp_path)

    async with open_store_on(database_path):
        pass

    raw_connection = sqlite3.connect(database_path)

    raw_connection.execute(
        "INSERT INTO events (chat_id, version, event_id, type, at, payload_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("chat-corrupt", 1, "ev-1", "MessageReceived", "2026-01-01T00:00:00.000000Z", "{}"),
    )

    raw_connection.commit()

    raw_connection.close()

    async with open_store_on(database_path) as store:
        with pytest.raises(CorruptEventError) as raised:
            await store.read(make_chat_id("chat-corrupt"))

    error = raised.value

    assert isinstance(error, EventStoreError)

    assert error.chat_id == "chat-corrupt"

    assert error.version == 1

    assert "could not be decoded" in str(error)
