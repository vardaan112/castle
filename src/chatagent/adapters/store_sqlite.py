"""The durable event store: one SQLite file, one row per event, one transaction per append.

This is the adapter the demo runs on and the only store that survives a restart. It satisfies the
same contract as ``store_memory.py`` and is read against it: every requirement either store must
meet lives in ``tests/contracts/event_store_contract.py`` and runs against both.

**One ``BEGIN IMMEDIATE`` per append, taken before the version is read.** ``aiosqlite`` opens the
connection in autocommit mode here, and a bare ``BEGIN`` is *deferred*: it takes no write lock
until the first write, so two writers would both read the same current version, both pass the
``expected_version`` check, and the loser would then fail at insert time with a confusing primary
key collision instead of a clean ``ConcurrencyError``. ``BEGIN IMMEDIATE`` takes the file's write
lock first, which makes the check-then-write one atomic step against every other writer of the
file, in this process or any other. A second writer blocks on the lock for up to
``BUSY_TIMEOUT_SECONDS``, then reads the version the winner moved the chat to and is refused with
``ConcurrencyError``, which is the refusal the port documents.

An ``asyncio.Lock`` sits outside that transaction as well, because one connection cannot hold two
transactions at once: two appends on the *same* store instance would otherwise interleave at an
``await`` and the second ``BEGIN IMMEDIATE`` would be an error rather than a wait. The lock
serialises appends through one instance; ``BEGIN IMMEDIATE`` serialises instances and processes
against each other. Both are needed and neither replaces the other.

**All or nothing is SQLite's guarantee, not this module's.** Every row of a batch is inserted inside
the one transaction, so an exception part way through leaves none of them: the ``except`` below
rolls the transaction back, and even if that rollback never runs — a cancellation delivered twice,
a process that dies — the rows were never committed and closing the connection or recovering the
WAL discards them. A duplicate ``event_id`` is found by the ``UNIQUE`` constraint rather than by a
pre-flight ``SELECT``, which is why the rows are inserted one statement at a time: the insert that
raises names the offending event, so ``sqlite3.IntegrityError`` becomes the port's
``DuplicateEventError`` carrying the id that was not new. Nothing else in the ``events`` table can
raise an integrity error on this path — the chat's next version is read under the write lock, so
the primary key cannot collide, and pydantic has already refused a null field.

**Subscribers see events only after commit, and only this process's events.** The fan-out in
``_subscriptions.py`` is filled after ``COMMIT`` returns, so nothing a subscriber receives can
still be rolled back, and the two are **one step a cancellation cannot interrupt**: a commit that
landed is a commit every subscriber hears about, whatever happened to the caller that asked for it.
``_commit_and_publish_to_completion`` is where that is arranged and why. It is an in-process queue,
so a subscriber hears nothing about an append made
by another process or by a second store instance on the same file, however durable that append is:
``subscribe`` is this store's stream of its own commits, and a reader that must see every writer's
events polls ``read`` instead. Closing that gap needs a change notification SQLite does not
provide; the Redpanda adapter is where a cross-process stream belongs.

**WAL and ``synchronous=NORMAL``.** Write-ahead logging lets readers run while a writer holds the
write lock, which is what keeps ``read`` and ``version`` free of the append lock, and it is
persisted in the file header, so a reopened file is still in WAL mode. ``synchronous=NORMAL`` is
the matching choice: in WAL mode it keeps every commit atomic and durable against a process crash,
and gives up only the guarantee that the very last commits survive an operating system crash or a
power cut. The alternative is an ``fsync`` per append, which was
measured rather than assumed and costs far less than this file once claimed: 1,000 appends take
1.05 s under NORMAL and 0.99 s under FULL on this machine, i.e. no measurable difference. NORMAL
is kept because it is the right durability trade for a WAL database, not because FULL is slow.
"""

import asyncio
import pathlib
import sqlite3
from collections.abc import AsyncIterator, Sequence

import aiosqlite
from pydantic import ValidationError

from chatagent.adapters._subscriptions import SubscriptionHub
from chatagent.domain.events import Event, dump_event, parse_event
from chatagent.domain.ids import ChatId, make_chat_id
from chatagent.ports.event_store import (
    ChatMismatchError,
    ConcurrencyError,
    CorruptEventError,
    DuplicateEventError,
    EventStore,
    EventStoreError,
    StoredEvent,
)

__all__ = ["SCHEMA_VERSION", "SchemaVersionError", "SqliteEventStore"]

SCHEMA_VERSION = 1

SCHEMA_VERSION_TEXT = str(SCHEMA_VERSION)

SCHEMA_VERSION_KEY = "schema_version"

BUSY_TIMEOUT_SECONDS = 10.0

WAL_PRAGMA_SQL = "PRAGMA journal_mode=WAL"

SYNCHRONOUS_PRAGMA_SQL = "PRAGMA synchronous=NORMAL"

BEGIN_IMMEDIATE_SQL = "BEGIN IMMEDIATE"

COMMIT_SQL = "COMMIT"

ROLLBACK_SQL = "ROLLBACK"

CREATE_EVENTS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS events ("
    "chat_id TEXT NOT NULL, "
    "version INTEGER NOT NULL, "
    "event_id TEXT NOT NULL UNIQUE, "
    "type TEXT NOT NULL, "
    "at TEXT NOT NULL, "
    "payload_json TEXT NOT NULL, "
    "PRIMARY KEY (chat_id, version))"
)

CREATE_META_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT NOT NULL PRIMARY KEY, value TEXT NOT NULL)"
)

SELECT_META_VALUE_SQL = "SELECT value FROM meta WHERE key = ?"

INSERT_META_VALUE_SQL = "INSERT INTO meta (key, value) VALUES (?, ?)"

SELECT_CURRENT_VERSION_SQL = "SELECT COALESCE(MAX(version), 0) FROM events WHERE chat_id = ?"

SELECT_EVENTS_SQL = (
    "SELECT chat_id, version, payload_json FROM events "
    "WHERE chat_id = ? AND version > ? ORDER BY version"
)

SELECT_CHATS_SQL = "SELECT DISTINCT chat_id FROM events"

INSERT_EVENT_SQL = (
    "INSERT INTO events (chat_id, version, event_id, type, at, payload_json) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)


class SchemaVersionError(EventStoreError):
    """A database file written by a schema this adapter does not know how to read."""

    path: str

    found_version: str

    supported_version: int

    def __init__(self, path: str, found_version: str, supported_version: int) -> None:
        """Record the file, the schema version it holds and the one this adapter reads.

        Args:
            path: The database file that was opened.
            found_version: The schema version the file's ``meta`` table holds, as text.
            supported_version: The only schema version this adapter reads.
        """
        self.path = path

        self.found_version = found_version

        self.supported_version = supported_version

        message = (
            f"database {path} is at schema_version {found_version}, "
            f"but this adapter only reads schema_version {supported_version}"
        )

        super().__init__(message)


class SqliteEventStore:
    """An event store holding every chat's events in one SQLite file, one row per event."""

    def __init__(
        self,
        path: str,
        connection: aiosqlite.Connection,
        read_connection: aiosqlite.Connection,
    ) -> None:
        """Wrap two connections whose schema is already checked, the writer's pragmas with it.

        ``_prepare_file`` runs on the write connection only, so the read connection carries
        SQLite's defaults. Harmless, because a read connection never fsyncs.

        ``open`` is the way in: it is what sets WAL mode, creates the tables and refuses a file
        this adapter cannot read. Building a store around connections that have had none of that
        done to them gives a store whose first append fails.

        There are **two** connections, and the second one is not an optimisation. SQLite shows a
        connection its own uncommitted writes, and ``aiosqlite`` serialises every statement for one
        connection onto one worker thread in arrival order — so a read submitted between two of an
        append's inserts ran *inside* the open transaction and returned a batch part way through.
        Measured on one eight-event batch, a polling reader saw three rows at version four and
        seven rows at version eight. The memory store cannot do that, because its critical section
        is synchronous, so the two stores disagreed about something the shared contract suite does
        not test. Write-ahead logging gives readers isolation from **other** connections, which is
        the guarantee this uses, and none at all from their own.

        A second consequence of sharing was head-of-line blocking: an append waiting on the file's
        write lock held this store's own reads behind it on the one worker thread, measured at a
        full ten-second busy timeout for a `version()` that takes no lock.

        Args:
            path: The database file the connections were opened on, used in error messages.
            connection: The connection appends run on, which this store owns and closes.
            read_connection: The connection reads run on, likewise owned and closed.
        """
        self._path = path

        self._connection = connection

        self._read_connection = read_connection

        self._subscription_hub = SubscriptionHub()

        self._append_lock = asyncio.Lock()

    @classmethod
    async def open(cls, path: str | pathlib.Path) -> "SqliteEventStore":
        """Open or create one database file and return the store that owns it.

        The connection is opened in autocommit mode, so the only transactions on it are the ones
        this module writes out loud: a read runs no transaction at all and an append runs exactly
        one. A file that does not exist is created with an empty schema at ``SCHEMA_VERSION``; a
        file that exists keeps its events and is checked for a schema this adapter can read.

        Args:
            path: The database file to open, which is created if it does not exist.

        Returns:
            A store holding whatever that file already held.

        Raises:
            SchemaVersionError: If the file names a schema version other than SCHEMA_VERSION.
        """
        path_text = str(path)

        connection = await aiosqlite.connect(
            path_text, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None
        )

        try:
            await cls._prepare_file(connection, path_text)

            read_connection = await aiosqlite.connect(
                path_text, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None
            )
        except BaseException:
            await connection.close()

            raise

        store = cls(path_text, connection, read_connection)

        return store

    async def aclose(self) -> None:
        """Close this store's connection, after which the file is left to the next opener.

        The append lock is taken first, so a close that arrives while an append is part way
        through its transaction waits for that transaction rather than pulling the connection out
        from under it. Closing twice is allowed and does nothing the second time.
        """
        async with self._append_lock:
            await self._connection.close()

            await self._read_connection.close()

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Append a batch of events to one chat, all of them or none.

        Args:
            chat_id: The chat to append to.
            events: The events to append, in the order they should be stored. An empty sequence
                changes nothing and returns the chat's current version.
            expected_version: The version the caller believes the chat is at, which must equal the
                chat's current version. A chat with no events is at version 0.

        Returns:
            The chat's version after the append, which is the version of the last event stored.

        Raises:
            ConcurrencyError: If expected_version is not the chat's current version.
            ChatMismatchError: If any event's chat_id is not chat_id.
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        events_to_append = list(events)

        async with self._append_lock:
            new_version = await self._append_in_one_transaction(
                chat_id, events_to_append, expected_version
            )

        return new_version

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Read one chat's events in version order.

        Each row's event is rebuilt from its ``payload_json`` by ``parse_event``, so a stored
        event is validated again on the way out and a row this adapter could not have written is
        refused rather than folded.

        Args:
            chat_id: The chat to read. A chat the store has never held reads as empty.
            after: Return only versions strictly greater than this. The default of 0 returns the
                whole chat, because the first event in a chat has version 1.

        Returns:
            The matching events, ascending by version.
        """
        parameters = (chat_id, after)

        rows = await self._fetch_rows(SELECT_EVENTS_SQL, parameters)

        selected_events: list[StoredEvent] = []

        for one_row in rows:
            row_chat_id = make_chat_id(str(one_row[0]))

            row_version = int(one_row[1])

            payload_json = str(one_row[2])

            try:
                one_event = parse_event(payload_json)
            except ValidationError as decode_error:
                raise CorruptEventError(
                    row_chat_id, row_version, str(decode_error)
                ) from decode_error

            stored_event = StoredEvent(chat_id=row_chat_id, version=row_version, event=one_event)

            selected_events.append(stored_event)

        return selected_events

    async def version(self, chat_id: ChatId) -> int:
        """Return the version one chat is currently at.

        Args:
            chat_id: The chat to measure.

        Returns:
            The highest version the chat holds, read as ``MAX(version)``, which is 0 for a chat
            the store has never held and is the count of events for any history this adapter
            wrote.
        """
        current_version = await self._current_version(chat_id)

        return current_version

    async def chats(self) -> list[ChatId]:
        """Return every chat the store holds events for.

        The sort runs in Python rather than as an ``ORDER BY``, so two stores answer in one order
        whatever collation the database file happens to carry.

        Returns:
            The chat ids, sorted.
        """
        no_parameters: tuple[object, ...] = ()

        rows = await self._fetch_rows(SELECT_CHATS_SQL, no_parameters)

        chat_ids: list[ChatId] = []

        for one_row in rows:
            one_chat_id = make_chat_id(str(one_row[0]))

            chat_ids.append(one_chat_id)

        chat_ids.sort()

        return chat_ids

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return an iterator over every event this store commits from now on, across all chats.

        Returns:
            An async iterator of stored events, in commit order. Closing it unregisters the
            subscription. It carries this process's commits only, as the module docstring says.
        """
        subscription_iterator = self._subscription_hub.subscribe()

        return subscription_iterator

    @classmethod
    async def _prepare_file(cls, connection: aiosqlite.Connection, path_text: str) -> None:
        """Set the pragmas, create the schema and refuse a file this adapter cannot read.

        The pragmas run before the transaction because ``journal_mode`` cannot be changed inside
        one. The schema and its version are then one transaction, so two processes opening the
        same new file cannot both write the ``meta`` row.

        Args:
            connection: The freshly opened connection.
            path_text: The file the connection was opened on, used in error messages.

        Raises:
            SchemaVersionError: If the file names a schema version other than SCHEMA_VERSION.
        """
        await connection.execute(WAL_PRAGMA_SQL)

        await connection.execute(SYNCHRONOUS_PRAGMA_SQL)

        await connection.execute(BEGIN_IMMEDIATE_SQL)

        try:
            await connection.execute(CREATE_EVENTS_TABLE_SQL)

            await connection.execute(CREATE_META_TABLE_SQL)

            await cls._check_schema_version(connection, path_text)
        except BaseException:
            await connection.execute(ROLLBACK_SQL)

            raise

        await connection.execute(COMMIT_SQL)

    @classmethod
    async def _check_schema_version(cls, connection: aiosqlite.Connection, path_text: str) -> None:
        """Stamp a new file with this adapter's schema version, or refuse an unknown one.

        Args:
            connection: The connection, inside the schema transaction.
            path_text: The file the connection was opened on, used in error messages.

        Raises:
            SchemaVersionError: If the file names a schema version other than SCHEMA_VERSION.
        """
        parameters = (SCHEMA_VERSION_KEY,)

        cursor = await connection.execute(SELECT_META_VALUE_SQL, parameters)

        fetched_rows = await cursor.fetchall()

        rows = list(fetched_rows)

        row_count = len(rows)

        if row_count == 0:
            new_row = (SCHEMA_VERSION_KEY, SCHEMA_VERSION_TEXT)

            await connection.execute(INSERT_META_VALUE_SQL, new_row)

            return

        first_row = rows[0]

        found_version = str(first_row[0])

        if found_version != SCHEMA_VERSION_TEXT:
            raise SchemaVersionError(path_text, found_version, SCHEMA_VERSION)

    async def _append_in_one_transaction(
        self, chat_id: ChatId, events_to_append: list[Event], expected_version: int
    ) -> int:
        """Run one append as one ``BEGIN IMMEDIATE`` transaction and fan the commit out.

        The write lock is taken before the chat's version is read, so no other writer of this file
        can move the chat between the check and the insert. Every refusal rolls the transaction
        back before it leaves, and the subscribers are filled after the commit, so a subscriber
        never sees a row that could still disappear.

        The commit and the fan-out are one uncancellable step, which
        ``_commit_and_publish_to_completion`` arranges; everything before them stays cancellable,
        so a cancellation at the ``BEGIN`` or between two inserts still rolls back and leaves no
        row at all.

        The ``BEGIN IMMEDIATE`` and the ``COMMIT`` both run **inside** the ``try`` — the commit on
        a task this method does not leave until that task is done, so a commit that raises raises
        here — and that is load-bearing rather than tidy. ``aiosqlite`` queues a statement on its
        worker thread before
        its only await, so a cancellation delivered at either await lands after the statement has
        already run. With the ``BEGIN`` outside, one ordinary cancellation left a transaction open
        that nothing would ever close: the file's write lock stayed held for the store's lifetime,
        every other instance and process blocked to the busy timeout, and every later append on
        this store raised an untyped ``OperationalError``. The store never healed. A ``COMMIT`` that
        fails on its own — a full disk, an I/O error — reached the same state with no cancellation
        at all.

        The failure path calls ``connection.rollback()`` rather than issuing a ``ROLLBACK``
        statement, because under ``isolation_level=None`` that call rolls back an explicit
        ``BEGIN IMMEDIATE`` and is a silent no-op when there is no transaction — so there is no
        error to swallow and no branch to cover. A first attempt at this fix caught
        ``sqlite3.OperationalError`` around a ``ROLLBACK`` statement, which also hid a rollback
        that failed because the file was locked or the disk was full, leaving the transaction open:
        the state the rollback exists to prevent.

        Args:
            chat_id: The chat to append to.
            events_to_append: The events to append, in order, already copied from the caller.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's version after the append.

        Raises:
            ConcurrencyError: If expected_version is not the chat's current version.
            ChatMismatchError: If any event's chat_id is not chat_id.
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        try:
            await self._connection.execute(BEGIN_IMMEDIATE_SQL)

            new_version, committed_events = await self._write_batch(
                chat_id, events_to_append, expected_version
            )

            await self._commit_and_publish_to_completion(committed_events)
        except BaseException:
            await self._connection.rollback()

            raise

        return new_version

    async def _commit_and_publish_to_completion(self, committed_events: list[StoredEvent]) -> None:
        """Commit and fan out as one step a cancellation cannot interrupt, then re-raise it.

        A cancellation delivered at the ``COMMIT`` await lands after the commit has run, because
        ``aiosqlite`` queues the statement on its worker thread before it awaits anything. The
        batch is durable from that moment, so an append that unwound there would leave every
        subscriber permanently behind a log the file already holds, with nothing to re-deliver it:
        the commit cannot be taken back and the fan-out has no replay. Commit and publish are
        therefore one unit, and the caller is told about its cancellation afterwards.

        **Why this completes both steps rather than hoping they run.** ``asyncio.shield`` on its
        own does not. The shielded work survives the caller's cancellation, but the caller leaves
        holding no handle on it, so it runs at some later turn of the loop with nobody waiting:
        after this store's append lock has been released, possibly after ``aclose`` has closed the
        connection under it, and not at all if the loop stops first. That is the shape this
        module's history records as written and rejected for the rollback window. Three things
        close the hole here.

        The task is created at a point no cancellation can be delivered at, because there is no
        ``await`` between the end of the batch and ``create_task``, and a coroutine only receives
        a cancellation where it suspends. Cancelling the caller's task cannot cancel it either,
        since ``shield`` is what the caller awaits and only the shield's own future is cancelled.
        And this method does not return, by any path, until ``commit_task.done()`` is true: a
        delivered ``CancelledError`` is absorbed and the loop waits again, so the commit and the
        publish are finished before any caller observes anything. The loop also holds while a
        second and third cancellation arrive, which a single catch-then-await would not.

        The price is honest: the window is genuinely uncancellable, so an append parked on a
        ``COMMIT`` that never returns can no longer be cancelled out of. It is the step whose
        half-done state is unrecoverable, and it is bounded by one ``COMMIT`` on a write lock this
        transaction already holds.

        The append's own ``asyncio.Lock`` is still held throughout, because the caller is still
        inside it, so the commit lands and the fan-out runs before any other append begins and
        before ``aclose`` can take the connection away.

        Args:
            committed_events: The records written in the open transaction, in insertion order.

        Raises:
            asyncio.CancelledError: If the caller was cancelled while this ran, re-raised once the
                commit and the fan-out are both finished.
        """
        commit_coroutine = self._commit_and_publish(committed_events)

        commit_task = asyncio.create_task(commit_coroutine)

        delivered_cancellation: asyncio.CancelledError | None = None

        while not commit_task.done():
            try:
                await asyncio.shield(commit_task)
            except asyncio.CancelledError as cancellation:
                delivered_cancellation = cancellation

        if delivered_cancellation is not None:
            raise delivered_cancellation

    async def _commit_and_publish(self, committed_events: list[StoredEvent]) -> None:
        """Commit the open transaction and hand the batch to every subscriber.

        This runs as its own task so that nothing between the two can be interrupted. The fan-out
        is synchronous, so a commit that returns is a commit every live subscriber has already
        been given, in insertion order, before this task finishes.

        Args:
            committed_events: The records written in the open transaction, in insertion order.
        """
        await self._connection.execute(COMMIT_SQL)

        self._subscription_hub.publish(committed_events)

    async def _write_batch(
        self, chat_id: ChatId, events_to_append: list[Event], expected_version: int
    ) -> tuple[int, list[StoredEvent]]:
        """Check every rule and insert every row, inside the caller's open transaction.

        The checks run in the order the port documents them — version, then chat, then ids — so a
        batch that breaks more than one reports the version conflict first, and the version is
        checked before the batch is looked at at all, which is why an empty batch naming a stale
        version is a conflict rather than a silent no-op.

        Args:
            chat_id: The chat to append to.
            events_to_append: The events to append, in order.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's version after the append, and the records that were inserted.

        Raises:
            ConcurrencyError: If expected_version is not the chat's current version.
            ChatMismatchError: If any event's chat_id is not chat_id.
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        current_version = await self._current_version(chat_id)

        if expected_version != current_version:
            raise ConcurrencyError(expected_version, current_version)

        event_count = len(events_to_append)

        if event_count == 0:
            nothing_written: list[StoredEvent] = []

            empty_outcome = (current_version, nothing_written)

            return empty_outcome

        self._check_every_event_belongs_to_the_chat(chat_id, events_to_append)

        committed_events = await self._insert_every_event(
            chat_id, events_to_append, current_version
        )

        last_stored_event = committed_events[-1]

        new_version = last_stored_event.version

        outcome = (new_version, committed_events)

        return outcome

    def _check_every_event_belongs_to_the_chat(
        self, chat_id: ChatId, events_to_append: list[Event]
    ) -> None:
        """Reject a batch holding an event that belongs to another chat.

        Args:
            chat_id: The chat being appended to.
            events_to_append: The events the caller passed, in order.

        Raises:
            ChatMismatchError: If any event's chat_id is not chat_id.
        """
        for one_event in events_to_append:
            if one_event.chat_id != chat_id:
                raise ChatMismatchError(chat_id, one_event.chat_id)

    async def _insert_every_event(
        self, chat_id: ChatId, events_to_append: list[Event], current_version: int
    ) -> list[StoredEvent]:
        """Number the batch and insert it row by row, inside the caller's open transaction.

        Args:
            chat_id: The chat being appended to.
            events_to_append: The validated events, in order.
            current_version: The version the chat is at before this batch.

        Returns:
            The records that were inserted, in the order they were inserted.

        Raises:
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        committed_events: list[StoredEvent] = []

        next_version = current_version

        for one_event in events_to_append:
            next_version = next_version + 1

            stored_event = StoredEvent(chat_id=chat_id, version=next_version, event=one_event)

            await self._insert_one_event(stored_event)

            committed_events.append(stored_event)

        return committed_events

    async def _insert_one_event(self, stored_event: StoredEvent) -> None:
        """Insert one record, turning the unique constraint into the port's typed refusal.

        The ``at`` column carries ``datetime.isoformat()``, which keeps the UTC offset and reads
        back through ``datetime.fromisoformat`` as the aware value the domain requires. It is
        there for an operator reading the table: ``payload_json`` is what ``read`` rebuilds the
        event from, so the two cannot drift into disagreeing about what the event was.

        Args:
            stored_event: The record to insert, already numbered.

        Raises:
            DuplicateEventError: If the event_id is already in the table, whether another chat's
                row or an earlier row of this same batch holds it.
        """
        one_event = stored_event.event

        payload_json = dump_event(one_event)

        stamped_at = one_event.at.isoformat()

        row = (
            stored_event.chat_id,
            stored_event.version,
            one_event.event_id,
            one_event.type,
            stamped_at,
            payload_json,
        )

        try:
            await self._connection.execute(INSERT_EVENT_SQL, row)
        except sqlite3.IntegrityError as collision:
            duplicate = DuplicateEventError(one_event.event_id)

            raise duplicate from collision

    async def _current_version(self, chat_id: ChatId) -> int:
        """Return the highest version one chat holds, which is 0 when it holds nothing.

        ``COALESCE`` means the query answers with a row whatever the table holds, so there is no
        "no rows" case for a caller to get wrong.

        Args:
            chat_id: The chat to measure.

        Returns:
            The chat's current version.
        """
        parameters = (chat_id,)

        rows = await self._fetch_rows(SELECT_CURRENT_VERSION_SQL, parameters)

        first_row = rows[0]

        current_version = int(first_row[0])

        return current_version

    async def _fetch_rows(self, sql: str, parameters: Sequence[object]) -> list[sqlite3.Row]:
        """Run one parametrized query and return its rows as a list.

        Every value this module sends to SQLite travels as a bound parameter, so no chat id,
        event id or payload is ever spliced into SQL text.

        The read connection is used, never the append connection: a reader on the writer's own
        connection sees the writer's uncommitted rows, and shares the writer's worker thread.

        Args:
            sql: The statement to run, with ``?`` placeholders for every value.
            parameters: The values to bind, in placeholder order.

        Returns:
            The rows the query returned, in the order the query ordered them.
        """
        cursor = await self._read_connection.execute(sql, parameters)

        fetched_rows = await cursor.fetchall()

        rows = list(fetched_rows)

        return rows


_IMPLEMENTS_EVENT_STORE: type[EventStore] = SqliteEventStore
