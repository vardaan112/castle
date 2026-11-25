"""The burst window: one sender's run of messages in one chat, collected before intake runs.

A window slides. Every message pushes its close out by ``burst_window_ms``, so a member typing
three lines in a row asks one question, and two hard limits stop a fast talker from holding the
window open for ever: ``max_burst_window_ms`` from the first message, and ``max_burst_messages``.
A reply and a stop phrase both close the window at once, with the message that closed it inside.

The key is the pair (chat, sender), so two members typing at the same time never merge and neither
do two chats. A closed window is handed back as a ``ClosedBurst`` rather than as an actor input,
because ``intake`` sits below ``actor`` in the import layers; ``actor/registry.py`` is where one
becomes a ``BurstClosed``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial

from chatagent.domain.ids import ChatId, MessageId, UserId
from chatagent.domain.messages import ChatMessage
from chatagent.intake.rules import IntakeConfig, text_is_a_stop_phrase
from chatagent.ports.clock import Clock, TimerHandle

__all__ = [
    "BurstSink",
    "ClockDebouncer",
    "ClosedBurst",
]

MIN_BURST_MESSAGES = 1

NO_MILLISECONDS = 0


@dataclass(frozen=True)
class ClosedBurst:
    """One sender's collected run of messages, in arrival order.

    It names no chat: a sink is attached per chat, so the chat is what the caller already knows
    and what it would have to agree with.
    """

    user_id: UserId

    message_ids: tuple[MessageId, ...]


type BurstSink = Callable[[ClosedBurst], None]
"""Where one chat's closed windows go, which is the actor's own adapter for that chat.

It is handed over by ``attach`` rather than taken at construction, because one debouncer serves
every chat in the process and has to reach a different actor per chat id.
"""


@dataclass(frozen=True)
class _WindowKey:
    """The pair a window belongs to: one chat and one sender inside it."""

    chat_id: ChatId

    user_id: UserId


class _Window:
    """One open window: when it opened, what it has collected, and the timer that will close it."""

    def __init__(self, opened_at: datetime) -> None:
        """Start an empty window at the instant its first message arrived.

        Args:
            opened_at: The clock reading the hard cap is measured from.
        """
        self.opened_at = opened_at

        self.message_ids: list[MessageId] = []

        self.handle: TimerHandle | None = None


def _check_the_burst_tunables(config: IntakeConfig) -> None:
    """Reject a configuration whose windows could never behave.

    ``DECISIONS.md`` gives the bounds of the three burst fields to the window that reads them
    rather than to ``IntakeConfig``, which is why they are checked here.

    Args:
        config: The tunables to check.

    Raises:
        ValueError: If a duration is negative, if the hard cap is shorter than the sliding window,
            or if the count cap would close a window before it could hold a message.
    """
    if config.burst_window_ms < NO_MILLISECONDS:
        negative_window = f"burst_window_ms must not be negative, got {config.burst_window_ms}"

        raise ValueError(negative_window)

    if config.max_burst_window_ms < config.burst_window_ms:
        short_cap = (
            f"max_burst_window_ms must not be shorter than burst_window_ms, got "
            f"{config.max_burst_window_ms} against {config.burst_window_ms}"
        )

        raise ValueError(short_cap)

    if config.max_burst_messages < MIN_BURST_MESSAGES:
        empty_burst = (
            f"max_burst_messages must be at least {MIN_BURST_MESSAGES}, got "
            f"{config.max_burst_messages}"
        )

        raise ValueError(empty_burst)


class ClockDebouncer:
    """Collects each sender's run of messages into one burst, on timers from the injected clock."""

    def __init__(self, clock: Clock, config: IntakeConfig) -> None:
        """Start a debouncer serving no chats, with nothing collected.

        Args:
            clock: Where every window's deadline is measured and set.
            config: The three burst tunables: the sliding window, the hard cap and the count.

        Raises:
            ValueError: If a window would be negative, if the hard cap is shorter than the
                sliding window it is meant to cap, or if no window could hold a message.
        """
        _check_the_burst_tunables(config)

        self._clock = clock

        self._config = config

        self._sinks: dict[ChatId, BurstSink] = {}

        self._windows: dict[_WindowKey, _Window] = {}

    def attach(self, chat_id: ChatId, sink: BurstSink) -> None:
        """Say where one chat's closed windows should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's closed bursts.
        """
        self._sinks[chat_id] = sink

    def detach(self, chat_id: ChatId) -> None:
        """Forget one chat: its open windows are dropped and their timers cancelled.

        Args:
            chat_id: The chat whose actor is closing. One this debouncer does not serve is not an
                error.
        """
        self._sinks.pop(chat_id, None)

        keys = self._keys_of(chat_id)

        for one_key in keys:
            window = self._windows.pop(one_key)

            self._cancel_the_timer_of(window)

    def add(self, message: ChatMessage) -> None:
        """Put one message in its sender's window, extending it or closing it there and then.

        Args:
            message: The message, already stamped with its position in the chat.
        """
        key = _WindowKey(chat_id=message.chat_id, user_id=message.sender)

        now = self._clock.now()

        window = self._windows.get(key)

        if window is None:
            window = _Window(opened_at=now)

            self._windows[key] = window

        window.message_ids.append(message.message_id)

        closes_now = self._message_closes_the_window(message, window)

        if closes_now:
            self._close(key, window)

            return

        self._arm(key, window, now)

    def open_window_count(self) -> int:
        """Return how many windows are collecting right now, across every chat and sender."""
        open_count = len(self._windows)

        return open_count

    async def aclose(self) -> None:
        """Drop every open window and cancel its timer, so nothing this set outlives it.

        An open window is dropped rather than flushed: the actors it would have been delivered to
        are closing too, and a burst submitted to a closed actor is dropped there instead.
        """
        windows = self._windows

        self._windows = {}

        self._sinks = {}

        for one_key in windows:
            self._cancel_the_timer_of(windows[one_key])

    def _keys_of(self, chat_id: ChatId) -> list[_WindowKey]:
        """Return the keys of every open window in one chat.

        Args:
            chat_id: The chat to look for.

        Returns:
            One key per open window of that chat, which the caller may then remove.
        """
        collected: list[_WindowKey] = []

        for one_key in self._windows:
            if one_key.chat_id != chat_id:
                continue

            collected.append(one_key)

        return collected

    def _message_closes_the_window(self, message: ChatMessage, window: _Window) -> bool:
        """Report whether the message just added ends its window instead of extending it.

        Args:
            message: The message just added.
            window: The window it went into, which already holds it.

        Returns:
            True for a reply, for a stop phrase, and for the message that reaches the count cap.
        """
        replies_to_something = message.reply_to is not None

        if replies_to_something:
            return True

        text_is_a_stop_phrase_now = text_is_a_stop_phrase(message.text, self._config)

        if text_is_a_stop_phrase_now:
            return True

        collected_count = len(window.message_ids)

        window_is_full = collected_count >= self._config.max_burst_messages

        return window_is_full

    def _arm(self, key: _WindowKey, window: _Window, now: datetime) -> None:
        """Set one window's close for the earlier of the sliding deadline and the hard cap.

        Args:
            key: The window's chat and sender.
            window: The window to re-arm.
            now: The instant the message that extended it arrived.
        """
        soft_deadline = now + timedelta(milliseconds=self._config.burst_window_ms)

        hard_deadline = window.opened_at + timedelta(milliseconds=self._config.max_burst_window_ms)

        deadline = soft_deadline

        if hard_deadline < soft_deadline:
            deadline = hard_deadline

        self._cancel_the_timer_of(window)

        window.handle = self._clock.call_at(deadline, partial(self._window_is_due, key))

    def _window_is_due(self, key: _WindowKey) -> None:
        """Close one window because its deadline has come.

        The lookup is strict: a window is removed and its timer cancelled together, so a key whose
        timer fires after the window has gone is a bug worth a ``KeyError``.

        Args:
            key: The window's chat and sender.
        """
        window = self._windows[key]

        self._close(key, window)

    def _close(self, key: _WindowKey, window: _Window) -> None:
        """Hand one window's messages to its chat as a burst, and forget the window.

        Args:
            key: The window's chat and sender.
            window: The window to close, which is removed before anything is delivered.
        """
        self._windows.pop(key)

        self._cancel_the_timer_of(window)

        sink = self._sinks.get(key.chat_id)

        if sink is None:
            return

        closed = ClosedBurst(user_id=key.user_id, message_ids=tuple(window.message_ids))

        sink(closed)

    def _cancel_the_timer_of(self, window: _Window) -> None:
        """Call off one window's close, if it had one set.

        Args:
            window: The window whose timer is no longer owed.
        """
        handle = window.handle

        window.handle = None

        if handle is None:
            return

        handle.cancel()
