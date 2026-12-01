"""The player: injects one scenario's messages into a live chat, at the times the file names.

It is deliberately the dumbest part of the feature. Everything that makes a scenario interesting
is already in the data or in the system under it: the player waits, injects, and remembers which
platform message each label stands for, so a later line can reply to an earlier one. The times are
real seconds on the injected clock, because the burst window is real too.
"""

from collections.abc import Callable

from chatagent.demo.scenario import DemoScenario
from chatagent.domain.ids import ChatId, MessageId, UserId, make_user_id
from chatagent.ports.clock import Clock

__all__ = ["MILLISECONDS_PER_SECOND", "MessageSender", "play_scenario"]

type MessageSender = Callable[[ChatId, UserId, str, MessageId | None], MessageId]
"""How a line reaches the platform: given a chat, a sender, text and a quote, it returns the id.

A callable rather than the gateway itself, because the player has no business knowing which
platform it is driving, and because the web server already owns the one call that injects.
"""

MILLISECONDS_PER_SECOND = 1000.0


async def play_scenario(
    scenario: DemoScenario,
    chat_id: ChatId,
    send: MessageSender,
    clock: Clock,
) -> tuple[MessageId, ...]:
    """Inject every line of one scenario into one chat, waiting between them as the file says.

    Args:
        scenario: The scenario to play.
        chat_id: The fresh chat it plays in.
        send: How a line reaches the platform.
        clock: The only place the waiting happens.

    Returns:
        The platform id of every message injected, in order.

    Raises:
        ValueError: If a line replies to a label no earlier line carries, which validation
            already refuses and this re-checks rather than quietly dropping the quote.
    """
    injected: list[MessageId] = []

    by_label: dict[str, MessageId] = {}

    reached_ms = 0

    for one_message in scenario.messages:
        wait_ms = one_message.at_ms - reached_ms

        if wait_ms > 0:
            await clock.sleep(wait_ms / MILLISECONDS_PER_SECOND)

        reached_ms = one_message.at_ms

        quoted: MessageId | None = None

        if one_message.reply_to is not None:
            quoted = by_label.get(one_message.reply_to)

            if quoted is None:
                missing_message = f"{one_message.reply_to} is not a label this scenario injected"

                raise ValueError(missing_message)

        sender = make_user_id(one_message.sender)

        delivered = send(chat_id, sender, one_message.text, quoted)

        injected.append(delivered)

        if one_message.label is not None:
            by_label[one_message.label] = delivered

    return tuple(injected)
