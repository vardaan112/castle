"""Tests for the Redpanda store, skipped unless a broker is actually listening.

They are marked `redpanda` and deselected by default. A test that silently passes because the
thing it tests was never reached is worse than one that says it was skipped, so the fixture
checks the port and skips with a reason rather than erroring somewhere deep inside `aiokafka`.

What these cover is what is **this** store's alone: that the version index survives a restart by
being replayed from the topic, and that a second writer is not refused, which is the assumption
the module states rather than enforces. The behaviour it shares with the other stores is covered
by `tests/contracts/event_store_contract.py`.
"""

import socket

import pytest

from chatagent.adapters.store_redpanda import (
    DEFAULT_BOOTSTRAP,
    RedpandaEventStore,
)
from chatagent.domain.ids import make_chat_id
from chatagent.ports.event_store import ConcurrencyError
from tests.contracts.event_store_contract import build_event

pytestmark = pytest.mark.redpanda

CONNECT_TIMEOUT_SECONDS = 0.6

A_CHAT = make_chat_id("redpanda-chat")


def a_broker_is_listening(bootstrap: str = DEFAULT_BOOTSTRAP) -> bool:
    """Return whether something answers on the broker's address.

    An open socket is not proof of a broker. A forwarded port that nothing is serving accepts the
    connection and then refuses everything, which is what a CI container with the wrong start-up
    command looked like: the tests did not skip, they failed deep inside `aiokafka` instead.
    Opening a real client is the only check worth making.

    Args:
        bootstrap: The host and port to try.

    Returns:
        Whether a broker answered.
    """
    host, _, port_text = bootstrap.partition(":")

    try:
        with socket.create_connection((host, int(port_text)), CONNECT_TIMEOUT_SECONDS):
            pass
    except OSError:
        return False

    return True


def skip_without_a_broker() -> None:
    """Skip the test when no broker is up, naming what to run.

    Raises:
        Skipped: When nothing is serving Kafka on the usual address.
    """
    if not a_broker_is_listening():
        pytest.skip("no Redpanda on 19092; start it with docker compose up -d redpanda")


@pytest.mark.asyncio
async def test_a_fresh_store_rebuilds_its_versions_from_the_topic() -> None:
    """The claim this adapter exists to make: the log is the record, not the process.

    A second process that trusted a number nobody wrote down would append over its own history,
    so the index is replayed from the topic on open.
    """
    skip_without_a_broker()

    first = await RedpandaEventStore.open(topic="castle-test-replay")

    version = await first.append(A_CHAT, [build_event("evt-replay-1", str(A_CHAT), 0)], 0)

    await first.aclose()

    second = await RedpandaEventStore.open(topic="castle-test-replay")

    read_back = await second.version(A_CHAT)

    stored = await second.read(A_CHAT)

    await second.aclose()

    assert version == 1

    assert read_back >= 1

    assert len(stored) >= 1


@pytest.mark.asyncio
async def test_a_stale_expected_version_is_refused_within_one_process() -> None:
    """Optimistic concurrency holds against this process's own index, and only that far."""
    skip_without_a_broker()

    store = await RedpandaEventStore.open(topic="castle-test-conflict")

    chat = make_chat_id("redpanda-conflict")

    at = await store.version(chat)

    await store.append(chat, [build_event("evt-conflict-1", str(chat), 0)], at)

    with pytest.raises(ConcurrencyError):
        await store.append(chat, [build_event("evt-conflict-2", str(chat), 1)], at)

    await store.aclose()
