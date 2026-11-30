"""The settings one process runs under, read from the environment with a ``CASTLE_`` prefix.

Everything here has a default that works, because the demo has to start with no environment set at
all: ``mode`` is ``fake``, so a run needs no API key and no network, and the store is in memory, so
it needs no file. Pointing it at a real provider is two variables.

The four tunable groups the actor already has — the outbox's, intake's, the classifier's and the
worker's — are held as their own objects rather than flattened into prefixed scalars, so there is
one definition of each and this module cannot drift from it. They are built by factories rather than
shared as class defaults: ``WorkerConfig.budgets`` is a read-only mapping, which pydantic cannot
deep-copy, and a shared default would hand every process the same object anyway.
"""

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from chatagent.domain.policy import OutboxConfig
from chatagent.intake.classifier import ClassifierConfig
from chatagent.intake.rules import IntakeConfig
from chatagent.workers.worker import WorkerConfig

__all__ = ["DEFAULT_FAKE_SPEED", "GatewayKind", "Settings"]

RunMode = Literal["fake", "real"]

StoreKind = Literal["memory", "sqlite"]

GatewayKind = Literal["memory", "web"]

DEFAULT_FAKE_SPEED = 0.1
"""What a fake worker's durations are multiplied by, so a deep answer takes 18 s rather than 300."""

DEFAULT_SQLITE_PATH = "castle.sqlite"


class Settings(BaseSettings):
    """One process's configuration, with a default for every field."""

    model_config = SettingsConfigDict(
        env_prefix="CASTLE_",
        frozen=True,
        extra="forbid",
        populate_by_name=True,
        env_file=".env",
        env_file_encoding="utf-8",
    )
    """How a run is configured: the environment, and a `.env` beside the repository.

    `env_file` is what makes the README's quick start true. It told a reader to put their keys in
    `.env`, nothing read that file, and real mode refused to start with the keys sitting right
    there -- the one instruction a reader follows first.

    `extra` stays `forbid`, which  holds every model in the package to. The
    cost is that a `.env` carrying a variable this program does not know refuses to start, and
    the known-limits note records it: a person's `.env` is their own file and may hold anything.
    """

    mode: RunMode = "fake"

    store: StoreKind = "memory"

    gateway: GatewayKind = "memory"

    sqlite_path: str = Field(default=DEFAULT_SQLITE_PATH, min_length=1)

    fake_speed: float = Field(default=DEFAULT_FAKE_SPEED, gt=0.0)

    api_key: str = Field(
        default="", validation_alias=AliasChoices("CASTLE_API_KEY", "ANTHROPIC_API_KEY")
    )
    """The Anthropic key, read from `ANTHROPIC_API_KEY` as well as the prefixed name.

    Found by trying to start real mode from a `.env` that followed the README: the README says to
    set `ANTHROPIC_API_KEY`, every other setting takes the `CASTLE_` prefix, and this one read only
    the prefixed name -- so a key that was present was ignored and real mode refused to start. The
    same fix `massive_api_key` already carried.
    """

    massive_api_key: str = Field(
        default="", validation_alias=AliasChoices("CASTLE_MASSIVE_API_KEY", "MASSIVE_API_KEY")
    )
    """The Massive key, read from `MASSIVE_API_KEY` as well as the prefixed name.

    The service's own variable is what a reader will already have exported, and insisting on
    `CASTLE_MASSIVE_API_KEY` would mean a key present in the environment silently not being used,
    which reads as "the market data is wrong" rather than as "the key was not found".
    """

    outbox: OutboxConfig = Field(default_factory=OutboxConfig)

    intake: IntakeConfig = Field(default_factory=IntakeConfig)

    classifier: ClassifierConfig = Field(default_factory=ClassifierConfig)

    worker: WorkerConfig = Field(default_factory=WorkerConfig)
