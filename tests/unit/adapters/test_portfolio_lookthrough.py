"""Part 11.2: the three demo portfolios, and the ETF look-through that finds NVDA inside them.

A member who holds QQQ holds NVDA whether they know it or not, and the only way to answer "how
much NVDA am I exposed to?" is to read the fund's constituents. These tests hold the fixtures to
making that question answerable for all three members, and hold the look-through to finding NVDA
in **both** modes, so the demo tells the same story with or without a key.
"""

import os
from datetime import UTC, datetime

import pytest

from chatagent.adapters.clock_real import RealClock
from chatagent.adapters.market_fake import FAKE_PORTFOLIO_USER_IDS, FakeMarket, FakePortfolios
from chatagent.adapters.market_massive import MassiveMarket
from chatagent.app.config import Settings
from chatagent.app.wiring import build_market
from chatagent.domain.ids import make_user_id
from chatagent.ports.market_data import MarketData

AS_OF = datetime(2026, 1, 5, tzinfo=UTC)

EVERY_MEMBER = ("alice", "bob", "carol")

THE_ETFS = ("QQQ", "SPY")

MASSIVE_KEY_VARIABLE = "MASSIVE_API_KEY"


async def exposure_to(market: MarketData, holdings: tuple[tuple[str, float], ...]) -> float:
    """Return the share of a portfolio that one name accounts for, through its funds.

    Args:
        market: Where the constituents come from.
        holdings: Each ticker and the weight it carries in the portfolio.

    Returns:
        The weight of NVDA, direct and looked through.
    """
    total = 0.0

    for one_ticker, one_weight in holdings:
        if one_ticker == "NVDA":
            total = total + one_weight

            continue

        if one_ticker not in THE_ETFS:
            continue

        constituents = await market.get_etf_holdings(one_ticker, AS_OF)

        for one_constituent in constituents:
            if one_constituent.ticker == "NVDA":
                total = total + (one_weight * one_constituent.weight)

    return total


def test_all_three_members_have_a_portfolio() -> None:
    """The demo names three people, so all three have to be answerable."""
    names: list[str] = []

    for one_id in FAKE_PORTFOLIO_USER_IDS:
        names.append(str(one_id))

    assert sorted(names) == sorted(EVERY_MEMBER)


@pytest.mark.asyncio
@pytest.mark.parametrize("member", EVERY_MEMBER)
async def test_every_member_holds_an_index_fund(member: str) -> None:
    """Each portfolio has to carry QQQ or SPY, or its look-through answers nothing.

    Carol held neither until part 11.2: her portfolio was three single names, so asking her about
    indirect exposure had no answer to give and the demo's most interesting question could only
    be asked of two of the three members.
    """
    portfolios = FakePortfolios()

    positions = await portfolios.get_portfolio(make_user_id(member))

    held: list[str] = []

    for one_position in positions:
        held.append(one_position.ticker)

    found_a_fund = False

    for one_etf in THE_ETFS:
        if one_etf in held:
            found_a_fund = True

    assert found_a_fund, f"{member} holds no index fund, so a look-through answers nothing: {held}"


@pytest.mark.asyncio
@pytest.mark.parametrize("member", EVERY_MEMBER)
async def test_every_member_has_some_nvda_exposure(member: str) -> None:
    """Direct or indirect, each member has a stake in the name the demo asks about."""
    portfolios = FakePortfolios()

    positions = await portfolios.get_portfolio(make_user_id(member))

    weighted: list[tuple[str, float]] = []

    for one_position in positions:
        weighted.append((one_position.ticker, 1.0))

    exposure = await exposure_to(FakeMarket(), tuple(weighted))

    assert exposure > 0.0


@pytest.mark.asyncio
async def test_the_fixture_look_through_finds_nvda_inside_qqq() -> None:
    """The offline half of the claim, which every scenario and golden depends on."""
    constituents = await FakeMarket().get_etf_holdings("QQQ", AS_OF)

    names: list[str] = []

    for one_constituent in constituents:
        names.append(one_constituent.ticker)

    assert "NVDA" in names


@pytest.mark.asyncio
async def test_a_member_holding_only_a_fund_still_has_exposure() -> None:
    """The look-through is the whole point: a fund-only holder is not a zero.

    Reported as nothing, a fund-only portfolio would have the worker tell somebody they hold no
    NVDA while they hold a great deal of it.
    """
    exposure = await exposure_to(FakeMarket(), (("QQQ", 1.0),))

    assert exposure > 0.0


def test_the_market_is_massive_when_its_key_is_present_and_the_fixture_otherwise() -> None:
    """One line chooses the source, so there is one place to look when a number surprises.

    No call is made here: the key is never used because nothing asks the client for anything.
    """
    clock = RealClock()

    with_key = Settings(mode="fake", store="memory", massive_api_key="a-key")

    without_key = Settings(mode="fake", store="memory", massive_api_key="")

    chosen_live = build_market(with_key, clock)

    chosen_fixture = build_market(without_key, clock)

    assert isinstance(chosen_live, MassiveMarket)

    assert isinstance(chosen_fixture, FakeMarket)


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_the_massive_look_through_also_finds_nvda_inside_qqq() -> None:
    """The live half of the same claim, so the demo tells one story in both modes.

    The fixture says NVDA is 9.5% of QQQ and the live answer was 9.07% when this was written. The
    test asserts the name is there and the weight is a believable share rather than pinning a
    figure that moves every day.
    """
    key = os.environ.get(MASSIVE_KEY_VARIABLE, "")

    if key.strip() == "":
        pytest.skip(f"{MASSIVE_KEY_VARIABLE} is not set")

    market = MassiveMarket(key, RealClock())

    constituents = await market.get_etf_holdings("QQQ", AS_OF)

    await market.aclose()

    weight_of_nvda = 0.0

    for one_constituent in constituents:
        if one_constituent.ticker == "NVDA":
            weight_of_nvda = one_constituent.weight

    assert weight_of_nvda > 0.01

    assert weight_of_nvda < 0.5
