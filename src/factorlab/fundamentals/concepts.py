"""Logical fundamental fields and the XBRL tags that can report them.

Tags are listed in priority order. Companies switch tags over time, so the
point-in-time logic picks whichever listed tag has the most recent period, and
uses this order only to break ties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["flow", "stock", "period_average"]


@dataclass(frozen=True)
class Field:
    name: str
    # flow -> TTM sum; stock -> balance at an instant;
    # period_average -> most recent single-period value (e.g. weighted-average shares)
    kind: Kind
    unit: str
    tags: tuple[tuple[str, str], ...]  # (taxonomy, concept)


def _gaap(*concepts: str) -> tuple[tuple[str, str], ...]:
    return tuple(("us-gaap", c) for c in concepts)


FIELDS: dict[str, Field] = {
    f.name: f
    for f in [
        Field(
            "revenue",
            "flow",
            "USD",
            _gaap(
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
                "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax",
            ),
        ),
        Field("operating_income", "flow", "USD", _gaap("OperatingIncomeLoss")),
        Field(
            "net_income",
            "flow",
            "USD",
            _gaap("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"),
        ),
        Field(
            "operating_cash_flow",
            "flow",
            "USD",
            _gaap(
                "NetCashProvidedByUsedInOperatingActivities",
                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
            ),
        ),
        Field(
            "capex",
            "flow",
            "USD",
            _gaap("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
        ),
        Field("total_assets", "stock", "USD", _gaap("Assets")),
        Field("current_liabilities", "stock", "USD", _gaap("LiabilitiesCurrent")),
        Field("total_liabilities", "stock", "USD", _gaap("Liabilities")),
        Field(
            "equity",
            "stock",
            "USD",
            _gaap(
                "StockholdersEquity",
                "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            ),
        ),
        Field(
            "cash",
            "stock",
            "USD",
            _gaap(
                "CashAndCashEquivalentsAtCarryingValue",
                "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
            ),
        ),
        Field("long_term_debt", "stock", "USD", _gaap("LongTermDebt", "LongTermDebtNoncurrent")),
        Field(
            "shares_outstanding",
            "stock",
            "shares",
            (("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")),
        ),
        # Reported without per-class dimensions, so it covers multi-class companies
        # (e.g. Meta) that have no undimensioned shares-outstanding figure.
        Field(
            "diluted_shares_avg",
            "period_average",
            "shares",
            _gaap("WeightedAverageNumberOfDilutedSharesOutstanding"),
        ),
    ]
}


def all_tags() -> set[tuple[str, str]]:
    return {tag for f in FIELDS.values() for tag in f.tags}
