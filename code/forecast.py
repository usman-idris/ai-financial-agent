"""
forecast.py

Turns a user's list of CashFlow objects (from recurring_events.py) into
a balance trajectory, and answers the two core safety questions from
the spec:

  - amount_safe_to_pay: the most payable TODAY without ever breaching
    minimum_balance_to_keep over the 90-day forecast.
  - earliest_date_for_full_payment: the earliest date the FULL amount
    could be paid as a single lump sum and still stay safe for the
    rest of the forecast window.

Key insight: a lump-sum payment on day d shifts the balance trajectory
downward by that amount for every date >= d, and doesn't affect dates
before d at all. So both questions reduce to: "what's the lowest the
balance ever gets, from some starting point onward?" -- a suffix
minimum over the trajectory. No trial-and-error / search needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

from recurring_events import CashFlow, build_user_cash_flows, build_amount_overrides_from_messages

FORECAST_HORIZON_DAYS = 90


@dataclass
class BalancePoint:
    date: date
    balance: float  # balance immediately after this date's flows are applied


def simulate_balance(
    flows: list[CashFlow], start_balance: float, start_date: date, end_date: date
) -> list[BalancePoint]:
    """
    Walks the flows in chronological order and returns the running
    balance at each flow's date, plus an initial point at start_date
    (before any of that day's flows, representing "balance as given").
    """
    points = [BalancePoint(date=start_date, balance=start_balance)]
    balance = start_balance
    for f in sorted(flows, key=lambda f: f.date):
        if f.date < start_date or f.date > end_date:
            continue
        balance += f.amount
        points.append(BalancePoint(date=f.date, balance=balance))
    return points


def _suffix_min(points: list[BalancePoint], from_date: date) -> Optional[float]:
    """Lowest balance among all points with date >= from_date. None if no such points."""
    relevant = [p.balance for p in points if p.date >= from_date]
    return min(relevant) if relevant else None


def amount_safe_to_pay(
    points: list[BalancePoint], min_balance_to_keep: float, requested_amount: float
) -> float:
    """
    Max amount payable on points[0].date without ever breaching
    min_balance_to_keep across the whole forecast, capped at
    [0, requested_amount].
    """
    start_date = points[0].date
    lowest = _suffix_min(points, start_date)
    if lowest is None:
        return 0.0
    safe = lowest - min_balance_to_keep
    return round(max(0.0, min(safe, requested_amount)), 2)


def earliest_date_for_full_payment(
    points: list[BalancePoint], min_balance_to_keep: float, requested_amount: float
) -> Optional[date]:
    """
    Earliest date d such that paying the FULL requested_amount on d
    (as one lump sum) keeps the balance >= min_balance_to_keep for
    every date >= d in the forecast. Returns None if never safe within
    the forecast horizon.
    """
    candidate_dates = sorted({p.date for p in points})
    for d in candidate_dates:
        lowest_from_d = _suffix_min(points, d)
        if lowest_from_d is None:
            continue
        if lowest_from_d - requested_amount >= min_balance_to_keep:
            return d
    return None


def build_forecast(
    events_df,
    user_id: str,
    start_balance: float,
    min_balance_to_keep: float,
    request_date: date,
    requested_amount: float,
    amount_overrides: Optional[dict] = None,
) -> dict:
    """
    Convenience wrapper: builds cash flows, simulates the balance, and
    returns everything decision_engine.py needs for one request.

    amount_overrides: optional {category: (new_amount, effective_date)}
    dict, typically produced by
    recurring_events.build_amount_overrides_from_messages(), applying
    any salary/expense change learned from the user's messages.
    """
    horizon_end = request_date + timedelta(days=FORECAST_HORIZON_DAYS)
    flows = build_user_cash_flows(events_df, user_id, horizon_end, amount_overrides)
    points = simulate_balance(flows, start_balance, request_date, horizon_end)

    return {
        "points": points,
        "amount_safe_to_pay": amount_safe_to_pay(points, min_balance_to_keep, requested_amount),
        "earliest_date_for_full_payment": earliest_date_for_full_payment(
            points, min_balance_to_keep, requested_amount
        ),
        "horizon_end": horizon_end,
    }


if __name__ == "__main__":
    from data_loader import load_all

    ds = load_all()
    profile = ds.profiles.loc["user_01"]
    request_date = date(2024, 3, 3)
    requested_amount = 25256

    result = build_forecast(
        ds.events,
        "user_01",
        start_balance=profile["current_available_balance"],
        min_balance_to_keep=profile["minimum_balance_to_keep"],
        request_date=request_date,
        requested_amount=requested_amount,
    )

    print("request_01 check (expected: amount_safe_to_pay=25256, earliest=2024-03-03)")
    print("amount_safe_to_pay:", result["amount_safe_to_pay"])
    print("earliest_date_for_full_payment:", result["earliest_date_for_full_payment"])

    print("\nLowest 5 balance points in the forecast:")
    sorted_points = sorted(result["points"], key=lambda p: p.balance)[:5]
    for p in sorted_points:
        print(f"  {p.date}  {p.balance:.2f}")

