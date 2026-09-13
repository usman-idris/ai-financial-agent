"""
recurring_events.py

Turns one user's raw financial_events rows into:
  1. a cleaned set of *actual* cash-flow events (respecting the
     cancelled / pending-credit filtering rules), and
  2. a set of *projected* future occurrences for recurring categories
     (rent, groceries, subscriptions, salary, etc.), generated from
     each category's historical cadence.

This module does NOT decide affordability. It only answers the
question: "what money is expected to move, and when, for this user?"
forecast.py will consume this to do the actual balance walk.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import pandas as pd
from dateutil.relativedelta import relativedelta

def resolve_blank_amounts(events_df: pd.DataFrame, images_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills in blank `amount` values by looking up the event's event_id in
    images_df's related_event_id column, then calling interpret_image()
    on the linked PNG. Requires GEMINI_API_KEY (imports llm_utils lazily
    so modules that don't need this can still import recurring_events
    without a key configured).

    Returns a new DataFrame -- does not mutate the input.
    """
    from llm_utils import interpret_image
    import os as _os

    df = events_df.copy()
    blank_mask = df["amount"].isna()
    if not blank_mask.any():
        return df

    image_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "dataset", "media", "images")

    for idx in df[blank_mask].index:
        event_id = df.at[idx, "event_id"]
        matching_images = images_df[images_df["related_event_id"] == event_id]
        if matching_images.empty:
            continue  # no image to resolve from -- leave as NaN, will be skipped downstream
        image_id = matching_images.iloc[0]["image_id"]
        image_path = _os.path.join(image_dir, f"{image_id}.png")
        result = interpret_image(image_id, image_path)
        df.at[idx, "amount"] = result["amount"]
        # Sanity: if the image's currency differs from the event's stated
        # currency, trust the image (it's the source of truth for this
        # amount) but flag it via the currency column so downstream
        # currency conversion still works correctly.
        if result.get("currency"):
            df.at[idx, "currency"] = result["currency"]

    return df


MIN_OCCURRENCES_TO_BE_RECURRING = 3
MONTHLY_INTERVAL_RANGE = (27, 32)  # median interval days that count as "monthly"


@dataclass
class CashFlow:
    date: date
    amount: float          # positive = income, negative = expense (already signed)
    category: str
    event_type: str
    flexibility: str       # fixed | reducible | stoppable | reducible_or_stoppable
    source: str             # "actual" or "projected"
    event_id: Optional[str] # None for projected occurrences
    minimum_allowed_amount: Optional[float] = None


def _signed_amount(row) -> float:
    amt = row["amount"]
    return amt if row["direction"] == "credit" else -amt


def clean_user_events(events_df: pd.DataFrame, user_id: str) -> pd.DataFrame:
    """
    Apply the filtering rules from the spec to one user's events:
      - drop cancelled
      - drop pending credits (income not yet real)
      - keep everything else (settled, scheduled, pending debits)
    Does NOT drop duplicates yet (kept separate/explicit, see dedupe()).
    """
    u = events_df[events_df["user_id"] == user_id].copy()
    u = u[u["status"] != "cancelled"]
    is_pending_credit = (u["status"] == "pending") & (u["direction"] == "credit")
    u = u[~is_pending_credit]
    return u


def dedupe_events(u: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse rows that look like repeated representations of the same
    real-world transaction: same category, direction, amount, and
    event_date. Keeps the first occurrence (arbitrary but deterministic
    since we sort first).
    """
    u = u.sort_values(["event_date", "event_id"])
    return u.drop_duplicates(
        subset=["category", "direction", "amount", "event_date"], keep="first"
    )


def actual_cash_flows(u: pd.DataFrame) -> list[CashFlow]:
    """Every real (non-projected) event as a signed CashFlow, dated on settlement_date."""
    flows = []
    for _, row in u.iterrows():
        if pd.isna(row["amount"]):
            # blank amounts must be resolved via image lookup BEFORE this
            # function is called (see llm_utils / image resolution step).
            continue
        settle = row["settlement_date"] or row["event_date"]
        flows.append(
            CashFlow(
                date=settle,
                amount=_signed_amount(row),
                category=row["category"],
                event_type=row["event_type"],
                flexibility=row["flexibility"],
                source="actual",
                event_id=row["event_id"],
                minimum_allowed_amount=row.get("minimum_allowed_amount"),
            )
        )
    return flows


def detect_recurring_categories(u: pd.DataFrame) -> pd.DataFrame:
    """
    For each category with >= MIN_OCCURRENCES_TO_BE_RECURRING historical
    settled/scheduled rows, compute:
      - median interval in days between occurrences
      - most recent amount (used as the projected amount)
      - flexibility (stable per user+category, take the most recent)
      - last known settlement_date (projection anchor)
      - event_type / direction
    Returns one row per recurring category.
    """
    history = u[u["status"].isin(["settled", "scheduled"])].copy()
    history["settlement_date"] = pd.to_datetime(history["settlement_date"])

    records = []
    for category, grp in history.groupby("category"):
        grp = grp.sort_values("settlement_date")

        # Recurring income (salary) IS projected forward using the same
        # cadence logic as expenses -- otherwise a 90-day forecast would
        # only ever see one paycheck, which is unrealistic and fails
        # basic sanity checks against the sample answers. "Count
        # confirmed salary only on its settlement date" is interpreted
        # as: never add a paycheck to the running balance before its
        # own settlement date (the day-by-day walk already guarantees
        # this) -- not as "never forecast more than one paycheck."
        # We still require >=2 occurrences for salary specifically
        # (looser than the general 3-occurrence rule) since income
        # cadence is usually obvious even from 2 payslips, and being
        # too conservative here breaks the 90-day forecast entirely.
        min_occurrences = 2 if category == "salary" else MIN_OCCURRENCES_TO_BE_RECURRING
        if len(grp) < min_occurrences:
            continue
        diffs = grp["settlement_date"].diff().dt.days.dropna()
        if diffs.empty:
            continue
        median_interval = diffs.median()
        is_monthly = MONTHLY_INTERVAL_RANGE[0] <= median_interval <= MONTHLY_INTERVAL_RANGE[1]
        last_row = grp.iloc[-1]
        records.append(
            {
                "category": category,
                "event_type": last_row["event_type"],
                "direction": last_row["direction"],
                "median_interval_days": median_interval,
                "is_monthly": is_monthly,
                "recent_amount": last_row["amount"],
                "flexibility": last_row["flexibility"],
                "last_known_date": last_row["settlement_date"].date(),
            }
        )
    return pd.DataFrame(records)


def project_future_occurrences(
    recurring_df: pd.DataFrame,
    horizon_end: date,
    amount_overrides: Optional[dict] = None,
) -> list[CashFlow]:
    """
    For each recurring category, generate synthetic future occurrences
    from just after last_known_date, at the median cadence, up to
    horizon_end (inclusive). These are clearly marked source="projected"
    and event_id=None so they're never mistaken for real events (and
    can never be targeted by spending_changes_needed, which must
    reference a real event_id).

    amount_overrides: optional dict of {category: (new_amount, effective_date)}
    derived from interpret_message() results (see llm_utils.py). Any
    projected occurrence on or after effective_date uses new_amount
    instead of the historically-derived recent_amount. Occurrences
    before effective_date keep using the old amount, since the change
    wasn't in effect yet.
    """
    amount_overrides = amount_overrides or {}
    flows = []
    for _, row in recurring_df.iterrows():
        base_amount = row["recent_amount"]
        override = amount_overrides.get(row["category"])

        # Monthly-cadence categories (rent, salary, subscriptions billed
        # once a month, etc.) are projected by calendar month, keeping
        # the same day-of-month as the last known occurrence. This
        # avoids drift from months having different lengths (28-31
        # days), which a fixed day-count step would accumulate.
        if row["is_monthly"]:
            next_date = row["last_known_date"] + relativedelta(months=1)
        else:
            interval = max(int(round(row["median_interval_days"])), 1)
            next_date = row["last_known_date"] + timedelta(days=interval)

        while next_date <= horizon_end:
            amount = base_amount
            if override is not None:
                new_amount, effective_date = override
                if next_date >= effective_date:
                    amount = new_amount
            signed = amount if row["direction"] == "credit" else -amount
            flows.append(
                CashFlow(
                    date=next_date,
                    amount=signed,
                    category=row["category"],
                    event_type=row["event_type"],
                    flexibility=row["flexibility"],
                    source="projected",
                    event_id=None,
                )
            )
            if row["is_monthly"]:
                next_date = next_date + relativedelta(months=1)
            else:
                next_date = next_date + timedelta(days=interval)
    return flows


def build_user_cash_flows(
    events_df: pd.DataFrame,
    user_id: str,
    horizon_end: date,
    amount_overrides: Optional[dict] = None,
) -> list[CashFlow]:
    """Full pipeline: clean -> dedupe -> actual flows -> recurring detection -> projection."""
    u = clean_user_events(events_df, user_id)
    u = dedupe_events(u)
    actual = actual_cash_flows(u)
    recurring = detect_recurring_categories(u)
    projected = project_future_occurrences(recurring, horizon_end, amount_overrides)
    all_flows = actual + projected
    all_flows.sort(key=lambda f: f.date)
    return all_flows


def build_amount_overrides_from_messages(messages_df: pd.DataFrame, user_id: str) -> dict:
    """
    Runs every message belonging to this user through interpret_message()
    and collects any "amount_change" facts into the override dict shape
    project_future_occurrences() expects: {category: (new_amount, effective_date)}.

    If a user has multiple amount_change messages for the same category,
    the one with the latest effective_date wins (most recent instruction).

    Import of llm_utils is done lazily inside this function so that
    modules/tests that don't need message interpretation (and don't have
    a GEMINI_API_KEY configured) can still import recurring_events freely.
    """
    from llm_utils import interpret_message
    from datetime import datetime as _dt

    user_messages = messages_df[messages_df["user_id"] == user_id]
    overrides: dict = {}
    for _, row in user_messages.iterrows():
        if pd.isna(row.get("message_text")):
            continue
        result = interpret_message(row["message_id"], row["message_text"])
        if result.get("change_type") != "amount_change":
            continue
        category = result.get("category")
        new_amount = result.get("new_amount")
        effective_date_str = result.get("effective_date")
        if not category or new_amount is None or not effective_date_str:
            continue
        effective_date = _dt.strptime(effective_date_str, "%Y-%m-%d").date()
        existing = overrides.get(category)
        if existing is None or effective_date >= existing[1]:
            overrides[category] = (new_amount, effective_date)
    return overrides


if __name__ == "__main__":
    from data_loader import load_all

    ds = load_all()
    horizon = date(2024, 3, 3) + timedelta(days=90)
    flows = build_user_cash_flows(ds.events, "user_01", horizon)

    print(f"Total cash flows for user_01 through {horizon}: {len(flows)}")
    future = [f for f in flows if f.date >= date(2024, 3, 3)]
    print(f"\nFlows on/after 2024-03-03 (the request date for request_01):")
    for f in future:
        print(f"  {f.date}  {f.amount:>10.2f}  {f.category:<20} {f.source:<9} {f.flexibility}")

