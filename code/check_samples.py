"""
check_samples.py

Runs the current pipeline (data loading -> image resolution -> message
interpretation -> recurring event projection -> forecast) against every
row in dataset/sample_requests.csv, and compares amount_safe_to_pay and
earliest_date_for_full_payment against the known-correct answers.

This does NOT yet check affordability_status, recommended_payment_method,
payment_plan, spending_changes_needed, or decision_explanation -- those
depend on decision_engine.py, which we haven't built yet. This script
is purely to validate the forecasting core before building the decision
layer on top of it.

Run with: python3 check_samples.py
Requires GEMINI_API_KEY in .env (for message/image interpretation).
The first run will be slower and cost real tokens (one call per
message + one per image); every run after that is nearly free because
llm_utils.py caches results to code/cache/.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from data_loader import load_all
from recurring_events import resolve_blank_amounts, build_amount_overrides_from_messages
from forecast import build_forecast
from llm_utils import TRACKER


def parse_date(s):
    return datetime.strptime(str(s).strip(), "%Y-%m-%d").date()


def main():
    ds = load_all()
    samples_path = Path(__file__).resolve().parent.parent / "dataset" / "sample_requests.csv"
    samples = pd.read_csv(samples_path)

    print("Resolving blank-amount events via image extraction (cached after first run)...")
    events_resolved = resolve_blank_amounts(ds.events, ds.images)

    rows = []
    for _, sample in samples.iterrows():
        user_id = sample["user_id"]
        profile = ds.profiles.loc[user_id]
        request_date = parse_date(sample["request_date"])
        requested_amount = float(sample["requested_amount"])

        overrides = build_amount_overrides_from_messages(ds.messages, user_id)

        result = build_forecast(
            events_resolved,
            user_id,
            start_balance=profile["current_available_balance"],
            min_balance_to_keep=profile["minimum_balance_to_keep"],
            request_date=request_date,
            requested_amount=requested_amount,
            amount_overrides=overrides,
        )

        expected_amount = float(sample["amount_safe_to_pay"])
        our_amount = result["amount_safe_to_pay"]
        amount_diff_pct = (
            abs(our_amount - expected_amount) / expected_amount * 100
            if expected_amount != 0
            else (0 if our_amount == 0 else 100)
        )

        expected_date_str = str(sample["earliest_date_for_full_payment"]).strip()
        our_date = result["earliest_date_for_full_payment"]
        if expected_date_str and expected_date_str.lower() != "nan":
            expected_date = parse_date(expected_date_str)
            date_diff_days = (
                abs((our_date - expected_date).days) if our_date else None
            )
        else:
            expected_date = None
            date_diff_days = None

        rows.append(
            {
                "request_id": sample["request_id"],
                "user_id": user_id,
                "expected_amount": expected_amount,
                "our_amount": our_amount,
                "amount_diff_pct": round(amount_diff_pct, 2),
                "expected_date": expected_date,
                "our_date": our_date,
                "date_diff_days": date_diff_days,
            }
        )

    results = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 30)
    print("\n" + results.to_string(index=False))

    print("\n--- Summary ---")
    print(f"Mean amount_safe_to_pay error: {results['amount_diff_pct'].mean():.2f}%")
    print(f"Median amount_safe_to_pay error: {results['amount_diff_pct'].median():.2f}%")
    within_5pct = (results["amount_diff_pct"] <= 5).sum()
    print(f"Requests within 5% on amount_safe_to_pay: {within_5pct}/{len(results)}")

    date_diffs = results["date_diff_days"].dropna()
    if len(date_diffs):
        print(f"Mean earliest_date_for_full_payment error: {date_diffs.mean():.1f} days")
        exact_date = (date_diffs == 0).sum()
        print(f"Exact date matches: {exact_date}/{len(date_diffs)}")

    print("\n--- Token usage so far ---")
    print(TRACKER.summary())


if __name__ == "__main__":
    main()

