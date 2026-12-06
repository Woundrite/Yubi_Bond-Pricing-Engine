"""Generate deterministic QuantLib 1.44 bond-pricing golden cases.

Run from the repository root after `python -m pip install QuantLib==1.44`:
    python scripts/gen_golden.py
"""

import csv
import datetime as dt
import random
from pathlib import Path

import QuantLib as ql

SEED = 20261204
CASE_COUNT = 500
OUTPUT = Path("tests/golden/quantlib_golden.csv")
DAY_COUNTS = [
    "ACT/ACT_ICMA",
    "ACT/360",
    "ACT/365F",
    "ACT/ACT_ISDA",
    "30E/360",
    "30/360_US",
]
FREQUENCIES = [1, 2, 4, 12]


def add_months(date, months, eom):
    year = date.year + (date.month - 1 + months) // 12
    month = (date.month - 1 + months) % 12 + 1
    if eom:
        if month == 12:
            next_month = dt.date(year + 1, 1, 1)
        else:
            next_month = dt.date(year, month + 1, 1)
        return next_month - dt.timedelta(days=1)
    day = min(date.day, [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28,
                         31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
    return dt.date(year, month, day)


def ql_date(date):
    return ql.DateParser.parseISO(date.isoformat())


def make_schedule(issue, maturity, frequency, eom, first_coupon=None):
    args = [
        ql_date(issue),
        ql_date(maturity),
        ql.Period(frequency),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        eom,
    ]
    if first_coupon is not None:
        args.append(ql_date(first_coupon))
    return ql.Schedule(*args)


def python_dates(schedule):
    return [dt.date.fromisoformat(date.ISO()) for date in schedule]


def day_count(name, schedule):
    if name == "ACT/ACT_ICMA":
        return ql.ActualActual(ql.ActualActual.ISMA, schedule)
    if name == "ACT/360":
        return ql.Actual360()
    if name == "ACT/365F":
        return ql.Actual365Fixed()
    if name == "ACT/ACT_ISDA":
        return ql.ActualActual(ql.ActualActual.ISDA)
    if name == "30E/360":
        return ql.Thirty360(ql.Thirty360.EurobondBasis)
    if name == "30/360_US":
        return ql.Thirty360(ql.Thirty360.USA)
    raise ValueError(name)


def classify_stub(issue, first_coupon, frequency, eom):
    reference_start = add_months(first_coupon, -12 // frequency, eom)
    actual_days = (first_coupon - issue).days
    reference_days = (first_coupon - reference_start).days
    if actual_days < reference_days:
        return "short"
    if actual_days > reference_days:
        return "long"
    return "regular"


def draw_case(index, desired_stub):
    while True:
        issue = dt.date(2015, 1, 1) + dt.timedelta(days=random.randrange(4383))
        maturity = add_months(issue, 12 * random.randint(2, 30), False)
        maturity += dt.timedelta(days=random.randint(0, 400))
        frequency = random.choice(FREQUENCIES)
        convention = random.choice(DAY_COUNTS)
        eom = random.random() < 0.40
        coupon = random.uniform(0.005, 0.12)
        ytm = random.uniform(0.002, 0.15)

        automatic = make_schedule(issue, maturity, frequency, eom)
        dates = python_dates(automatic)
        if len(dates) < 3:
            continue
        first_coupon = None
        if desired_stub == "long":
            first_coupon = dates[2]
            schedule = make_schedule(issue, maturity, frequency, eom, first_coupon)
        elif desired_stub == "short":
            schedule = automatic
        else:
            schedule = automatic
        dates = python_dates(schedule)
        first_coupon = dates[1]
        stub = classify_stub(issue, first_coupon, frequency, eom)
        if desired_stub != "any" and stub != desired_stub:
            continue

        latest_settlement = maturity - dt.timedelta(days=40)
        if desired_stub == "any":
            settlement = issue + dt.timedelta(
                days=random.randint(1, (latest_settlement - issue).days)
            )
        else:
            # Forced stub cases must settle inside the first accrual interval.
            if (first_coupon - issue).days < 3:
                continue
            settlement = issue + dt.timedelta(
                days=random.randint(1, (first_coupon - issue).days - 1)
            )
        in_first_stub = settlement < first_coupon
        if desired_stub != "any" and not in_first_stub:
            continue
        return {
            "frequency": frequency,
            "day_count": convention,
            "issue_date": issue,
            "maturity_date": maturity,
            "settlement_date": settlement,
            "first_coupon_date": first_coupon,
            "stub_rule": "long_front" if stub == "long" else "short_front",
            "stub_type": stub,
            "settlement_in_first_stub": in_first_stub,
            "end_of_month": eom,
            "annual_coupon_rate": coupon,
            "yield": ytm,
            "schedule": schedule,
        }


def main():
    if ql.__version__ != "1.44":
        raise RuntimeError(f"QuantLib 1.44 required, found {ql.__version__}")
    random.seed(SEED)
    rows = []
    for index in range(CASE_COUNT):
        desired = "short" if index < 80 else "long" if index < 120 else "any"
        case = draw_case(index, desired)
        schedule = case.pop("schedule")
        dc = day_count(case["day_count"], schedule)
        bond = ql.FixedRateBond(
            0,
            100.0,
            schedule,
            [case["annual_coupon_rate"]],
            dc,
        )
        settlement = ql_date(case["settlement_date"])
        rate = ql.InterestRate(case["yield"], dc, ql.Compounded, case["frequency"])
        case["case_id"] = index
        case["ql_clean"] = ql.BondFunctions.cleanPrice(bond, rate, settlement)
        case["ql_accrued"] = ql.BondFunctions.accruedAmount(bond, settlement)
        case["ql_moddur"] = ql.BondFunctions.duration(
            bond, rate, ql.Duration.Modified, settlement
        )
        case["ql_convexity"] = ql.BondFunctions.convexity(bond, rate, settlement)
        rows.append(case)

    short_count = sum(
        row["stub_type"] == "short" and row["settlement_in_first_stub"] for row in rows
    )
    long_count = sum(
        row["stub_type"] == "long" and row["settlement_in_first_stub"] for row in rows
    )
    assert short_count >= 40, short_count
    assert long_count >= 20, long_count

    fields = [
        "case_id", "frequency", "day_count", "issue_date", "maturity_date",
        "settlement_date", "first_coupon_date", "stub_rule", "stub_type",
        "settlement_in_first_stub", "end_of_month", "annual_coupon_rate", "yield",
        "ql_clean", "ql_accrued", "ql_moddur", "ql_convexity",
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: format(value, ".17g") if isinstance(value, float)
                else str(value).lower() if isinstance(value, bool)
                else value
                for key, value in row.items()
            })
    print(f"wrote {len(rows)} cases to {OUTPUT}")
    print(f"first-stub settlements: short={short_count}, long={long_count}")


if __name__ == "__main__":
    main()
