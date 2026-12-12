import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from erim_coverage_data import read_erim_weekly_spending
from forecast_coverage_benchmark import evaluate
from real_forecast_benchmark import read_complete_journey, read_monthly_debits


def paired_differences(monthly, *, berka_test_only=False):
    rows = []
    for household, months in monthly.items():
        _, tested, metrics = evaluate(
            {household: months}, berka_test_only=berka_test_only
        )
        if tested:
            blend = metrics["Blended radius"]
            eighth = metrics["Eighth step"]
            rows.append(
                [
                    tested,
                    blend[0] - eighth[0],
                    float(blend[3] - eighth[3]),
                    float(blend[4] - eighth[4]),
                ]
            )
    if not rows:
        raise ValueError("No eligible household periods")
    return np.array(rows)


def calendar_differences(monthly, *, berka_test_only):
    periods = defaultdict(dict)

    def observe(month, method, covered, width, score):
        if method in {"Eighth step", "Blended radius"}:
            values = periods[month].setdefault(method, np.zeros(4))
            values += [1, covered, float(width), float(score)]

    series, _, _ = evaluate(monthly, berka_test_only=berka_test_only, observe=observe)
    if not periods:
        raise ValueError("No eligible calendar periods")
    first = min(periods)
    rows = np.zeros((max(periods) - first + 1, 4))
    for month, methods in periods.items():
        blend = methods["Blended radius"]
        eighth = methods["Eighth step"]
        rows[month - first] = [blend[0], *(blend[1:] - eighth[1:])]
    return series, rows


def calendar_totals(rows, block, rng):
    # Circular moving blocks give each calendar month equal sampling weight.
    count = len(rows)
    starts = rng.integers(count, size=(10000, (count + block - 1) // block))
    indices = (starts[:, :, None] + np.arange(block)) % count
    return rows[indices.reshape(10000, -1)[:, :count]].sum(axis=1)


def main():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap for the interval blend"
    )
    parser.add_argument("dataset", choices=("erim", "complete-journey", "berka"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--calendar-block", type=int, nargs="+", metavar="MONTHS")
    args = parser.parse_args()
    reader = {
        "erim": read_erim_weekly_spending,
        "complete-journey": read_complete_journey,
        "berka": read_monthly_debits,
    }[args.dataset]
    monthly, _ = reader(args.archive)
    berka = args.dataset == "berka"
    rng = np.random.default_rng(2026)
    if args.calendar_block:
        series, rows = calendar_differences(monthly, berka_test_only=berka)
        if any(not 1 <= block < len(rows) for block in args.calendar_block):
            parser.error(
                "Block length must be positive and shorter than the calendar span"
            )
        print(
            f"{series} eligible series, {int(rows[:, 0].sum())} periods, "
            f"{len(rows)} calendar months"
        )
        for block in args.calendar_block:
            print(f"{block}-month calendar blocks")
            print_bounds(rows, calendar_totals(rows, block, rng))
        return
    rows = paired_differences(monthly, berka_test_only=berka)
    count = len(rows)
    totals = np.concatenate(
        [rows[rng.integers(count, size=(500, count))].sum(axis=1) for _ in range(20)]
    )
    print(f"{count} eligible series, {int(rows[:, 0].sum())} periods")
    print_bounds(rows, totals)


def print_bounds(rows, totals):
    multipliers = np.array([100, 1, 1])
    totals = totals[totals[:, 0] > 0]
    draws = totals[:, 1:] / totals[:, :1] * multipliers
    estimates = rows[:, 1:].sum(axis=0) / rows[:, 0].sum() * multipliers
    bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    for name, estimate, low, high in zip(
        ("Coverage (percentage points)", "Width", "Interval score"),
        estimates,
        bounds[0],
        bounds[1],
        strict=True,
    ):
        print(f"{name}: {estimate:+.3f} [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
