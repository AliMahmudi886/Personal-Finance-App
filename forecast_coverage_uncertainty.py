import argparse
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


def main():
    parser = argparse.ArgumentParser(
        description="Paired household bootstrap for the interval blend"
    )
    parser.add_argument("dataset", choices=("erim", "complete-journey", "berka"))
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    reader = {
        "erim": read_erim_weekly_spending,
        "complete-journey": read_complete_journey,
        "berka": read_monthly_debits,
    }[args.dataset]
    monthly, _ = reader(args.archive)
    rows = paired_differences(monthly, berka_test_only=args.dataset == "berka")
    rng = np.random.default_rng(2026)
    count = len(rows)
    totals = np.concatenate(
        [rows[rng.integers(count, size=(500, count))].sum(axis=1) for _ in range(20)]
    )
    multipliers = np.array([100, 1, 1])
    draws = totals[:, 1:] / totals[:, :1] * multipliers
    estimates = rows[:, 1:].sum(axis=0) / rows[:, 0].sum() * multipliers
    bounds = np.quantile(draws, (0.025, 0.975), axis=0)
    print(f"{count} eligible series, {int(rows[:, 0].sum())} periods")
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
