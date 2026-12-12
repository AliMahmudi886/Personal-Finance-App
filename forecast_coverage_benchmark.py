import argparse
import csv
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import median

from erim_coverage_data import read_erim_weekly_spending
from forecast import (
    HORIZON,
    MAX_TEST_MONTHS,
    MIN_BACKTEST_HISTORY,
    MIN_HISTORY,
    historical_error_radius,
    month_index,
    select_method,
)
from m5_coverage_data import read_m5_monthly_sales
from real_forecast_benchmark import (
    account_partition,
    contiguous_runs,
    read_complete_journey,
    read_monthly_debits,
    read_online_retail,
)


def read_moneyvis(path):
    # The published file represents one retail bank account. Treat these
    # payment types as an expense proxy and avoid transaction descriptions.
    monthly = defaultdict(Decimal)
    dates = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            month = month_index(datetime.strptime(row["Transaction Date"], "%d/%m/%Y"))
            dates.add(month)
            if row["Transaction Type"] in {"BP", "DD", "DEB", "FEE"}:
                debit = row["Debit Amount"].strip()
                if debit:
                    monthly[month] += Decimal(debit)
    return {
        "moneyvis": {
            month: amount
            for month, amount in monthly.items()
            if min(dates) < month < max(dates)
        }
    }, len(dates)


def evaluate(monthly, *, berka_test_only=True, observe=None):
    tested = accounts = 0
    results = {
        name: [0, 0, 0, 0, 0]
        for name in (
            "Current",
            "Eighth step",
            "Shifted eighth step",
            "Relative error",
            "Blended radius",
            "Adaptive",
            "Capped adaptive",
            "Quarter step",
            "Midpoint",
            "Adjusted rank",
        )
    }
    for account, months in monthly.items():
        if berka_test_only and account_partition(account) != "test":
            continue
        account_tested = 0
        calendar = iter(sorted(months)) if observe is not None else None
        for run in contiguous_runs(months):
            run_months = [next(calendar) for _ in run] if calendar is not None else None
            errors = {}
            relative_errors = {}
            adaptive_misses = {}
            capped_misses = {}
            capped_ticks = 5
            # Start at a quarter step. Each settled miss adds 4/40 and
            # each hit subtracts 1/40, targeting a 20% miss rate.
            adaptive_ticks = 10
            for target in range(MIN_BACKTEST_HISTORY + HORIZON - 1, len(run)):
                cutoff = target - HORIZON + 1
                _, estimate = select_method(run[:cutoff])
                scale = max(
                    abs(estimate), median(map(abs, run[cutoff - 3 : cutoff])) / 2
                )
                settled_indices = range(
                    max(MIN_BACKTEST_HISTORY + HORIZON - 1, cutoff - MAX_TEST_MONTHS),
                    cutoff,
                )
                settled = [errors[index] for index in settled_indices]
                eligible = [abs(error) for error in settled]
                radius = (
                    historical_error_radius(eligible) if cutoff >= MIN_HISTORY else None
                )
                if radius is not None:
                    tested += 1
                    account_tested += 1
                    ordered = sorted(eligible)
                    adjusted_rank = (4 * (len(ordered) + 1) + 4) // 5
                    adjusted_radius = ordered[adjusted_rank - 1]
                    if cutoff - 1 in adaptive_misses:
                        change = 4 if adaptive_misses[cutoff - 1] else -1
                        adaptive_ticks = min(20, max(0, adaptive_ticks + change))
                    adaptive_radius = (
                        radius + (adjusted_radius - radius) * adaptive_ticks / 40
                    )
                    adaptive_misses[target] = (
                        abs(run[target] - estimate) > adaptive_radius
                    )
                    if cutoff - 1 in capped_misses:
                        change = 4 if capped_misses[cutoff - 1] else -1
                        capped_ticks = min(10, max(0, capped_ticks + change))
                    capped_radius = (
                        radius + (adjusted_radius - radius) * capped_ticks / 40
                    )
                    capped_misses[target] = abs(run[target] - estimate) > capped_radius
                    eighth_radius = radius + (adjusted_radius - radius) / 8
                    center_shift = median(settled) / 4
                    relative_radius = historical_error_radius(
                        [
                            relative_errors[index]
                            for index in settled_indices
                            if index in relative_errors
                        ]
                    )
                    scaled_radius = (
                        radius
                        if relative_radius is None or not scale
                        else scale * relative_radius
                    )
                    blended_radius = eighth_radius + (scaled_radius - eighth_radius) / 8
                    for name, width_radius in (
                        ("Current", radius),
                        ("Eighth step", eighth_radius),
                        ("Shifted eighth step", eighth_radius),
                        ("Relative error", scaled_radius),
                        ("Blended radius", blended_radius),
                        ("Adaptive", adaptive_radius),
                        ("Capped adaptive", capped_radius),
                        ("Quarter step", radius + (adjusted_radius - radius) / 4),
                        ("Midpoint", (radius + adjusted_radius) / 2),
                        ("Adjusted rank", adjusted_radius),
                    ):
                        center = (
                            estimate + center_shift
                            if name == "Shifted eighth step"
                            else estimate
                        )
                        lower, upper = center - width_radius, center + width_radius
                        actual = run[target]
                        result = results[name]
                        result[0] += lower <= actual <= upper
                        result[1] += actual < lower
                        result[2] += actual > upper
                        result[3] += 2 * width_radius
                        width = 2 * width_radius
                        score = width + 10 * max(lower - actual, actual - upper, 0)
                        result[4] += score
                        if observe is not None:
                            observe(
                                run_months[target],
                                name,
                                lower <= actual <= upper,
                                width,
                                score,
                            )
                errors[target] = run[target] - estimate
                if scale:
                    relative_errors[target] = abs(errors[target]) / scale
        accounts += account_tested > 0
    return accounts, tested, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backtest expense range coverage on public transaction histories"
    )
    parser.add_argument("transactions", type=Path)
    parser.add_argument(
        "--dataset",
        choices=(
            "berka",
            "complete-journey",
            "online-retail-ii",
            "m5",
            "moneyvis",
            "erim",
        ),
        default="berka",
    )
    args = parser.parse_args()
    berka = args.dataset == "berka"
    reader = {
        "berka": read_monthly_debits,
        "complete-journey": read_complete_journey,
        "online-retail-ii": read_online_retail,
        "m5": read_m5_monthly_sales,
        "moneyvis": read_moneyvis,
        "erim": read_erim_weekly_spending,
    }[args.dataset]
    monthly, _ = reader(args.transactions)
    accounts, tested, results = evaluate(monthly, berka_test_only=berka)
    if not tested:
        parser.error("No eligible account-months")
    print(f"{args.dataset}: {accounts} series; {tested} tested periods")
    for name, (covered, below, above, width, score) in results.items():
        print(
            f"{name}: inside {covered} ({covered / tested:.2%}); below {below}; above {above}"
        )
        print(
            f"Mean width: {width / tested:.2f}; mean interval score: {score / tested:.2f}"
        )
