import argparse
from pathlib import Path

from forecast import (
    HORIZON,
    MAX_TEST_MONTHS,
    MIN_BACKTEST_HISTORY,
    MIN_HISTORY,
    historical_error_radius,
    select_method,
)
from real_forecast_benchmark import (
    account_partition,
    contiguous_runs,
    read_monthly_debits,
)


def evaluate(monthly):
    tested = covered = below = above = accounts = 0
    for account, months in monthly.items():
        if account_partition(account) != "test":
            continue
        account_tested = 0
        for run in contiguous_runs(months):
            errors = {}
            for target in range(MIN_BACKTEST_HISTORY + HORIZON - 1, len(run)):
                cutoff = target - HORIZON + 1
                _, estimate = select_method(run[:cutoff])
                eligible = [
                    errors[index]
                    for index in range(
                        max(
                            MIN_BACKTEST_HISTORY + HORIZON - 1, cutoff - MAX_TEST_MONTHS
                        ),
                        cutoff,
                    )
                ]
                radius = (
                    historical_error_radius(eligible) if cutoff >= MIN_HISTORY else None
                )
                if radius is not None:
                    tested += 1
                    account_tested += 1
                    below += run[target] < estimate - radius
                    above += run[target] > estimate + radius
                    covered += abs(run[target] - estimate) <= radius
                errors[target] = abs(run[target] - estimate)
        accounts += account_tested > 0
    return accounts, tested, covered, below, above


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Backtest expense range coverage on Berka test accounts"
    )
    parser.add_argument("transactions", type=Path)
    args = parser.parse_args()
    monthly, _ = read_monthly_debits(args.transactions)
    accounts, tested, covered, below, above = evaluate(monthly)
    if not tested:
        parser.error("No eligible account-months")
    print(f"Accounts: {accounts}; account-months: {tested}")
    print(f"Inside: {covered} ({covered / tested:.2%}); below: {below}; above: {above}")
