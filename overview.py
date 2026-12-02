from calendar import monthrange
from collections import defaultdict
from contextlib import closing
from datetime import date
from decimal import Context, Decimal, localcontext

from models import LEDGER_SUM_PRECISION, LedgerAmounts, create_connection


def financial_overview(user_id, start, end):
    """Summarize the selected ledger window without changing stored amounts."""
    with localcontext(Context(prec=LEDGER_SUM_PRECISION)):
        range_start, range_end = date.fromisoformat(start), date.fromisoformat(end)
        totals = [Decimal(0), Decimal(0)]
        months = defaultdict(lambda: [Decimal(0), Decimal(0)])
        recent = []
        categories = defaultdict(Decimal)
        with closing(create_connection()) as db:
            money = LedgerAmounts(db)
            rows = db.execute(
                f"""
                SELECT date, {money.column()}, source AS label, 0 AS kind, id FROM income
                WHERE user_id = ? AND date BETWEEN ? AND ?
                UNION ALL
                SELECT date, {money.column()}, category, 1, id FROM expenses
                WHERE user_id = ? AND date BETWEEN ? AND ?
                ORDER BY date DESC, id DESC, kind
                """,
                (user_id, start, end, user_id, start, end),
            )
            for entered_date, raw_amount, label, kind, _ in money.rows(rows, 1):
                month = date.fromisoformat(entered_date).replace(day=1)
                amount = Decimal(str(raw_amount))
                if not amount.is_finite():
                    raise ValueError("Unusable ledger amount")
                totals[kind] += amount
                months[month][kind] += amount
                if kind:
                    categories[label] += amount
                if len(recent) < 7:
                    recent.append((entered_date, label, kind, amount))

        scale = max(
            (abs(amount) for pair in months.values() for amount in pair), default=0
        )
        trend = [
            (
                month.isoformat()[:7],
                max(range_start, month),
                min(
                    range_end, month.replace(day=monthrange(month.year, month.month)[1])
                ),
                [
                    (amount, float(abs(amount) / scale * 100) if scale else 0)
                    for amount in amounts
                ],
            )
            for month, amounts in sorted(months.items())
        ]
        category_rows = sorted(
            categories.items(), key=lambda item: (-abs(item[1]), item[0])
        )[:10]
        category_scale = abs(category_rows[0][1]) if category_rows else 0
        return {
            "income": totals[0],
            "expenses": totals[1],
            "cash_flow": totals[0] - totals[1],
            "trend": trend,
            "recent": recent,
            "categories": category_rows,
            "category_widths": {
                label: float(abs(amount) / category_scale * 100)
                if category_scale
                else 0
                for label, amount in category_rows
            },
            "category_count": len(categories),
        }
