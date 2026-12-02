import csv
from calendar import monthrange
from collections import defaultdict
from datetime import date
from decimal import Decimal
from io import TextIOWrapper
from pathlib import PurePosixPath
from zipfile import ZipFile

from forecast import month_index


def read_m5_monthly_sales(path):
    """Estimate monthly retail sales value from units and weekly listed prices."""
    import numpy as np

    with ZipFile(path) as archive:
        members = {PurePosixPath(name).name: name for name in archive.namelist()}

        def read(name):
            return TextIOWrapper(
                archive.open(members[name]), encoding="utf-8-sig", newline=""
            )

        with read("calendar.csv") as source:
            dates = {
                row["d"]: (date.fromisoformat(row["date"]), row["wm_yr_wk"])
                for row in csv.DictReader(source)
            }
        weeks = {
            week: i
            for i, week in enumerate(dict.fromkeys(w for _, w in dates.values()))
        }
        with read("sales_train_evaluation.csv") as source:
            rows = csv.reader(source)
            header = next(rows)
            columns = [i for i, name in enumerate(header) if name.startswith("d_")]
            first, last = dates[header[columns[0]]][0], dates[header[columns[-1]]][0]
            complete = defaultdict(list)
            for column in columns:
                day, week = dates[header[column]]
                if (day.year, day.month) == (
                    first.year,
                    first.month,
                ) and first.day != 1:
                    continue
                if (day.year, day.month) == (
                    last.year,
                    last.month,
                ) and last.day != monthrange(last.year, last.month)[1]:
                    continue
                complete[month_index(day)].append((column, weeks[week]))

            series_index = {
                (row[header.index("store_id")], row[header.index("item_id")]): i
                for i, row in enumerate(rows)
            }
        prices = np.full((len(series_index), len(weeks)), -1, dtype=np.int32)
        with read("sell_prices.csv") as source:
            for row in csv.DictReader(source):
                prices[
                    series_index[row["store_id"], row["item_id"]],
                    weeks[row["wm_yr_wk"]],
                ] = int(Decimal(row["sell_price"]) * 100)
        days = [column for pairs in complete.values() for column, _ in pairs]
        week_ids = [week for pairs in complete.values() for _, week in pairs]
        starts = np.cumsum([0, *(len(pairs) for pairs in list(complete.values())[:-1])])
        totals = defaultdict(lambda: np.zeros(len(starts), dtype=np.int64))
        store_col, dept_col = header.index("store_id"), header.index("dept_id")
        with read("sales_train_evaluation.csv") as source:
            rows = csv.reader(source)
            next(rows)
            for i, row in enumerate(rows):
                units = np.fromiter(
                    (int(row[column]) for column in days), dtype=np.int64
                )
                listed = prices[i, week_ids]
                if np.any((units != 0) & (listed < 0)):
                    raise ValueError("Missing weekly price for positive sales")
                totals[row[store_col], row[dept_col]] += np.add.reduceat(
                    units * listed, starts
                )
    return {
        key: {
            month: Decimal(int(value)) / 100
            for month, value in zip(complete, amounts, strict=True)
        }
        for key, amounts in totals.items()
    }, len(series_index)
