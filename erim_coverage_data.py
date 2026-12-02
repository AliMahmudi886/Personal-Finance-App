from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from zipfile import ZipFile

from forecast import month_index


def read_erim_weekly_spending(path):
    """Aggregate the ERIM Single-Source Catsup F6 household shopping file."""
    weekly = defaultdict(dict)
    week_month = {}
    rows = 0
    with ZipFile(path) as archive, archive.open("sscatsup_f6.dat") as source:
        for record in source:
            record = record.rstrip(b"\r\n")
            if len(record) != 28:
                raise ValueError("Unexpected ERIM F6 record length")
            household, week = record[:8], record[8:14]
            if week not in week_month:
                # The fourth day is the midpoint of the Sunday-start week.
                week_month[week] = month_index(
                    datetime.strptime(week.decode("ascii") + "3", "%Y%U%w")
                )
            if week in weekly[household]:
                raise ValueError("Duplicate ERIM household-week")
            weekly[household][week] = Decimal(record[16:25].decode("ascii"))
            rows += 1

    month_weeks = defaultdict(set)
    first, last = min(week_month.values()), max(week_month.values())
    for week, month in week_month.items():
        if first < month < last:
            month_weeks[month].add(week)
    monthly = {
        household: {
            month: sum(observations[week] for week in weeks)
            for month, weeks in month_weeks.items()
            if weeks.issubset(observations)
        }
        for household, observations in weekly.items()
    }
    return monthly, rows
