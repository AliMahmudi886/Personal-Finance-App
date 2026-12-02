"""Offline minor-unit migration rehearsal for disposable SQLite fixtures."""

import json
import os
import sqlite3
import tempfile
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from decimal import Context, Decimal, InvalidOperation, localcontext
from itertools import zip_longest
from pathlib import Path

AMOUNT_COLUMNS = {
    "expenses": ("amount",),
    "income": ("amount",),
    "goals": ("target_amount", "current_amount"),
    "recurring_expenses": ("amount",),
}
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


def _verify(connection):
    if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("SQLite integrity check failed")
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("SQLite foreign-key check failed")


def _copy_new(source, destination, transform=None):
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(destination)

    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".ledger-stage-"
    ) as folder:
        staged = Path(folder) / "snapshot.sqlite"
        with (
            closing(
                sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)
            ) as original,
            closing(sqlite3.connect(staged)) as copy,
        ):
            if transform is not None:
                # Pin the source snapshot used for both the copy and reconciliation.
                original.execute("BEGIN")
                original.execute("PRAGMA schema_version").fetchone()
            original.backup(copy)
            # Publish a standalone database even when the source uses WAL.
            if copy.execute("PRAGMA journal_mode = DELETE").fetchone() != ("delete",):
                raise ValueError("Could not finalize standalone SQLite snapshot")
            copy.execute("PRAGMA foreign_keys = ON")
            if transform is not None:
                with copy:
                    copy.execute("BEGIN IMMEDIATE")
                    transform(original, copy)
                    _verify(copy)
            else:
                _verify(copy)
        # A same-volume hard link publishes the complete file without replacing
        # a destination created by a competing process during verification.
        os.link(staged, destination)


def restore_backup(backup, destination):
    """Restore a verified SQLite snapshot into a fresh file."""
    _copy_new(backup, destination)


def to_minor_units(value, scale):
    amount = Decimal(str(value))
    if not amount.is_finite():
        raise ValueError("Non-finite amount")
    # Signed SQLite integers fit in 19 decimal digits. Use a fresh context so
    # callers cannot change monetary bounds or rounding checks.
    with localcontext(Context(prec=19)):
        if (
            not from_minor_units(INT64_MIN, scale)
            <= amount
            <= from_minor_units(INT64_MAX, scale)
        ):
            raise ValueError("Amount exceeds signed SQLite integer bounds")
        if amount != amount.quantize(Decimal(1).scaleb(-scale)):
            raise ValueError("Amount requires rounding")
        return int(amount.scaleb(scale))


def from_minor_units(value, scale):
    return Decimal(value).scaleb(-scale, context=Context(prec=19))


def _validate_scale(scale):
    if type(scale) is not int or not 0 <= scale <= 9:
        raise ValueError("Scale must be an integer between 0 and 9")


def inspect_backup(backup, *, scale):
    """Return counts and exact subtotals without exposing individual records."""
    _validate_scale(scale)
    source = Path(backup).resolve(strict=True)
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        _verify(db)
        return _inspect_amounts(db, scale)


def _inspect_amounts(connection, scale):
    report = {}
    for table, columns in AMOUNT_COLUMNS.items():
        for column in columns:
            accepted = total = 0
            rejected = Counter()
            for (value,) in connection.execute(f"SELECT {column} FROM {table}"):
                try:
                    units = to_minor_units(value, scale)
                except InvalidOperation:
                    rejected["Invalid amount"] += 1
                except ValueError as error:
                    rejected[str(error)] += 1
                else:
                    accepted += 1
                    total += units
            report[f"{table}.{column}"] = {
                "accepted": accepted,
                "rejected": dict(rejected),
                "accepted_total_minor": total,
            }
    return report


def _account_month_totals(db, scale, *, migrated):
    totals = defaultdict(lambda: (0, 0))
    date_columns = {
        "expenses": "date",
        "income": "date",
        "recurring_expenses": "next_due_date",
    }
    for table, columns in AMOUNT_COLUMNS.items():
        date_column = date_columns.get(table, "NULL")
        amount_columns = ", ".join(
            f"{column}_minor" if migrated else column for column in columns
        )
        rows = db.execute(
            f"SELECT id, user_id, {date_column}, {amount_columns} FROM {table}"
        )
        for row_id, user_id, raw_date, *values in rows:
            month = None
            if table in date_columns:
                try:
                    month = date.fromisoformat(raw_date).isoformat()[:7]
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{table}, row {row_id}: invalid ledger date"
                    ) from error
            for column, value in zip(columns, values, strict=True):
                try:
                    if migrated:
                        if type(value) is not int:
                            raise ValueError("Amount is not stored as an integer")
                        units = value
                    else:
                        units = to_minor_units(value, scale)
                except (InvalidOperation, ValueError) as error:
                    raise ValueError(
                        f"{table}.{column}, row {row_id}: {error}"
                    ) from error
                group = (table, column, user_id, month)
                count, total = totals[group]
                totals[group] = (count + 1, total + units)
    return totals


def reconcile_migration(backup, destination, *, scale):
    """Return differing groups as (before, after) pairs of (count, minor units)."""
    _validate_scale(scale)
    snapshots = []
    for path, migrated in ((backup, False), (destination, True)):
        source = Path(path).resolve(strict=True)
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            _verify(db)
            if migrated and db.execute(
                "SELECT scale FROM monetary_metadata WHERE id = 1"
            ).fetchone() != (scale,):
                raise ValueError("Migrated ledger scale does not match")
            snapshots.append(_account_month_totals(db, scale, migrated=migrated))
    before, after = snapshots
    return {
        group: (before.get(group), after.get(group))
        for group in before.keys() | after.keys()
        if before.get(group) != after.get(group)
    }


def _financial_records(db, table, *, migrated, scale):
    columns = AMOUNT_COLUMNS[table]
    amounts = ", ".join(f"{column}_minor" if migrated else column for column in columns)
    details = {
        "expenses": "category, date, description",
        "income": "source, date",
        "goals": "goal",
        "recurring_expenses": "category, frequency, next_due_date",
    }[table]
    if table == "expenses" and "description" not in {
        row[1] for row in db.execute("PRAGMA table_info(expenses)")
    }:
        details = "category, date, NULL"
    for row in db.execute(
        f"SELECT id, user_id, {details}, {amounts} FROM {table} ORDER BY id"
    ):
        fields = row[: -len(columns)]
        values = row[-len(columns) :]
        if not migrated:
            values = tuple(to_minor_units(value, scale) for value in values)
        elif any(type(value) is not int for value in values):
            raise ValueError(f"{table}, row {row[0]}: amount is not an integer")
        yield (*fields, *values)


def _differing_rows(before, after):
    differing = []
    left = next(before, None)
    right = next(after, None)
    while left is not None and right is not None:
        if left[0] < right[0]:
            differing.append(left[0])
            left = next(before, None)
        elif left[0] > right[0]:
            differing.append(right[0])
            right = next(after, None)
        else:
            if left != right:
                differing.append(left[0])
            left = next(before, None)
            right = next(after, None)
    for remaining, rows in ((left, before), (right, after)):
        if remaining is not None:
            differing.append(remaining[0])
            differing.extend(row[0] for row in rows)
    return differing


def reconcile_migration_rows(backup, destination, *, scale):
    """Read two disposable snapshots and report changed financial record IDs."""
    _validate_scale(scale)
    source = Path(backup).resolve(strict=True).as_uri()
    target = Path(destination).resolve(strict=True).as_uri()
    with (
        closing(sqlite3.connect(f"{source}?mode=ro", uri=True)) as before,
        closing(sqlite3.connect(f"{target}?mode=ro", uri=True)) as after,
    ):
        for db in (before, after):
            db.execute("BEGIN")
            _verify(db)
        if after.execute(
            "SELECT scale FROM monetary_metadata WHERE id = 1"
        ).fetchone() != (scale,):
            raise ValueError("Migrated ledger scale does not match")
        return {
            table: differences
            for table in AMOUNT_COLUMNS
            if (
                differences := _differing_rows(
                    _financial_records(before, table, migrated=False, scale=scale),
                    _financial_records(after, table, migrated=True, scale=scale),
                )
            )
        }


def migrate_backup(backup, destination, *, scale):
    """Create an offline copy with integer amount columns; reject implicit rounding."""
    _validate_scale(scale)

    def migrate(source, connection):
        before = _account_month_totals(source, scale, migrated=False)
        for table, columns in AMOUNT_COLUMNS.items():
            for column in columns:
                minor = f"{column}_minor"
                connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {minor} INTEGER NOT NULL "
                    f"DEFAULT 0 CHECK (typeof({minor}) = 'integer')"
                )
                rows = connection.execute(f"SELECT id, {column} FROM {table}")
                for row_id, amount in rows:
                    try:
                        units = to_minor_units(amount, scale)
                    except (InvalidOperation, ValueError) as exc:
                        raise ValueError(
                            f"{table}.{column}, row {row_id}: {exc}"
                        ) from exc
                    connection.execute(
                        f"UPDATE {table} SET {minor} = ? WHERE id = ?", (units, row_id)
                    )
        for table, columns in AMOUNT_COLUMNS.items():
            with (
                closing(
                    _financial_records(source, table, migrated=False, scale=scale)
                ) as original,
                closing(
                    _financial_records(connection, table, migrated=True, scale=scale)
                ) as converted,
            ):
                if any(
                    left != right for left, right in zip_longest(original, converted)
                ):
                    raise ValueError(f"{table}: record data changed during migration")
            for column in columns:
                connection.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        connection.execute(
            "CREATE TABLE monetary_metadata ("
            "id INTEGER PRIMARY KEY CHECK (id = 1), scale INTEGER NOT NULL)"
        )
        connection.execute("INSERT INTO monetary_metadata VALUES (1, ?)", (scale,))
        if _account_month_totals(connection, scale, migrated=True) != before:
            raise ValueError("Account and month totals changed during migration")

    _copy_new(backup, destination, migrate)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "reconcile"):
        command = commands.add_parser(name)
        command.add_argument("snapshot", type=Path)
        command.add_argument("--scale", required=True, type=int, choices=range(10))
        if name == "reconcile":
            command.add_argument("migrated", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            columns = inspect_backup(args.snapshot, scale=args.scale)
            rejected = {
                name: sum(summary["rejected"].values())
                for name, summary in columns.items()
            }
            outcome = {
                "accepted_fields": sum(row["accepted"] for row in columns.values()),
                "rejected_fields_by_column": {
                    name: count for name, count in rejected.items() if count
                },
            }
            failed = any(rejected.values())
        else:
            differences = reconcile_migration_rows(
                args.snapshot, args.migrated, scale=args.scale
            )
            outcome = {
                "differing_records_by_table": {
                    table: len(records) for table, records in differences.items()
                }
            }
            failed = bool(differences)
    except (OSError, sqlite3.Error, InvalidOperation, ValueError):
        print(json.dumps({"status": "could_not_verify"}))
        return 2
    print(
        json.dumps(
            {"status": "differences" if failed else "ok", **outcome}, sort_keys=True
        )
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
