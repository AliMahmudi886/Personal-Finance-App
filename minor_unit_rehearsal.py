"""Offline minor-unit migration rehearsal for disposable SQLite fixtures."""

import sqlite3
from collections import Counter
from contextlib import closing
from decimal import Decimal, InvalidOperation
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
    # Reserve a fresh path before SQLite opens it. Existing files are never overwritten.
    destination.touch(exist_ok=False)
    try:
        with (
            closing(
                sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)
            ) as original,
            closing(sqlite3.connect(destination)) as copy,
        ):
            original.backup(copy)
            copy.execute("PRAGMA foreign_keys = ON")
            if transform is not None:
                with copy:
                    copy.execute("BEGIN IMMEDIATE")
                    transform(copy)
                    _verify(copy)
            else:
                _verify(copy)
    except BaseException:
        destination.unlink()
        raise


def restore_backup(backup, destination):
    """Restore a verified SQLite snapshot into a fresh file."""
    _copy_new(backup, destination)


def to_minor_units(value, scale):
    amount = Decimal(str(value))
    if not amount.is_finite():
        raise ValueError("Non-finite amount")
    if (
        not Decimal(INT64_MIN).scaleb(-scale)
        <= amount
        <= Decimal(INT64_MAX).scaleb(-scale)
    ):
        raise ValueError("Amount exceeds signed SQLite integer bounds")
    if amount != amount.quantize(Decimal(1).scaleb(-scale)):
        raise ValueError("Amount requires rounding")
    scaled = amount.scaleb(scale)
    return int(scaled)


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


def migrate_backup(backup, destination, *, scale):
    """Create an offline copy with integer amount columns; reject implicit rounding."""
    _validate_scale(scale)

    def migrate(connection):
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
                connection.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        connection.execute(
            "CREATE TABLE monetary_metadata ("
            "id INTEGER PRIMARY KEY CHECK (id = 1), scale INTEGER NOT NULL)"
        )
        connection.execute("INSERT INTO monetary_metadata VALUES (1, ?)", (scale,))

    _copy_new(backup, destination, migrate)
