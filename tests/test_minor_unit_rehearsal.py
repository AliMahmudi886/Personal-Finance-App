import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Context, Decimal, Inexact, localcontext
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from minor_unit_rehearsal import (
    from_minor_units,
    inspect_backup,
    migrate_backup,
    reconcile_migration,
    reconcile_migration_rows,
    restore_backup,
    to_minor_units,
)
from models import create_expense, init_db


class MinorUnitRehearsalTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(folder) / "synthetic ledger.sqlite"
        self.backup = Path(folder) / "backup.sqlite"
        self.target = Path(folder) / "minor.sqlite"
        with patch.dict(os.environ, FINANCE_DB_PATH=str(self.source)):
            init_db()
        with closing(sqlite3.connect(self.source)) as db, db:
            db.executemany(
                "INSERT INTO users (id, username, password) VALUES (?, ?, 'placeholder')",
                [(1, "first"), (2, "second")],
            )
            db.executemany(
                "INSERT INTO expenses (user_id, category, amount, date) VALUES (?, 'test', ?, ?)",
                [
                    (1, "0.10", "2026-01-01"),
                    (1, "0.20", "2026-01-02"),
                    (1, "-0.05", "2026-01-03"),
                    (1, "0", "2026-02-01"),
                    (2, "1.01", "2026-01-01"),
                ],
            )
            db.execute(
                "INSERT INTO income (user_id, source, amount, date) "
                "VALUES (1, 'test', 12.34, '2026-01-01')"
            )
            db.execute(
                "INSERT INTO goals (user_id, goal, target_amount, current_amount) "
                "VALUES (1, 'test', 9.99, 0.01)"
            )
            db.execute(
                "INSERT INTO recurring_expenses (user_id, category, amount, frequency, next_due_date) "
                "VALUES (1, 'test', 2.05, 'monthly', '2026-01-01')"
            )

    def test_exact_totals_and_restore_original_snapshot(self):
        original_bytes = self.source.read_bytes()
        restore_backup(self.source, self.backup)
        backup_bytes = self.backup.read_bytes()
        migrate_backup(self.backup, self.target, scale=2)
        with closing(sqlite3.connect(self.target)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT user_id, substr(date, 1, 7), SUM(amount_minor), "
                    "typeof(SUM(amount_minor)) FROM expenses GROUP BY 1, 2 ORDER BY 1, 2"
                ).fetchall(),
                [
                    (1, "2026-01", 25, "integer"),
                    (1, "2026-02", 0, "integer"),
                    (2, "2026-01", 101, "integer"),
                ],
            )
            self.assertEqual(
                db.execute("SELECT amount_minor FROM income").fetchone(), (1234,)
            )
            self.assertEqual(
                db.execute(
                    "SELECT target_amount_minor, current_amount_minor FROM goals"
                ).fetchone(),
                (999, 1),
            )
            self.assertEqual(
                db.execute("SELECT amount_minor FROM recurring_expenses").fetchone(),
                (205,),
            )
            self.assertEqual(
                db.execute("SELECT scale FROM monetary_metadata").fetchone(), (2,)
            )
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertIn(
                "expenses_user_date_idx",
                {row[1] for row in db.execute("PRAGMA index_list(expenses)")},
            )
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE expenses SET amount_minor = 0.5")
        self.assertEqual(self.source.read_bytes(), original_bytes)
        self.assertEqual(self.backup.read_bytes(), backup_bytes)

        restored = self.target.with_name("restored.sqlite")
        restore_backup(self.backup, restored)
        with (
            closing(sqlite3.connect(self.source)) as original,
            closing(sqlite3.connect(restored)) as recovered,
        ):
            self.assertEqual(list(original.iterdump()), list(recovered.iterdump()))
            self.assertEqual(
                recovered.execute("PRAGMA integrity_check").fetchall(), [("ok",)]
            )
        with self.assertRaises(FileExistsError):
            restore_backup(self.backup, self.source)
        self.assertEqual(self.source.read_bytes(), original_bytes)

    def test_failed_migration_preserves_backup_and_allows_restore(self):
        for value, error in [
            ("0.001", "requires rounding"),
            ("1e18", "integer bounds"),
        ]:
            with self.subTest(value=value):
                with closing(sqlite3.connect(self.source)) as db, db:
                    db.execute("UPDATE recurring_expenses SET amount = ?", (value,))
                restore_backup(self.source, self.backup)
                before = self.backup.read_bytes()
                with self.assertRaisesRegex(ValueError, f"recurring_expenses.*{error}"):
                    migrate_backup(self.backup, self.target, scale=2)
                self.assertFalse(self.target.exists())
                self.assertEqual(self.backup.read_bytes(), before)
                restore_backup(self.backup, self.target)
                with closing(sqlite3.connect(self.target)) as restored:
                    self.assertEqual(
                        restored.execute(
                            "SELECT amount FROM recurring_expenses"
                        ).fetchone(),
                        (float(value),),
                    )
                self.backup.unlink()
                self.target.unlink()

    def test_read_only_preflight_counts_every_problem_and_exact_subtotals(self):
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("UPDATE income SET amount = 'unknown'")
            db.execute("UPDATE goals SET current_amount = 0.001, target_amount = 1e18")
        before = self.source.read_bytes()
        report = inspect_backup(self.source, scale=2)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertFalse(self.target.exists())
        self.assertEqual(
            report["expenses.amount"],
            {
                "accepted": 5,
                "rejected": {},
                "accepted_total_minor": 126,
            },
        )
        self.assertEqual(report["income.amount"]["rejected"], {"Invalid amount": 1})
        self.assertEqual(
            report["goals.current_amount"]["rejected"], {"Amount requires rounding": 1}
        )
        self.assertEqual(
            report["goals.target_amount"]["rejected"],
            {
                "Amount exceeds signed SQLite integer bounds": 1,
            },
        )
        self.assertEqual(
            report["recurring_expenses.amount"]["accepted_total_minor"], 205
        )

    def test_preflight_totals_match_migrated_integer_columns(self):
        report = inspect_backup(self.source, scale=2)
        migrate_backup(self.source, self.target, scale=2)
        with closing(sqlite3.connect(self.target)) as db:
            for field, summary in report.items():
                table, column = field.split(".")
                count, total = db.execute(
                    f"SELECT COUNT(*), SUM({column}_minor) FROM {table}"
                ).fetchone()
                self.assertEqual(
                    summary,
                    {
                        "accepted": count,
                        "rejected": {},
                        "accepted_total_minor": total,
                    },
                )

    def test_reconciliation_detects_drift_hidden_by_unchanged_grand_totals(self):
        migrate_backup(self.source, self.target, scale=2)
        before = self.source.read_bytes()
        self.assertEqual(reconcile_migration(self.source, self.target, scale=2), {})
        with closing(sqlite3.connect(self.target)) as db, db:
            db.execute("UPDATE expenses SET user_id = 2 WHERE id = 1")
            db.execute("UPDATE expenses SET date = '2026-02-02' WHERE id = 2")
            self.assertEqual(
                db.execute("SELECT SUM(amount_minor) FROM expenses").fetchone(), (126,)
            )
        migrated_bytes = self.target.read_bytes()
        self.assertEqual(
            reconcile_migration(self.source, self.target, scale=2),
            {
                ("expenses", "amount", 1, "2026-01"): ((3, 25), (1, -5)),
                ("expenses", "amount", 1, "2026-02"): ((1, 0), (2, 20)),
                ("expenses", "amount", 2, "2026-01"): ((1, 101), (2, 111)),
            },
        )
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(self.target.read_bytes(), migrated_bytes)

    def test_row_reconciliation_detects_equal_and_opposite_amount_changes(self):
        migrate_backup(self.source, self.target, scale=2)
        self.assertEqual(
            reconcile_migration_rows(self.source, self.target, scale=2), {}
        )
        with closing(sqlite3.connect(self.target)) as db, db:
            db.execute(
                "UPDATE expenses SET amount_minor = amount_minor + 2 WHERE id = 1"
            )
            db.execute(
                "UPDATE expenses SET amount_minor = amount_minor - 2 WHERE id = 2"
            )
            db.execute(
                "UPDATE goals SET current_amount_minor = current_amount_minor + 1 WHERE id = 1"
            )
            db.execute("DELETE FROM recurring_expenses WHERE id = 1")
        self.assertNotIn(
            "expenses",
            {key[0] for key in reconcile_migration(self.source, self.target, scale=2)},
        )
        self.assertEqual(
            reconcile_migration_rows(self.source, self.target, scale=2),
            {
                "expenses": [1, 2],
                "goals": [1],
                "recurring_expenses": [1],
            },
        )

    def test_concurrent_expense_writes_survive_snapshot_and_restore(self):
        migrate_backup(self.source, self.target, scale=2)
        workers = 8
        ready = Barrier(workers, timeout=10)
        expected = {
            (worker % 2 + 1, f"worker-{worker}-{index}", 20 if index % 2 else -5)
            for worker in range(workers)
            for index in range(24)
        }

        def record_expenses(worker):
            ready.wait()
            for index in range(24):
                create_expense(
                    worker % 2 + 1,
                    "Concurrent fixture",
                    "0.20" if index % 2 else "-0.05",
                    "2026-03-01",
                    f"worker-{worker}-{index}",
                )

        with (
            patch.dict(os.environ, FINANCE_DB_PATH=str(self.target)),
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            list(pool.map(record_expenses, range(workers)))

        restore_backup(self.target, self.backup)
        for ledger in (self.target, self.backup):
            with closing(sqlite3.connect(ledger)) as db:
                rows = db.execute(
                    "SELECT user_id, description, amount_minor FROM expenses WHERE date = '2026-03-01'"
                ).fetchall()
                self.assertEqual(len(rows), len(expected))
                self.assertEqual(set(rows), expected)
                self.assertEqual(
                    db.execute(
                        "SELECT user_id, SUM(amount_minor) FROM expenses "
                        "WHERE date = '2026-03-01' GROUP BY user_id ORDER BY user_id"
                    ).fetchall(),
                    [(1, 720), (2, 720)],
                )

    def test_backup_captures_only_committed_transactions(self):
        for journal in ("delete", "wal"):
            with self.subTest(journal=journal):
                ledger = self.target.with_name(f"{journal}-ledger.sqlite")
                during = ledger.with_name(f"{journal}-during.sqlite")
                after = ledger.with_name(f"{journal}-after.sqlite")
                migrate_backup(self.source, ledger, scale=2)
                with closing(sqlite3.connect(ledger)) as writer:
                    self.assertEqual(
                        writer.execute(f"PRAGMA journal_mode = {journal}").fetchone(),
                        (journal,),
                    )
                    writer.execute("BEGIN IMMEDIATE")
                    writer.execute("UPDATE expenses SET amount_minor = 15 WHERE id = 1")
                    restore_backup(ledger, during)
                    writer.execute("UPDATE expenses SET amount_minor = 15 WHERE id = 2")
                    writer.commit()

                    writer.execute("BEGIN IMMEDIATE")
                    writer.execute("UPDATE expenses SET amount_minor = 99 WHERE id = 1")
                    restore_backup(ledger, after)
                    writer.rollback()

                for snapshot, expected in (
                    (during, [(10,), (20,)]),
                    (after, [(15,), (15,)]),
                ):
                    recovered = snapshot.with_suffix(".restored.sqlite")
                    restore_backup(snapshot, recovered)
                    with closing(sqlite3.connect(recovered)) as db:
                        self.assertEqual(
                            db.execute(
                                "SELECT amount_minor FROM expenses WHERE id IN (1, 2) ORDER BY id"
                            ).fetchall(),
                            expected,
                        )

    def test_migration_rejects_trigger_changes_that_preserve_monthly_totals(self):
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("""
                CREATE TRIGGER move_expense_within_month AFTER UPDATE ON expenses
                WHEN NEW.id = 1
                BEGIN
                    UPDATE expenses SET date = '2026-01-15' WHERE id = NEW.id;
                END
            """)
        before = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, "expenses: record data changed"):
            migrate_backup(self.source, self.target, scale=2)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), before)
        restore_backup(self.source, self.backup)
        with closing(sqlite3.connect(self.backup)) as db:
            self.assertEqual(
                db.execute("SELECT date FROM expenses WHERE id = 1").fetchone(),
                ("2026-01-01",),
            )

    def test_reconciliation_checks_labels_and_descriptions(self):
        migrate_backup(self.source, self.target, scale=2)
        with closing(sqlite3.connect(self.target)) as db, db:
            db.execute("UPDATE expenses SET description = 'Changed' WHERE id = 1")
            db.execute("UPDATE income SET source = 'Changed'")
            db.execute("UPDATE goals SET goal = 'Changed'")
            db.execute("UPDATE recurring_expenses SET frequency = 'weekly'")
        self.assertEqual(reconcile_migration(self.source, self.target, scale=2), {})
        self.assertEqual(
            reconcile_migration_rows(self.source, self.target, scale=2),
            {"expenses": [1], "income": [1], "goals": [1], "recurring_expenses": [1]},
        )

    def test_migration_aborts_when_trigger_rewrites_description(self):
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("""
                CREATE TRIGGER rewrite_description AFTER UPDATE ON expenses
                WHEN NEW.id = 1
                BEGIN
                    UPDATE expenses SET description = 'Changed' WHERE id = NEW.id;
                END
            """)
        before = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, "expenses: record data changed"):
            migrate_backup(self.source, self.target, scale=2)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), before)

    def test_exact_conversion_at_integer_bounds_and_under_caller_context(self):
        with localcontext(Context(prec=4, traps=[Inexact])):
            for value, units in (
                ("92233720368547758.07", 2**63 - 1),
                ("-92233720368547758.08", -(2**63)),
                ("9007199254740992.01", 900719925474099201),
                ("0.1000", 10),
            ):
                with self.subTest(value=value):
                    self.assertEqual(to_minor_units(value, 2), units)
                    self.assertEqual(from_minor_units(units, 2), Decimal(value))
            for value in ("92233720368547758.08", "-92233720368547758.09"):
                with self.assertRaisesRegex(ValueError, "integer bounds"):
                    to_minor_units(value, 2)
            for value in ("0.100000000000000000000001", "-0.001", "1e-1000001"):
                with self.assertRaisesRegex(ValueError, "requires rounding"):
                    to_minor_units(value, 2)

    def test_interrupted_migration_never_exposes_unverified_destination(self):
        before = self.source.read_bytes()
        code = """
import os
import sys
import minor_unit_rehearsal as rehearsal

rehearsal._verify = lambda connection: os._exit(73)
rehearsal.migrate_backup(sys.argv[1], sys.argv[2], scale=2)
"""
        result = subprocess.run(
            [sys.executable, "-c", code, str(self.source), str(self.target)],
            cwd=Path(__file__).resolve().parents[1],
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 73)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), before)
        migrate_backup(self.source, self.target, scale=2)
        self.assertEqual(
            reconcile_migration_rows(self.source, self.target, scale=2), {}
        )

    def test_publication_preserves_destination_created_by_another_writer(self):
        publish = os.link

        def competing_writer(staged, destination):
            self.assertFalse(Path(destination).exists())
            with closing(sqlite3.connect(staged)) as db:
                self.assertEqual(
                    db.execute("PRAGMA integrity_check").fetchone(), ("ok",)
                )
                self.assertEqual(
                    db.execute("SELECT scale FROM monetary_metadata").fetchone(), (2,)
                )
            Path(destination).write_bytes(b"competing test output")
            publish(staged, destination)

        with (
            patch("minor_unit_rehearsal.os.link", side_effect=competing_writer),
            self.assertRaises(FileExistsError),
        ):
            migrate_backup(self.source, self.target, scale=2)
        self.assertEqual(self.target.read_bytes(), b"competing test output")
        self.assertEqual(list(self.target.parent.glob(".ledger-stage-*")), [])

    def test_migration_reconciles_against_pinned_wal_snapshot(self):
        import minor_unit_rehearsal as rehearsal

        compare = rehearsal._account_month_totals
        with closing(sqlite3.connect(self.source)) as writer:
            self.assertEqual(
                writer.execute("PRAGMA journal_mode = WAL").fetchone(), ("wal",)
            )

            def commit_during_migration(db, scale, *, migrated):
                if not migrated:
                    with writer:
                        writer.execute("UPDATE expenses SET amount = 5 WHERE id = 1")
                return compare(db, scale, migrated=migrated)

            with patch.object(
                rehearsal, "_account_month_totals", side_effect=commit_during_migration
            ):
                migrate_backup(self.source, self.target, scale=2)
            self.assertEqual(
                writer.execute("SELECT amount FROM expenses WHERE id = 1").fetchone(),
                (5.0,),
            )

        with closing(sqlite3.connect(self.target)) as converted:
            self.assertEqual(
                converted.execute(
                    "SELECT amount_minor FROM expenses WHERE id = 1"
                ).fetchone(),
                (10,),
            )

    def test_command_reports_counts_without_amounts_paths_or_record_ids(self):
        def run(*arguments):
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "minor_unit_rehearsal",
                    *map(str, arguments),
                    "--scale",
                    "2",
                ],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(result.stderr, "")
            return result.returncode, json.loads(result.stdout)

        migrate_backup(self.source, self.target, scale=2)
        self.assertEqual(
            run("inspect", self.source),
            (
                0,
                {
                    "status": "ok",
                    "accepted_fields": 9,
                    "rejected_fields_by_column": {},
                },
            ),
        )
        self.assertEqual(
            run("reconcile", self.source, self.target),
            (
                0,
                {
                    "status": "ok",
                    "differing_records_by_table": {},
                },
            ),
        )
        with closing(sqlite3.connect(self.target)) as db, db:
            db.execute("UPDATE expenses SET amount_minor=74123 WHERE id=2")
        self.assertEqual(
            run("reconcile", self.source, self.target),
            (
                1,
                {
                    "status": "differences",
                    "differing_records_by_table": {"expenses": 1},
                },
            ),
        )
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("UPDATE expenses SET amount=0.001 WHERE id=2")
        self.assertEqual(
            run("inspect", self.source),
            (
                1,
                {
                    "status": "differences",
                    "accepted_fields": 8,
                    "rejected_fields_by_column": {"expenses.amount": 1},
                },
            ),
        )
        self.assertEqual(
            run("inspect", self.source.with_name("missing.sqlite")),
            (
                2,
                {
                    "status": "could_not_verify",
                },
            ),
        )
