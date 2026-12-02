import io
import os
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image


class FinanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.environment.cleanup)
        folder = Path(cls.environment.name)
        cls.variables = patch.dict(
            os.environ,
            FINANCE_SECRET_KEY="synthetic-session-key-for-tests-only",
            FINANCE_DB_PATH=str(folder / "startup.sqlite"),
            FINANCE_HTTPS="0",
        )
        cls.variables.start()
        cls.addClassCleanup(cls.variables.stop)
        from app import app

        cls.app = app

    def setUp(self):
        from models import init_db

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db_path = Path(folder.name) / "ledger.sqlite"
        variables = patch.dict(os.environ, FINANCE_DB_PATH=str(self.db_path))
        variables.start()
        self.addCleanup(variables.stop)
        settings = patch.dict(
            self.app.config, TESTING=True, UPLOAD_FOLDER=Path(folder.name) / "images"
        )
        settings.start()
        self.addCleanup(settings.stop)
        init_db()
        self.client = self.app.test_client()

    def submit(self, client, path, data, form_path=None):
        page = client.get(form_path or path)
        token = re.search(rb'name="csrf_token" value="([^"]+)"', page.data)
        self.assertIsNotNone(token)
        submission = re.search(rb'name="submission_id" value="([^"]+)"', page.data)
        fields = {"submission_id": submission[1].decode()} if submission else {}
        return client.post(
            path, data={**fields, **data, "csrf_token": token[1].decode()}
        )

    def sign_in(self, client, username):
        credentials = {"username": username, "password": "test-password-example"}
        self.assertEqual(self.submit(client, "/register", credentials).status_code, 302)
        self.assertEqual(self.submit(client, "/login", credentials).status_code, 302)

    def test_transaction_form_replay_conflict_and_independent_entries(self):
        self.sign_in(self.client, "replay")
        for path, label, table in (
            ("/add_expense", "category", "expenses"),
            ("/add_income", "source", "income"),
        ):
            with self.subTest(path=path):
                page = self.client.get(path)
                token = re.search(rb'name="csrf_token" value="([^"]+)"', page.data)[
                    1
                ].decode()
                submission = re.search(
                    rb'name="submission_id" value="([^"]+)"', page.data
                )[1].decode()
                entry = {label: "Synthetic", "date": "2026-01-01", "amount": "0.10"}
                payload = {**entry, "csrf_token": token, "submission_id": submission}
                self.assertEqual(
                    self.client.post(
                        path, data={**payload, "amount": "bad"}
                    ).status_code,
                    400,
                )
                self.assertEqual(self.client.post(path, data=payload).status_code, 302)
                replay = self.client.post(path, data=payload, follow_redirects=True)
                self.assertIn(b"was already recorded", replay.data)
                self.assertEqual(
                    self.client.post(
                        path, data={**payload, "amount": "0.20"}
                    ).status_code,
                    409,
                )
                self.assertEqual(self.submit(self.client, path, entry).status_code, 302)
                with closing(sqlite3.connect(self.db_path)) as db:
                    self.assertEqual(
                        db.execute(
                            f"SELECT amount FROM {table} ORDER BY id"
                        ).fetchall(),
                        [(0.1,), (0.1,)],
                    )

    def test_same_submission_racing_writers_and_failed_database_attempt(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from uuid import uuid4

        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "race")
        uid = get_user_by_username("race")[0]
        ready = Barrier(8, timeout=10)
        submission = uuid4().hex

        def write(_):
            ready.wait()
            return create_expense(
                uid, "Synthetic", "0.10", "2026-01-01", "", submission_id=submission
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(write, range(8)))
        self.assertEqual(outcomes.count(True), 1)
        self.assertEqual(outcomes.count("replayed"), 7)

        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(
                "CREATE TRIGGER reject_test BEFORE INSERT ON expenses BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"
            )
        retry = uuid4().hex
        with self.assertRaises(sqlite3.IntegrityError):
            create_expense(
                uid, "Synthetic", "0.10", "2026-01-01", "", submission_id=retry
            )
        with closing(sqlite3.connect(self.db_path)) as db, db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM transaction_submissions").fetchone(),
                (1,),
            )
            db.execute("DROP TRIGGER reject_test")
        self.assertTrue(
            create_expense(
                uid, "Synthetic", "0.10", "2026-01-01", "", submission_id=retry
            )
        )
        with closing(sqlite3.connect(self.db_path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM expenses").fetchone(), (2,)
            )

    def test_expense_write_and_account_isolation(self):
        other = self.app.test_client()
        self.sign_in(self.client, "first-account")
        self.sign_in(other, "second-account")
        entry = {
            "category": "Travel",
            "amount": "25.42",
            "date": "2026-01-01",
            "description": "Synthetic train fare",
        }
        self.assertEqual(
            self.submit(self.client, "/add_expense", entry).status_code, 302
        )
        self.assertIn(b"Synthetic train fare", self.client.get("/view_expenses").data)
        self.assertNotIn(b"Synthetic train fare", other.get("/view_expenses").data)
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            rows = connection.execute(
                "SELECT amount, date, description FROM expenses"
            ).fetchall()
        self.assertEqual(rows, [(25.42, "2026-01-01", "Synthetic train fare")])

    def test_invalid_financial_inputs_leave_database_unchanged(self):
        self.sign_in(self.client, "test-account")
        for amount, entered_date in [
            ("NaN", "2026-01-01"),
            ("1e999", "2026-01-01"),
            ("1e-999", "2026-01-01"),
            ("1", "2026-02-30"),
        ]:
            entry = {
                "category": "Travel",
                "source": "Test",
                "amount": amount,
                "date": entered_date,
            }
            for route in ("/add_expense", "/add_income"):
                self.assertEqual(
                    self.submit(self.client, route, entry).status_code, 400
                )
        self.assertEqual(
            self.submit(
                self.client,
                "/add_goal",
                {"goal": "Fixture", "target_amount": "Infinity", "current_amount": "0"},
            ).status_code,
            400,
        )
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            for table in ("expenses", "income", "goals"):
                self.assertEqual(
                    connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0
                )

    def test_active_database_rejects_orphan_expenses(self):
        from models import create_expense

        with self.assertRaises(sqlite3.IntegrityError):
            create_expense(99, "Fixture", "3.50", "2026-01-01", "")

    def test_cluster_routes_exclude_older_rows_and_clip_descriptions(self):
        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "clusters-owner")
        other = self.app.test_client()
        self.sign_in(other, "clusters-other")
        uid = get_user_by_username("clusters-owner")[0]
        outsider = get_user_by_username("clusters-other")[0]
        create_expense(uid, "Fixture", "1", "2026-01-01", "Excluded old entry")
        create_expense(outsider, "Fixture", "2", "2026-02-01", "Excluded other account")
        for index, (label, amount) in enumerate(
            (("Grocery apple", "3"), ("Fuel diesel", "13"), ("Rent house", "130"))
        ):
            create_expense(
                uid,
                "Fixture",
                amount,
                f"2026-01-0{index + 2}",
                label + " " * 500 + "Excluded description tail",
            )
        with patch("ml_model.CLUSTER_EXPENSE_LIMIT", 3):
            for path in ("/expense_clusters", "/expenses/clusters?method=hierarchical"):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"most recent expenses", response.data)
                for label in (b"Grocery apple", b"Fuel diesel", b"Rent house"):
                    self.assertIn(label, response.data)
                self.assertNotIn(b"Excluded", response.data)

    def test_edit_returns_to_filtered_list_on_cancel_and_save(self):
        from html import unescape
        from urllib.parse import parse_qs, urlsplit

        from models import create_expense, create_income, get_user_by_username

        self.sign_in(self.client, "edit-context")
        uid = get_user_by_username("edit-context")[0]
        create_expense(uid, "Food", "2.50", "2026-01-03", "Tea")
        create_income(uid, "Pay", "15.00", "2026-01-02")
        date_filters = "start=2026-01-01&end=2026-01-31"
        for ledger, params, entry in (
            (
                "expenses",
                date_filters + "&category=Food&q=Tea",
                {
                    "category": "Food",
                    "amount": "3.25",
                    "date": "2026-01-03",
                    "description": "Tea",
                },
            ),
            (
                "income",
                date_filters,
                {"source": "Pay", "amount": "16.00", "date": "2026-01-02"},
            ),
        ):
            with self.subTest(ledger=ledger):
                target = f"/view_{ledger}?{params}"
                page = self.client.get(target)
                link = re.search(
                    r'href="([^"]+/edit[^"]*)">Edit</a>', page.get_data(as_text=True)
                )
                self.assertIsNotNone(link)
                edit = unescape(link[1]) + "&next=https://example.com"
                form = self.client.get(edit)
                cancel = re.search(
                    r'href="([^"]+)">Cancel</a>', form.get_data(as_text=True)
                )
                self.assertIsNotNone(cancel)
                expected = parse_qs(urlsplit(target).query)
                self.assertEqual(
                    parse_qs(urlsplit(unescape(cancel[1])).query), expected
                )
                invalid = self.submit(self.client, edit, {**entry, "amount": "invalid"})
                self.assertEqual(invalid.status_code, 400)
                self.assertIn(b">Cancel</a>", invalid.data)
                saved = self.submit(self.client, edit, entry)
                self.assertEqual(saved.status_code, 302)
                self.assertEqual(urlsplit(saved.location).path, f"/view_{ledger}")
                self.assertEqual(parse_qs(urlsplit(saved.location).query), expected)
                self.assertIn(
                    f"${entry['amount']}".encode(), self.client.get(saved.location).data
                )

    def test_income_pagination_has_stable_order_and_account_isolation(self):
        from models import create_income, get_user_by_username

        self.sign_in(self.client, "income-owner")
        other = self.app.test_client()
        self.sign_in(other, "income-other")
        uid = get_user_by_username("income-owner")[0]
        outsider = get_user_by_username("income-other")[0]
        for index in range(41):
            create_income(uid, f"Fixture {index:03}", "0.10", "2026-01-01")
        create_income(outsider, "Unrelated income", "500", "2026-01-02")
        first = self.client.get("/view_income?page=-4")
        self.assertIn(b"Page 1 of 2", first.data)
        self.assertIn(b"41 records", first.data)
        self.assertIn(b"Fixture 040", first.data)
        self.assertNotIn(b"Fixture 000", first.data)
        self.assertNotIn(b"Unrelated income", first.data)
        self.assertEqual(first.data.count(b"/edit"), 40)
        last = self.client.get("/view_income?page=999999999999999999999")
        self.assertIn(b"Page 2 of 2", last.data)
        self.assertIn(b"Fixture 000", last.data)
        self.assertIn(b"/income/1/edit", last.data)
        self.assertEqual(last.data.count(b"/edit"), 1)
        self.assertIn(b"Unrelated income", other.get("/view_income").data)

    def test_goal_and_income_forms_and_views(self):
        self.sign_in(self.client, "test-account")
        self.assertEqual(
            self.submit(
                self.client,
                "/add_goal",
                {
                    "goal": "Synthetic goal",
                    "target_amount": "200",
                    "current_amount": "10",
                },
            ).status_code,
            302,
        )
        self.assertIn(b"Synthetic goal", self.client.get("/view_goals").data)
        self.assertEqual(
            self.submit(
                self.client,
                "/add_income",
                {
                    "source": "Synthetic salary",
                    "amount": "100.50",
                    "date": "2026-01-31",
                },
            ).status_code,
            302,
        )
        self.assertIn(b"Synthetic salary", self.client.get("/view_income").data)

    def test_session_and_form_protection(self):
        self.assertEqual(self.client.get("/view_expenses").status_code, 302)
        self.assertEqual(
            self.client.post("/register", data={"username": "fixture"}).status_code, 400
        )
        self.sign_in(self.client, "first-account")
        self.assertEqual(self.client.get("/logout").status_code, 405)
        self.assertEqual(self.client.post("/logout").status_code, 400)
        self.assertEqual(self.submit(self.client, "/logout", {}, "/").status_code, 302)
        self.assertEqual(self.client.get("/view_expenses").status_code, 302)
        with self.client.session_transaction() as session:
            session["user_id"] = 999
        self.assertEqual(self.client.get("/profile").status_code, 302)
        self.assertEqual(self.client.get("/login/google").status_code, 503)

    def test_private_profile_image(self):
        other = self.app.test_client()
        self.sign_in(self.client, "first-account")
        self.sign_in(other, "second-account")
        images = self.app.config["UPLOAD_FOLDER"]
        self.assertEqual(self.client.get("/profile/image").status_code, 404)
        bad = {
            "username": "first-account",
            "profile_image": (io.BytesIO(b"invalid image"), "avatar.png"),
        }
        self.assertEqual(self.submit(self.client, "/profile", bad).status_code, 400)
        self.assertFalse(images.exists())
        stream = io.BytesIO()
        Image.new("RGB", (8, 8)).save(stream, format="PNG")
        data = stream.getvalue()
        conflict = {
            "username": "second-account",
            "profile_image": (io.BytesIO(data), "avatar.png"),
        }
        self.assertEqual(
            self.submit(self.client, "/profile", conflict).status_code, 409
        )
        self.assertEqual(list(images.iterdir()), [])
        image = {
            "username": "first-account",
            "profile_image": (io.BytesIO(data), "avatar.png"),
        }
        self.assertEqual(self.submit(self.client, "/profile", image).status_code, 302)
        with self.client.get("/profile/image") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "image/png")
            self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(other.get("/profile/image").status_code, 404)
        image_path = next(images.iterdir())
        self.assertEqual(
            other.get(f"/static/profile_images/{image_path.name}").status_code, 404
        )

    def test_existing_schema_can_be_opened_twice_without_losing_rows(self):
        from models import init_db

        legacy = self.db_path.with_name("legacy.sqlite")
        with closing(sqlite3.connect(legacy)) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT);
                CREATE TABLE expenses (id INTEGER PRIMARY KEY, user_id INTEGER, category TEXT, amount REAL, date TEXT);
                INSERT INTO users VALUES (1, 'fixture', 'invalid-fixture-hash');
                INSERT INTO expenses VALUES (1, 1, 'Travel', 2.25, '2026-01-01');
                """
            )
        with patch.dict(os.environ, FINANCE_DB_PATH=str(legacy)):
            init_db()
            init_db()
        with closing(sqlite3.connect(legacy)) as connection, connection:
            self.assertEqual(
                connection.execute(
                    "SELECT username, profile_image FROM users"
                ).fetchone(),
                ("fixture", None),
            )
            self.assertEqual(
                connection.execute(
                    "SELECT amount, description FROM expenses"
                ).fetchone(),
                (2.25, None),
            )

    def test_analytics_with_empty_and_small_history(self):
        from ml_model import monthly_expenses

        self.sign_in(self.client, "first-account")
        for route in (
            "/",
            "/predict_expenses",
            "/view_anomalies",
            "/detect_anomalies",
            "/detect_anomalies_autoencoder",
            "/expense_clusters",
            "/recommend_savings",
        ):
            self.assertEqual(self.client.get(route).status_code, 200, route)
        self.assertEqual(
            self.client.get("/expenses/clusters?n_clusters=bad").status_code, 400
        )
        self.assertEqual(
            self.client.get("/expenses/clusters?n_clusters=1000").status_code, 400
        )
        with self.client.session_transaction() as session:
            user_id = session["user_id"]
        for amount in ("0.10", "1.25"):
            self.submit(
                self.client,
                "/add_expense",
                {
                    "amount": amount,
                    "category": "Travel",
                    "date": "2026-01-01",
                    "description": "the",
                },
            )
        self.assertEqual(monthly_expenses(user_id)["amount"].tolist(), [1.35])
        self.assertEqual(self.client.get("/expense_clusters").status_code, 200)

    def test_goal_progress_edit_validation_and_ownership(self):
        self.sign_in(self.client, "goal-owner")
        other = self.app.test_client()
        self.sign_in(other, "goal-other")
        details = {
            "goal": "Fixture renovation",
            "target_amount": "100",
            "current_amount": "29",
        }
        self.assertEqual(
            self.submit(self.client, "/add_goal", details).status_code, 302
        )
        self.assertIn(b"29% complete", self.client.get("/view_goals").data)
        self.assertEqual(
            self.submit(
                self.client, "/goals/1/edit", {**details, "target_amount": "0"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.submit(
                other, "/goals/1/edit", details, form_path="/add_goal"
            ).status_code,
            404,
        )
        self.assertEqual(
            self.submit(
                self.client, "/goals/1/edit", {**details, "current_amount": "105"}
            ).status_code,
            302,
        )
        page = self.client.get("/view_goals").data
        self.assertIn(b"100% complete", page)
        self.assertIn(b"$105.00", page)

    def test_recurring_reminder_edit_is_private_and_does_not_post_expense(self):
        self.sign_in(self.client, "reminder-owner")
        other = self.app.test_client()
        self.sign_in(other, "reminder-other")
        details = {
            "category": "Fixture invoice",
            "amount": "19.50",
            "frequency": "monthly",
            "next_due_date": "2026-11-20",
        }
        self.assertEqual(
            self.submit(
                self.client, "/recurring/add", {**details, "frequency": "invalid"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.submit(self.client, "/recurring/add", details).status_code, 302
        )
        self.assertIn(b"Fixture invoice", self.client.get("/recurring").data)
        self.assertNotIn(b"Fixture invoice", other.get("/recurring").data)
        self.assertEqual(
            self.submit(
                other, "/recurring/1/edit", details, form_path="/recurring/add"
            ).status_code,
            404,
        )
        self.assertEqual(
            self.submit(
                self.client,
                "/recurring/1/edit",
                {**details, "next_due_date": "2026-12-20"},
            ).status_code,
            302,
        )
        self.assertIn(b"2026-12-20", self.client.get("/recurring").data)
        with closing(sqlite3.connect(self.db_path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM expenses").fetchone()[0], 0
            )

    def test_overview_uses_period_and_account_and_applies_refunds(self):
        from models import create_expense, create_income, get_user_by_username

        self.sign_in(self.client, "overview-owner")
        other = self.app.test_client()
        self.sign_in(other, "overview-other")
        uid = get_user_by_username("overview-owner")[0]
        outsider = get_user_by_username("overview-other")[0]
        create_income(uid, "Salary fixture", "10.30", "2026-01-03")
        create_expense(uid, "Fuel fixture", "3.51", "2026-01-04", "")
        create_expense(uid, "Fuel refund", "-0.21", "2026-01-04", "")
        create_expense(uid, "Outside date", "999", "2026-02-01", "")
        create_expense(outsider, "Other account", "800", "2026-01-04", "")
        period = "/?period=custom&start=2026-01-01&end=2026-01-31"
        response = self.client.get(period)
        self.assertEqual(response.status_code, 200)
        for value in (b"$10.30", b"$3.30", b"$7.00"):
            self.assertIn(value, response.data)
        self.assertNotIn(b"Outside date", response.data)
        self.assertNotIn(b"Other account", response.data)
        self.assertEqual(
            self.client.get(
                "/?period=custom&start=2026-02-01&end=2026-01-01"
            ).status_code,
            400,
        )

    def test_overview_drilldown_keeps_range_on_search_and_pagination(self):
        from html import unescape

        from models import create_expense, create_income, get_user_by_username

        self.sign_in(self.client, "drilldown")
        uid = get_user_by_username("drilldown")[0]
        for index in range(41):
            create_income(uid, f"Salary {index}", "1.25", "2026-01-31")
            create_expense(uid, f"Travel {index}", "0.75", "2026-01-01", "")
        create_income(uid, "Excluded salary", "100", "2026-02-01")
        create_expense(uid, "Travel excluded", "99", "2025-12-31", "")
        overview = self.client.get("/?period=custom&start=2026-01-01&end=2026-01-31")
        self.assertIn(b"$51.25", overview.data)
        self.assertIn(b"$30.75", overview.data)
        for ledger in ("income", "expenses"):
            url = re.search(
                rf'href="(/view_{ledger}\?start=[^"]+)"',
                overview.get_data(as_text=True),
            )
            self.assertIsNotNone(url)
            filtered = unescape(url[1])
            self.assertIn("end=2026-01-31", filtered)
            page = self.client.get(
                filtered + ("&q=Travel" if ledger == "expenses" else "")
            )
            self.assertIn(b"41 records", page.data)
            subtotal = b"$30.75" if ledger == "expenses" else b"$51.25"
            self.assertIn(subtotal, page.data)
            self.assertNotIn(b"Excluded salary", page.data)
            self.assertNotIn(b"Travel excluded", page.data)
            next_url = re.search(
                r'href="([^"]+)" rel="next"', page.get_data(as_text=True)
            )
            self.assertIsNotNone(next_url)
            next_path = unescape(next_url[1])
            if ledger == "expenses":
                self.assertIn("q=Travel", next_path)
            second = self.client.get(next_path)
            self.assertIn(b"Page 2 of 2", second.data)
            self.assertIn(subtotal, second.data)
            self.assertIn(b"2026-01-01 through 2026-01-31", second.data)
            self.assertEqual(second.data.count(b"/edit"), 1)
            self.assertEqual(
                self.client.get(f"/view_{ledger}?start=2026-01-01").status_code, 400
            )

    def test_ledger_date_controls_keep_other_filters_and_link_back(self):
        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "filter-controls")
        uid = get_user_by_username("filter-controls")[0]
        create_expense(uid, "Food", "2.50", "2026-01-03", "Tea")
        for ledger in ("income", "expenses"):
            page = self.client.get(f"/view_{ledger}")
            self.assertIn(b"Filter by date", page.data)
            self.assertIn(b'name="start" value=""', page.data)
            self.assertNotIn(b"View cash-flow report", page.data)
        filtered = self.client.get(
            "/view_expenses?start=2026-01-01&end=2026-01-06&q=Tea&category=Food"
        )
        self.assertIn(b'name="start" value="2026-01-01"', filtered.data)
        self.assertIn(b'name="end" value="2026-01-06"', filtered.data)
        self.assertIn(b'name="q" value="Tea"', filtered.data)
        self.assertIn(b'name="category" value="Food"', filtered.data)
        self.assertIn(b'href="/view_expenses?q=Tea&amp;category=Food"', filtered.data)
        self.assertIn(
            b'href="/?period=custom&amp;start=2026-01-01&amp;end=2026-01-06"',
            filtered.data,
        )

    def test_legacy_report_and_drilldown_preserve_small_amount_after_large_refund(self):
        from decimal import Decimal

        from models import create_expense, get_user_by_username
        from overview import financial_overview

        self.sign_in(self.client, "report-precision")
        uid = get_user_by_username("report-precision")[0]
        for amount in ("1e300", "0.01", "-1e300"):
            create_expense(uid, "Fixture", amount, "2026-01-03", "")
        result = financial_overview(uid, "2026-01-01", "2026-01-31")
        self.assertEqual(result["expenses"], Decimal("0.01"))
        self.assertEqual(result["cash_flow"], Decimal("-0.01"))
        self.assertEqual(result["categories"], [("Fixture", Decimal("0.01"))])
        self.assertEqual(result["trend"][0][3][1], (Decimal("0.01"), 100.0))
        page = self.client.get("/?period=custom&start=2026-01-01&end=2026-01-31")
        self.assertIn(b"-$0.01", page.data)
        details = self.client.get("/view_expenses?start=2026-01-01&end=2026-01-31")
        self.assertRegex(
            details.data, rb"Net expenses matching filters</strong>\s+\$0\.01"
        )

    def test_category_drilldown_keeps_refunds_and_matches_category_exactly(self):
        from html import unescape

        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "category-owner")
        other = self.app.test_client()
        self.sign_in(other, "category-other")
        uid = get_user_by_username("category-owner")[0]
        outsider = get_user_by_username("category-other")[0]
        for category, amount, day, description in (
            ("Food & tea", "30.10", "2026-01-02", "Purchase fixture"),
            ("Food & tea", "-5.35", "2026-01-06", "Refund fixture"),
            ("Food & tea extra", "41", "2026-01-08", "Different category"),
            ("Food & tea", "72", "2026-02-01", "Outside date"),
        ):
            create_expense(uid, category, amount, day, description)
        create_expense(outsider, "Food & tea", "123", "2026-01-03", "Outside account")
        report = self.client.get("/?period=custom&start=2026-01-01&end=2026-01-31")
        self.assertIn(b"$24.75", report.data)
        self.assertIn(b"$65.75", report.data)
        link = re.search(
            r'href="([^"]+category=[^"]+)">Food &amp; tea</a>',
            report.get_data(as_text=True),
        )
        self.assertIsNotNone(link)
        records = self.client.get(unescape(link[1]))
        self.assertIn(b"2 records", records.data)
        self.assertIn(b"$24.75", records.data)
        self.assertIn(b"Purchase fixture", records.data)
        self.assertIn(b"Refund fixture", records.data)
        self.assertNotIn(b"Outside", records.data)
        self.assertNotIn(b"Different category", records.data)

    def test_monthly_drilldown_clips_first_and_last_month(self):
        from models import create_expense, create_income, get_user_by_username

        self.sign_in(self.client, "monthly-links")
        uid = get_user_by_username("monthly-links")[0]
        create_expense(uid, "Before start", "99", "2024-02-14", "")
        create_expense(uid, "Leap day purchase", "2.50", "2024-02-29", "")
        create_expense(uid, "March purchase", "7.00", "2024-03-10", "")
        create_income(uid, "March pay", "15.00", "2024-03-10")
        create_income(uid, "After end", "99", "2024-03-11")
        report = self.client.get("/?period=custom&start=2024-02-15&end=2024-03-10")
        self.assertEqual(report.status_code, 200)
        for ledger in ("expenses", "income"):
            for start, end in (
                ("2024-02-15", "2024-02-29"),
                ("2024-03-01", "2024-03-10"),
            ):
                self.assertIn(
                    f"/view_{ledger}?start={start}&amp;end={end}".encode(), report.data
                )
        self.assertIn(b"Expenses for 2024-02", report.data)
        feb = self.client.get("/view_expenses?start=2024-02-15&end=2024-02-29").data
        self.assertIn(b"Leap day purchase", feb)
        self.assertNotIn(b"Before start", feb)
        self.assertNotIn(b"March purchase", feb)
        march = self.client.get("/view_income?start=2024-03-01&end=2024-03-10").data
        self.assertIn(b"March pay", march)
        self.assertNotIn(b"After end", march)

    def test_expense_search_and_page_boundary(self):
        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "page-owner")
        other = self.app.test_client()
        self.sign_in(other, "page-other")
        uid = get_user_by_username("page-owner")[0]
        outsider = get_user_by_username("page-other")[0]
        for number in range(41):
            create_expense(
                uid, "Rail", "2.50", "2026-01-01", f"Search fixture {number:02}"
            )
        create_expense(outsider, "Rail", "2.50", "2026-01-01", "Search fixture outside")
        first = self.client.get("/view_expenses?q=search+fixture").data
        second = self.client.get("/view_expenses?q=search+fixture&page=2").data
        self.assertIn(b"Page 1 of 2", first)
        self.assertIn(b"Search fixture 40", first)
        self.assertNotIn(b"Search fixture 00", first)
        self.assertIn(b"Search fixture 00", second)
        self.assertNotIn(b"Search fixture outside", first + second)
        self.assertIn(
            b"No expenses match your search",
            self.client.get("/view_expenses?q=%25").data,
        )

    def test_spending_reference_shows_latest_expense_including_zero(self):
        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "first-account")
        other = self.app.test_client()
        self.sign_in(other, "second-account")
        first = get_user_by_username("first-account")[0]
        second = get_user_by_username("second-account")[0]
        self.assertIn(b"Record an expense", self.client.get("/recommend_savings").data)
        create_expense(first, "Fixture", "4.20", "2026-01-02", "")
        create_expense(first, "Fixture", "0", "2026-01-02", "")
        create_expense(first, "Fixture", "30", "2026-01-01", "")
        create_expense(second, "Fixture", "78.15", "2026-01-03", "")
        page = self.client.get("/recommend_savings")
        self.assertIn(b"$0.00", page.data)
        self.assertIn(b"2026-01-02", page.data)
        self.assertNotIn(b"78.15", page.data)

    def test_analytics_reports_invalid_legacy_rows_without_changing_them(self):
        self.sign_in(self.client, "test-account")
        with self.client.session_transaction() as session:
            user_id = session["user_id"]
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(
                "INSERT INTO expenses (user_id, category, amount, date) VALUES (?, ?, ?, ?)",
                (user_id, "Legacy fixture", 5, "invalid-date"),
            )
        response = self.client.get("/predict_expenses")
        self.assertEqual(response.status_code, 422)
        self.assertIn(b"Expense analytics unavailable", response.data)
        self.assertIn(b"invalid-date", self.client.get("/view_expenses").data)

    def test_forecast_uses_only_closed_months_from_signed_in_account(self):
        from datetime import date

        from forecast import MIN_HISTORY, month_index, month_label
        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "forecast-owner")
        other = self.app.test_client()
        self.sign_in(other, "forecast-other")
        uid = get_user_by_username("forecast-owner")[0]
        outsider = get_user_by_username("forecast-other")[0]
        today = date.today()
        current = month_index(today)
        self.assertIn(b"More history needed", self.client.get("/predict_expenses").data)
        for month in range(current - MIN_HISTORY, current):
            create_expense(uid, "Fixture", "37.50", month_label(month) + "-01", "")
            create_expense(
                outsider, "Unrelated", "1000000", month_label(month) + "-01", ""
            )
        create_expense(uid, "Open month", "9000000", today.isoformat(), "")
        page = self.client.get("/predict_expenses")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"expenseChart", page.data)
        self.assertIn(b"width: 100.00%", page.data)
        self.assertIn(b"The baseline had zero error.", page.data)
        self.assertNotIn(b"cdn.jsdelivr.net/npm/chart.js", page.data)
        self.assertIn(b"$37.50", page.data)
        self.assertIn(
            f"Its estimate for {month_label(current + 1)} is $37.50.".encode(),
            page.data,
        )
        self.assertIn(month_label(current + 1).encode(), page.data)
        target = month_label(current + 1)
        for adjustment, expected in (("12.50", b"$50.00"), ("-40.00", b"-$2.50")):
            response = self.submit(
                self.client,
                "/predict_expenses",
                {"adjustment": adjustment, "target": target},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Adjusted estimate", response.data)
            self.assertIn(expected, response.data)
        invalid = self.submit(
            self.client, "/predict_expenses", {"adjustment": "12.345", "target": target}
        )
        self.assertEqual(invalid.status_code, 400)
        stale = self.submit(
            self.client,
            "/predict_expenses",
            {"adjustment": "10", "target": month_label(current)},
        )
        self.assertEqual(stale.status_code, 400)
        self.assertNotIn(
            b"Adjusted estimate", self.client.get("/predict_expenses").data
        )
        with closing(sqlite3.connect(self.db_path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM expenses WHERE user_id = ?", (uid,)
                ).fetchone()[0],
                MIN_HISTORY + 1,
            )
        self.assertNotIn(b"9000000", page.data)
        self.assertNotIn(b"1000000", page.data)

    def test_migrated_large_amount_and_refund_preserve_one_cent(self):
        from minor_unit_rehearsal import migrate_backup
        from models import init_db

        self.sign_in(self.client, "exact-boundary")
        migrated = self.db_path.with_name("exact.sqlite")
        migrate_backup(self.db_path, migrated, scale=2)
        self.enterContext(patch.dict(os.environ, FINANCE_DB_PATH=str(migrated)))
        init_db()
        entry = {"category": "Precision fixture", "date": "2026-01-02"}
        for amount in ("9007199254740992.01", "-9007199254740992.00"):
            response = self.submit(
                self.client, "/add_expense", {**entry, "amount": amount}
            )
            self.assertEqual(response.status_code, 302)
        with closing(sqlite3.connect(migrated)) as db:
            self.assertEqual(
                db.execute("SELECT amount_minor FROM expenses ORDER BY id").fetchall(),
                [(900719925474099201,), (-900719925474099200,)],
            )
        view = self.client.get("/view_expenses")
        self.assertIn(b"$9,007,199,254,740,992.01", view.data)
        report = self.client.get("/?period=custom&start=2026-01-01&end=2026-01-31")
        self.assertEqual(report.status_code, 200)
        self.assertIn(b"$0.01", report.data)
        self.assertIn(b"-$0.01", report.data)

    def test_migrated_minor_unit_ledger_through_app_routes(self):
        from datetime import date
        from decimal import Decimal

        from forecast import MIN_HISTORY, forecast_for_user, month_index, month_label
        from minor_unit_rehearsal import migrate_backup
        from ml_model import monthly_expenses
        from models import create_expense, get_user_by_username, init_db

        self.sign_in(self.client, "integer-owner")
        other = self.app.test_client()
        self.sign_in(other, "integer-other")
        owner = get_user_by_username("integer-owner")[0]
        outsider = get_user_by_username("integer-other")[0]
        today = date.today()
        current = month_index(today)
        for month in range(current - MIN_HISTORY, current):
            day = month_label(month) + "-01"
            for amount in ("0.10", "0.20", "-0.05"):
                create_expense(owner, "Migrated fixture", amount, day, "")
            create_expense(outsider, "Other fixture", "999.99", day, "")
        migrated = self.db_path.with_name("minor.sqlite")
        migrate_backup(self.db_path, migrated, scale=2)
        self.enterContext(patch.dict(os.environ, FINANCE_DB_PATH=str(migrated)))
        init_db()

        report_day = today.isoformat()
        expense = {"category": "Exact expense", "amount": "0.10", "date": report_day}
        income = {"source": "Exact income", "amount": "0.30", "date": report_day}
        for path, data in [("/add_expense", expense), ("/add_income", income)]:
            self.assertEqual(self.submit(self.client, path, data).status_code, 302)
        with closing(sqlite3.connect(migrated)) as db:
            expense_id = db.execute(
                "SELECT id FROM expenses WHERE category = 'Exact expense'"
            ).fetchone()[0]
            income_id = db.execute("SELECT id FROM income").fetchone()[0]

        for path, view, data, updated in [
            (f"/expenses/{expense_id}/edit", "/view_expenses", expense, "0.20"),
            (f"/income/{income_id}/edit", "/view_income", income, "0.45"),
        ]:
            self.assertIn(path.encode(), self.client.get(view).data)
            self.assertEqual(other.get(path).status_code, 404)
            self.assertEqual(
                self.submit(self.client, path, {**data, "amount": updated}).status_code,
                302,
            )
            self.assertIn(f"${updated}".encode(), self.client.get(view).data)
            for invalid in ("0.2001", "92233720368547758.08"):
                self.assertEqual(
                    self.submit(
                        self.client, path, {**data, "amount": invalid}
                    ).status_code,
                    400,
                )

        goal = {"goal": "Exact goal", "target_amount": "1.23", "current_amount": "0.10"}
        reminder = {
            "category": "Exact reminder",
            "amount": "0.70",
            "frequency": "monthly",
            "next_due_date": report_day,
        }
        for path, data in [
            ("/add_goal", goal),
            ("/goals/1/edit", {**goal, "current_amount": "0.25"}),
            ("/recurring/add", reminder),
            ("/recurring/1/edit", {**reminder, "amount": "0.80"}),
        ]:
            self.assertEqual(self.submit(self.client, path, data).status_code, 302)

        with closing(sqlite3.connect(migrated)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT amount_minor, typeof(amount_minor) FROM expenses WHERE id = ?",
                    (expense_id,),
                ).fetchone(),
                (20, "integer"),
            )
            self.assertEqual(
                db.execute("SELECT amount_minor FROM income").fetchone(), (45,)
            )
            self.assertEqual(
                db.execute(
                    "SELECT target_amount_minor, current_amount_minor FROM goals"
                ).fetchone(),
                (123, 25),
            )
            self.assertEqual(
                db.execute("SELECT amount_minor FROM recurring_expenses").fetchone(),
                (80,),
            )

        report = self.client.get(f"/?period=custom&start={report_day}&end={report_day}")
        self.assertEqual(report.status_code, 200)
        for value in (b"$0.20", b"$0.45", b"$0.25"):
            self.assertIn(value, report.data)
        self.assertIn(b"$0.20", self.client.get("/recommend_savings").data)
        self.assertIn(b"$0.25", self.client.get("/view_goals").data)
        self.assertIn(b"$0.80", self.client.get("/recurring").data)
        self.assertEqual(monthly_expenses(owner)["amount"].iloc[-2], 0.25)

        forecast, count = forecast_for_user(owner, today)
        self.assertEqual(count, MIN_HISTORY)
        self.assertEqual(forecast.amount, Decimal("0.25"))
        self.assertTrue(
            all(amount == Decimal("0.25") for _, amount in forecast.history)
        )
        prediction = self.client.get("/predict_expenses")
        self.assertEqual(prediction.status_code, 200)
        self.assertIn(
            f"Its estimate for {month_label(current + 1)} is $0.25.".encode(),
            prediction.data,
        )

    def test_monthly_anomalies_preserve_gaps_and_large_offsetting_amounts(self):
        from ml_model import monthly_expenses
        from models import create_expense, get_user_by_username

        self.sign_in(self.client, "monthly-stream")
        uid = get_user_by_username("monthly-stream")[0]
        for amount in ("1e300", "0.01", "-1e300"):
            create_expense(uid, "Fixture", amount, "2024-01-15", "Ignored description")
        create_expense(uid, "Fixture", "-0.25", "2024-03-01", "")
        result = monthly_expenses(uid)
        self.assertEqual(
            result.index.strftime("%Y-%m-%d").tolist(),
            [
                "2024-01-31",
                "2024-02-29",
                "2024-03-31",
            ],
        )
        self.assertEqual(result["amount"].tolist(), [0.01, 0.0, -0.25])

    def test_autoencoder_rejects_overlapping_requests_and_recovers(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from ml_model import InvalidExpenseHistory

        second = self.app.test_client()
        self.sign_in(self.client, "analysis-first")
        self.sign_in(second, "analysis-second")
        entered, finish = Event(), Event()
        endpoint = "/detect_anomalies_autoencoder"

        def simulate_analysis(_):
            entered.set()
            if not finish.wait(timeout=10):
                raise TimeoutError("Test did not release the analysis")
            raise InvalidExpenseHistory

        with (
            patch(
                "app.detect_anomalies_autoencoder", side_effect=simulate_analysis
            ) as analyze,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            active = pool.submit(self.client.get, endpoint)
            try:
                self.assertTrue(entered.wait(timeout=5))
                busy = second.get(endpoint)
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.headers["Retry-After"], "5")
                self.assertIn(b"Autoencoder analysis is busy", busy.data)
                self.assertEqual(second.get("/").status_code, 200)
                analyze.assert_called_once()
            finally:
                finish.set()
            self.assertEqual(active.result(timeout=5).status_code, 422)
        self.assertEqual(second.get(endpoint).status_code, 200)
        self.assertEqual(second.get(endpoint).status_code, 200)

    def test_autoencoder_cache_reuses_history_and_retrains_after_changes(self):
        import numpy as np
        import pandas as pd

        from ml_model import _autoencoder_flags, detect_anomalies_autoencoder

        class FixtureScaler:
            def transform(self, frame):
                return frame.to_numpy()

        class FixtureModel:
            def predict(self, values, *, verbose):
                return np.zeros_like(values)

        _autoencoder_flags.cache_clear()
        self.addCleanup(_autoencoder_flags.cache_clear)
        data = pd.DataFrame(
            {"amount": [1.0, 3.0]},
            index=pd.date_range("2026-01-31", periods=2, freq="ME"),
        )
        with (
            patch("ml_model.monthly_expenses", side_effect=lambda _: data.copy()),
            patch(
                "ml_model._train_autoencoder",
                return_value=(FixtureModel(), FixtureScaler()),
            ) as train,
        ):
            self.assertEqual(detect_anomalies_autoencoder(1)["amount"].tolist(), [3.0])
            self.assertEqual(detect_anomalies_autoencoder(1)["amount"].tolist(), [3.0])
            self.assertEqual(train.call_count, 1)
            detect_anomalies_autoencoder(2)
            self.assertEqual(train.call_count, 2)
            data.iloc[0, 0] = 4.0
            self.assertEqual(detect_anomalies_autoencoder(1)["amount"].tolist(), [4.0])
            self.assertEqual(train.call_count, 3)

    @unittest.skipUnless(
        os.environ.get("FINANCE_TEST_ML") == "1", "requires TensorFlow runtime"
    )
    def test_tensorflow_analytics_run_with_synthetic_history(self):
        from ml_model import monthly_expenses

        self.sign_in(self.client, "test-account")
        for month, amount in enumerate(("2", "4", "3"), start=1):
            self.submit(
                self.client,
                "/add_expense",
                {
                    "amount": amount,
                    "category": "Travel",
                    "date": f"2026-{month:02}-01",
                    "description": "train ticket",
                },
            )
        with patch("ml_model.monthly_expenses", wraps=monthly_expenses) as history:
            self.assertEqual(
                self.client.get("/detect_anomalies_autoencoder").status_code, 200
            )
            history.assert_called_once()


if __name__ == "__main__":
    unittest.main()
