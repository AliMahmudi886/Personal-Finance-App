import json
import os
import sqlite3
from contextlib import closing, contextmanager
from decimal import Context, Decimal, InvalidOperation, localcontext
from hashlib import sha256

from minor_unit_rehearsal import from_minor_units, to_minor_units

# Covers the exponent range of finite SQLite REAL values, plus room for sums.
LEDGER_SUM_PRECISION = 660


# Create a new SQLite database connection
def create_connection():
    conn = sqlite3.connect(
        os.environ.get("FINANCE_DB_PATH", "personal_finance.db"), timeout=15
    )
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def _ledger_write():
    with closing(create_connection()) as connection, connection:
        # Wait for the writer slot before reading metadata or changing any rows.
        connection.execute("BEGIN IMMEDIATE")
        yield connection


class LedgerAmounts:
    def __init__(self, connection):
        has_metadata = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'monetary_metadata'"
        ).fetchone()
        self.integer = bool(has_metadata)
        if self.integer:
            metadata = connection.execute(
                "SELECT scale FROM monetary_metadata WHERE id = 1"
            ).fetchone()
            if metadata != (2,):
                raise ValueError("The app requires a two-decimal minor-unit ledger")

    def column(self, name="amount"):
        return f"{name}_minor" if self.integer else name

    def encode(self, value):
        return to_minor_units(value, 2) if self.integer else value

    def decode(self, value):
        return from_minor_units(value, 2) if self.integer else value

    def rows(self, records, *positions):
        for record in records:
            yield tuple(
                self.decode(value) if index in positions else value
                for index, value in enumerate(record)
            )

    def first(self, cursor, *positions):
        return next(self.rows(cursor, *positions), None)


class SubmissionConflict(ValueError):
    pass


_INCOME_PAGE_INDEX = (
    "CREATE INDEX IF NOT EXISTS income_user_date_idx ON income (user_id, date, id)"
)


# Initialize the database
def init_db():
    with closing(create_connection()) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transaction_submissions (
                user_id INTEGER NOT NULL REFERENCES users(id),
                kind TEXT NOT NULL CHECK (kind IN ('expenses', 'income')),
                submission_id TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                PRIMARY KEY (user_id, kind, submission_id)
            )
        """)
        if LedgerAmounts(conn).integer:
            conn.execute(_INCOME_PAGE_INDEX)
            return
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                profile_image TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                date TEXT NOT NULL,
                description TEXT,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                goal TEXT NOT NULL,
                target_amount REAL NOT NULL,
                current_amount REAL NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS income (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                source TEXT NOT NULL,
                amount REAL NOT NULL,
                date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS recurring_expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                frequency TEXT NOT NULL, -- e.g., daily, weekly, monthly
                next_due_date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS expenses_user_date_idx ON expenses (user_id, date)"
        )
        conn.execute(_INCOME_PAGE_INDEX)
        conn.execute("CREATE INDEX IF NOT EXISTS goals_user_idx ON goals (user_id)")
    ensure_column("users", "profile_image")
    ensure_column("expenses", "description")


def ensure_column(table, column):
    # Only internal schema identifiers are passed here.
    with closing(create_connection()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")


def get_user_by_username(username):
    conn = create_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cur.fetchone()
    conn.close()
    return user


def create_user(username, password):
    try:
        with closing(create_connection()) as conn, conn:
            conn.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, password),
            )
    except sqlite3.IntegrityError:
        return False
    return True


def _save_transaction(
    connection,
    table,
    label_column,
    user_id,
    label,
    amount,
    date,
    *,
    description=None,
    record_id=None,
    submission_id=None,
):
    money = LedgerAmounts(connection)
    fields = {label_column: label, money.column(): money.encode(amount), "date": date}
    if table == "expenses":
        fields["description"] = description
    if record_id is None and submission_id is not None:
        digest = sha256(
            json.dumps(
                (label, str(amount), date, description), ensure_ascii=True
            ).encode("ascii")
        ).hexdigest()
        key = (user_id, table, submission_id)
        receipt = connection.execute(
            "SELECT payload_hash FROM transaction_submissions "
            "WHERE user_id = ? AND kind = ? AND submission_id = ?",
            key,
        ).fetchone()
        if receipt is not None:
            if receipt[0] != digest:
                raise SubmissionConflict
            return "replayed"
        connection.execute(
            "INSERT INTO transaction_submissions VALUES (?, ?, ?, ?)", (*key, digest)
        )
    if record_id is None:
        fields["user_id"] = user_id
        placeholders = ", ".join("?" for _ in fields)
        connection.execute(
            f"INSERT INTO {table} ({', '.join(fields)}) VALUES ({placeholders})",
            tuple(fields.values()),
        )
        return True
    assignments = ", ".join(f"{name} = ?" for name in fields)
    cursor = connection.execute(
        f"UPDATE {table} SET {assignments} WHERE user_id = ? AND id = ?",
        (*fields.values(), user_id, record_id),
    )
    return cursor.rowcount == 1


def create_income(user_id, source, amount, date, *, record_id=None, submission_id=None):
    with _ledger_write() as conn:
        return _save_transaction(
            conn,
            "income",
            "source",
            user_id,
            source,
            amount,
            date,
            record_id=record_id,
            submission_id=submission_id,
        )


def _ledger_page_filter(user_id, start, end):
    if start is None:
        return "WHERE user_id = ?", [user_id]
    return "WHERE user_id = ? AND date BETWEEN ? AND ?", [
        user_id,
        start.isoformat(),
        end.isoformat(),
    ]


def _ledger_page_totals(db, money, table, where, values):
    if len(values) == 1:
        count = db.execute(f"SELECT count(*) FROM {table} {where}", values).fetchone()[
            0
        ]
        return count, None
    count, subtotal = 0, Decimal(0)
    rows = db.execute(f"SELECT {money.column()} FROM {table} {where}", values)
    with localcontext(Context(prec=LEDGER_SUM_PRECISION)):
        for count, (value,) in enumerate(rows, start=1):
            if subtotal is None:
                continue
            try:
                amount = Decimal(str(money.decode(value)))
                subtotal = subtotal + amount if amount.is_finite() else None
            except InvalidOperation:
                subtotal = None
    return count, subtotal


def get_income_page(user_id, page, *, start=None, end=None):
    size = 40
    where, values = _ledger_page_filter(user_id, start, end)
    with closing(create_connection()) as db:
        db.execute("BEGIN")
        money = LedgerAmounts(db)
        total, subtotal = _ledger_page_totals(db, money, "income", where, values)
        pages = max(1, (total + size - 1) // size)
        page = min(page, pages)
        rows = list(
            money.rows(
                db.execute(
                    f"SELECT id, user_id, source, {money.column()}, date FROM income "
                    f"{where} ORDER BY date DESC, id DESC LIMIT ? OFFSET ?",
                    (*values, size, (page - 1) * size),
                ),
                3,
            )
        )
    return rows, page, pages, total, subtotal


def get_expenses_fortbl_by_user_id(user_id):
    with closing(create_connection()) as conn:
        money = LedgerAmounts(conn)
        rows = conn.execute(
            f"SELECT id, user_id, category, {money.column()}, date, description "
            "FROM expenses WHERE user_id = ?",
            (user_id,),
        )
        return list(money.rows(rows, 3))


def create_expense(
    user_id, category, amount, date, description, *, record_id=None, submission_id=None
):
    with _ledger_write() as conn:
        return _save_transaction(
            conn,
            "expenses",
            "category",
            user_id,
            category,
            amount,
            date,
            description=description,
            record_id=record_id,
            submission_id=submission_id,
        )


def get_expense_entry(user_id, record_id):
    with closing(create_connection()) as conn:
        money = LedgerAmounts(conn)
        return money.first(
            conn.execute(
                f"SELECT category, {money.column()}, date, description FROM expenses WHERE user_id = ? AND id = ?",
                (user_id, record_id),
            ),
            1,
        )


def get_income_entry(user_id, record_id):
    with closing(create_connection()) as conn:
        money = LedgerAmounts(conn)
        return money.first(
            conn.execute(
                f"SELECT source, {money.column()}, date FROM income WHERE user_id = ? AND id = ?",
                (user_id, record_id),
            ),
            1,
        )


def get_goals_by_user_id(user_id):
    with closing(create_connection()) as conn:
        money = LedgerAmounts(conn)
        rows = conn.execute(
            f"SELECT id, user_id, goal, {money.column('target_amount')}, {money.column('current_amount')} "
            "FROM goals WHERE user_id = ?",
            (user_id,),
        )
        return list(money.rows(rows, 3, 4))


def create_goal(user_id, goal, target_amount, current_amount):
    with _ledger_write() as conn:
        money = LedgerAmounts(conn)
        conn.execute(
            f"""
            INSERT INTO goals (user_id, goal, {money.column("target_amount")}, {money.column("current_amount")})
            VALUES (?, ?, ?, ?)
            """,
            (user_id, goal, money.encode(target_amount), money.encode(current_amount)),
        )


def get_user_by_id(user_id):
    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, username, profile_image FROM users WHERE id = ?", (user_id,)
    )
    user = cursor.fetchone()
    conn.close()

    if user:
        return {"id": user[0], "username": user[1], "profile_image": user[2]}
    return None


def update_user_profile(user_id, username, password=None, profile_image=None):
    with closing(create_connection()) as conn, conn:
        if password and profile_image:
            conn.execute(
                """
                UPDATE users
                SET username = ?, password = ?, profile_image = ?
                WHERE id = ?
            """,
                (username, password, profile_image, user_id),
            )
        elif password:
            conn.execute(
                """
                UPDATE users
                SET username = ?, password = ?
                WHERE id = ?
            """,
                (username, password, user_id),
            )
        elif profile_image:
            conn.execute(
                """
                UPDATE users
                SET username = ?, profile_image = ?
                WHERE id = ?
            """,
                (username, profile_image, user_id),
            )
        else:
            conn.execute(
                """
                UPDATE users
                SET username = ?
                WHERE id = ?
            """,
                (username, user_id),
            )


def expense_history(
    connection, user_id, *, include_description=False, recent_limit=None
):
    money = LedgerAmounts(connection)
    description = ", description" if include_description else ""
    if recent_limit is None:
        order_and_limit = "ORDER BY date, id"
        parameters = (user_id,)
    else:
        if include_description:
            description = ", substr(description, 1, 500)"
        order_and_limit = "ORDER BY date DESC, id DESC LIMIT ?"
        parameters = (user_id, recent_limit)
    rows = connection.execute(
        f"SELECT date, {money.column()}{description} FROM expenses WHERE user_id = ? {order_and_limit}",
        parameters,
    )
    return money.rows(rows, 1)


def get_expenses_by_user_id(user_id):
    with closing(create_connection()) as conn:
        return [
            {"date": date, "amount": amount}
            for date, amount in expense_history(conn, user_id)
        ]


def get_latest_expense(user_id):
    with closing(create_connection()) as conn:
        money = LedgerAmounts(conn)
        return money.first(
            conn.execute(
                f"SELECT date, {money.column()} FROM expenses WHERE user_id = ? ORDER BY date DESC, id DESC LIMIT 1",
                (user_id,),
            ),
            1,
        )


def get_expense_page(user_id, query, page, *, start=None, end=None, category=None):
    size = 40
    where, values = _ledger_page_filter(user_id, start, end)
    if category is not None:
        where += " AND category = ? COLLATE BINARY"
        values.append(category)
    if query:
        where += " AND (instr(lower(category), lower(?)) > 0 OR instr(lower(description), lower(?)) > 0)"
        values.extend((query, query))
    with closing(create_connection()) as db:
        db.execute("BEGIN")
        money = LedgerAmounts(db)
        total, subtotal = _ledger_page_totals(db, money, "expenses", where, values)
        pages = max(1, (total + size - 1) // size)
        page = min(page, pages)
        rows = db.execute(
            f"""SELECT id, user_id, category, {money.column()}, date, description FROM expenses {where}
                ORDER BY date DESC, id DESC LIMIT ? OFFSET ?""",
            (*values, size, (page - 1) * size),
        ).fetchall()
    return list(money.rows(rows, 3)), page, pages, total, subtotal


def get_goal(user_id, goal_id):
    with closing(create_connection()) as db:
        money = LedgerAmounts(db)
        return money.first(
            db.execute(
                f"SELECT goal, {money.column('target_amount')}, {money.column('current_amount')} "
                "FROM goals WHERE user_id = ? AND id = ?",
                (user_id, goal_id),
            ),
            1,
            2,
        )


def update_goal(user_id, goal_id, name, target, current):
    with _ledger_write() as db:
        money = LedgerAmounts(db)
        result = db.execute(
            f"UPDATE goals SET goal = ?, {money.column('target_amount')} = ?, "
            f"{money.column('current_amount')} = ? WHERE user_id = ? AND id = ?",
            (name, money.encode(target), money.encode(current), user_id, goal_id),
        )
        return result.rowcount == 1


def get_recurring_expenses(user_id):
    with closing(create_connection()) as db:
        money = LedgerAmounts(db)
        return list(
            money.rows(
                db.execute(
                    f"""SELECT id, category, {money.column()}, frequency, next_due_date FROM recurring_expenses
               WHERE user_id = ? ORDER BY next_due_date, id""",
                    (user_id,),
                ),
                2,
            )
        )


def get_recurring_expense(user_id, reminder_id):
    with closing(create_connection()) as db:
        money = LedgerAmounts(db)
        return money.first(
            db.execute(
                f"""SELECT category, {money.column()}, frequency, next_due_date FROM recurring_expenses
               WHERE user_id = ? AND id = ?""",
                (user_id, reminder_id),
            ),
            1,
        )


def save_recurring_expense(user_id, reminder_id, category, amount, frequency, due):
    with _ledger_write() as db:
        money = LedgerAmounts(db)
        fields = (category, money.encode(amount), frequency, due, user_id)
        if reminder_id is None:
            db.execute(
                f"""INSERT INTO recurring_expenses (category, {money.column()}, frequency, next_due_date, user_id)
                   VALUES (?, ?, ?, ?, ?)""",
                fields,
            )
            return True
        result = db.execute(
            f"""UPDATE recurring_expenses SET category = ?, {money.column()} = ?, frequency = ?, next_due_date = ?
               WHERE user_id = ? AND id = ?""",
            (*fields, reminder_id),
        )
        return result.rowcount == 1
