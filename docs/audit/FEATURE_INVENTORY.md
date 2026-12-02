# Feature inventory

Snapshot: maintenance branch at 369bf55. The active web application is Flask/Jinja, SQLite, Flask-WTF, bcrypt, Pillow, pandas/scikit-learn and optional TensorFlow analytics. Waitress is the documented WSGI server. Bootstrap and chart scripts use CDN assets. The browser sends form requests and receives server-rendered HTML.

| Module and routes | Workflow, storage and status |
|---|---|
| Home / overview / | Guest landing. Signed-in monthly, quarterly, yearly or custom cash-flow view over income and expenses, with recent rows and trends. Tested by Flask fixtures and large-history probe. |
| Register, sign in, sign out /register /login /logout | Local username and password, cookie session, CSRF, POST logout. Signup, login and stale session handling tested. No admin role, recovery or MFA exposed. |
| Google /login/google and /login/google/authorized | Explicit 503. Integration intentionally unavailable. |
| Expenses /add_expense /view_expenses /expenses/<id>/edit | Register purchase or negative refund, search category or description, 40-row paging and edit. Owner-scoped. No delete, audit history, import or idempotency key. |
| Income /add_income /view_income /income/<id>/edit | Add, list and edit owner-scoped income. List loads every row. |
| Goals /add_goal /view_goals /goals/<id>/edit | Add target, set saved amount, display progress. Saved amount is manual and independent of cash flow. |
| Reminders /recurring /recurring/add /recurring/<id>/edit | Manual amount/frequency/due-date records. Editing does not post an expense. No automatic posting or notification delivery verified. |
| Profile /profile /profile/image | Update username and password or upload an avatar. Private route, per-user files and existing-image fallback. Synthetic file tests passed. |
| Forecast /predict_expenses | Closed contiguous months, baseline, holdout statistics and a what-if adjustment. Adjustment is display-only. Integration and synthetic benchmark passed. |
| Anomalies /view_anomalies /detect_anomalies /detect_anomalies_autoencoder | Statistical detector, alias and experimental Autoencoder. TensorFlow and empty-data tests passed. Training runs synchronously. |
| Clustering /expense_clusters /expenses/clusters | Legacy default list and configurable list on the same cluster engine. Empty/invalid parameters covered. Requires text-bearing descriptions for useful output. Full browser workflow unverified. |
| Savings /recommend_savings | Latest expense shown as a reference, including zero. No savings optimization, transfer or auto-saving. |
| Migration, preflight, reconciliation and restore | Offline tools in minor_unit_rehearsal.py. Legacy REAL mode remains supported. Migrated mode uses scale 2 and signed SQLite integer storage. Verified on temporary fixtures. |
| Assets and legacy modules | Shared base, finance.css and form macros provide the active UI. Historical background assets and templates coexist with the current design. main.py, gui.py, database.py, analysis.py, recommendations.py and app/routes.py are outside the documented Flask entry. Desktop and legacy execution unverified. |

Data model: users, expenses, income, goals and recurring_expenses. The user foreign key represents tenancy. A tenancy is one login, with no separate financial-account entity. Dates are stored as calendar dates. The web app has HTML forms and routes, with no versioned JSON API or bank feed documented. Authenticated flows link back to overview; goals and reminders do not alter the cash ledger.

Absent workflows: financial accounts and balances, transfers, budget envelopes/categories taxonomy, transaction deletion/reversal history, bank import, CSV export, pending/cleared reconciliation, currencies and exchange rates, net worth, household sharing, and scheduled posting. Their financial invariants are not applicable until those features exist.
