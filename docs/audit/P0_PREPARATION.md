# P0 containment and monetary migration preparation

## PF-001 — Public repository data containment

The public main tree at 66f4cb5 still tracks two SQLite database paths. The maintenance tree at 9756e16 contains neither. The verification used only Git tree paths. Merging the maintenance branch cannot remove copies in prior revisions or elsewhere.

Owner decisions for containment: identify affected data and copies in a restricted environment, decide whether to restrict repository access, revoke or rotate affected credentials where applicable, and document who will handle provider-side retention and any history action. Keep incident details and ledger contents in a restricted channel. Verify the chosen containment actions against the affected locations.

## PF-002/PF-003 — Exact amounts and legacy reconciliation

The current schema stores expenses, income, recurring expenses, and both goal amounts with SQLite REAL affinity. The overview converts values to Decimal after reading them, which improves summation but cannot recover digits lost during storage. With a disposable database initialized by the app, SQLite SUM returned 0.30000000000000004 for 0.10 plus 0.20 and the overview returned exactly 0.30. In the same fixture, SQLite stored 9007199254740992.01 as 9007199254740992.0. The large amount was inserted at the storage layer to isolate SQLite behavior.

Before migration, confirm the ledger currency or currencies, scale, supported signs by field, maximum per-row amount and aggregate limits. Proposed initial rule: parse new input as Decimal, accept exactly representable values in the selected minor unit, and report legacy values needing a rounding decision. Preserve expense refunds and validate goal amounts independently. Select and document an explicit tie-breaking rule if historical rounding is approved.

Rehearse on synthetic data and then on an authorized, protected read-only backup:

1. Build a separate target database with exact integer minor units. Check row IDs, foreign keys, indexes, signs, zero values, and overflow. Keep the source backup immutable.
2. Reconcile exact totals by account, month, and table, including refund and goal progress cases. Check for missing rows and report nonrepresentable values separately from automatically convertible values. Keep raw exceptions in the protected environment.
3. Verify that failure before cutover leaves the source usable. Test restoration and reconcile the restored totals. Define how writes made after cutover would be recovered before calling rollback ready.

This preparation does not choose a currency, authorize rounding existing entries, or schedule a cutover.

## Synthetic rehearsal results

The offline rehearsal takes a SQLite snapshot and an explicit scale, then creates a new database with integer columns suffixed by _minor. Use the rehearsal only with disposable fixtures. The app recognizes a migrated database when its monetary metadata specifies scale 2. Run:

    python -m unittest discover -s tests -p test_minor_unit_rehearsal.py -v

At scale 2, expenses 0.10 plus 0.20 minus a 0.05 refund produce exactly 25 minor units. The next month totals 0, and a separate account totals 101. Fixtures also exercise income, both goal amounts, and recurring expenses. Restoration into a fresh file matches the complete logical dump of the source and passes SQLite integrity checks. Fractional minor units and out-of-range amounts abort without leaving a destination; the backup remains usable.

Conversion uses the decimal rendering of each stored REAL value. Digits already lost to REAL storage are unrecoverable from the snapshot alone. Before rollout, resolve currency metadata and aggregate bounds, and validate backup and cutover against an authorized staging copy.

## App integration rehearsal

The app selects the amount representation per database. A database with no monetary metadata uses its existing schema. For a migrated database, writes store integer minor units and reject fractional minor units or signed 64-bit overflow. Reads decode to Decimal for the overview and spending forecast. Model and chart interfaces that require floating point convert after monthly aggregation or at rendering.

The app uses two decimal places in its existing forms and displays, so startup rejects a migrated database with any other scale. Point FINANCE_DB_PATH only at the disposable migrated copy for rehearsal. Startup does not migrate a database.

The integration test runs through the Flask forms using a migrated fixture. It verifies expense and income edits, ownership, goal and reminder updates, overview totals, and the forecast over closed months. Run:

    python -m unittest discover -s tests -k migrated_minor -v

## Read-only preflight

Before creating a migrated copy, call inspect_backup(snapshot, scale=2) from minor_unit_rehearsal.py. The snapshot is opened read-only and checked for SQLite integrity and foreign keys. Each monetary column reports its accepted field count, rejected field counts by cause, and the accepted subtotal in integer minor units. A subtotal is partial when the column has any rejected values. Goal amounts are counted independently. Reports contain no row IDs or original amount values.

The synthetic tests verify that multiple simultaneous failure causes are reported, that the snapshot bytes remain identical, and that each clean column's subtotal and count match the migrated database. This is a column-level check. Account-level and month-level reconciliation remain separate from this report.

## Reconciliation by account and month

Migration now compares row count and exact minor-unit totals before and after conversion within the same transaction. Expenses and income group by transaction month; recurring expenses group by next due month; goal target and current balances group separately by account. Unparseable ledger dates prevent reconciliation and abort the destination. Sums use Python integers, avoiding SQLite aggregate overflow.

For two existing disposable snapshots, call reconcile_migration(backup, migrated, scale=2). An empty dictionary indicates matching groups. Differences show before and after counts and totals keyed by table, column, account ID, and month, so keep the result with the protected snapshots. This verifies grouped totals and counts. Offset changes within one group can still cancel out.

### Record-level reconciliation

Migration checks each record's stored minor units against the conversion before removing the legacy columns. For a follow-up comparison of disposable snapshots, call reconcile_migration_rows(backup, migrated, scale=2). It compares IDs, account ownership, full dates, monetary columns, and the financial tables' labels, descriptions, and recurrence frequency. It returns differing IDs by table, including added or missing records. Keep the output with the protected snapshots. Account credentials and profile data are outside this comparison.

The regression fixture moves two units between records in one account and month, keeping the count and total constant. Group reconciliation remains clean for expenses, while the record check identifies both affected IDs.

### Monetary input policy for migrated ledgers

The live form supports two decimal places. The accepted scale-2 range is -92233720368547758.08 to 92233720368547758.07, subject to each field's existing sign constraints. Expense refunds may be negative. Inputs are accepted only when they represent an exact number of minor units. Trailing zeroes are harmless and nonzero sub-unit digits are rejected. Conversion and decoding are independent of ambient Decimal precision. Legacy ledgers continue to use their existing REAL schema. The staging rehearsal does not select a production currency or authorize rounding historical values.

### Publishing a verified snapshot

Migration and restore build and verify a standalone database in a temporary directory next to the destination. Publication requires a filesystem that supports same-volume hard links (such as NTFS). An existing destination is preserved, including one created by a competing process during verification. A process killed before publication may leave a private .ledger-stage-* directory for an operator to inspect and remove. The final path stays absent. This rehearsal tests process interruption, not filesystem failure or power-loss durability.

The migration streams the original and migrated rows in ID order from two connections. It pins the source read transaction before creating the copy, so reconciliation uses exactly that snapshot even if a concurrent WAL writer commits afterward. Use a disposable snapshot as the source. A long-lived source read can retain WAL frames or delay writers on rollback-journal databases. Account/month totals still allocate per group.

In a local Windows rehearsal with 25,000 synthetic expenses, Python allocations tracked by tracemalloc peaked at 6.73 MiB before streaming and 0.12 MiB afterward. Single-run migration time was 3.61 s and 3.34 s respectively. Native SQLite memory and production load were outside this measurement.

### Read-only command-line checks

Run these commands from the repository with disposable, stable snapshots:

    python -m minor_unit_rehearsal inspect "fixture.sqlite" --scale 2
    python -m minor_unit_rehearsal reconcile "fixture.sqlite" "migrated.sqlite" --scale 2

The JSON contains counts only. The CLI exit codes are 0 for a clean check, 1 for rejected fields or differing records, and 2 when verification cannot complete. Error reports omit file paths and raw exception text. The command does not create, migrate or restore a file.
