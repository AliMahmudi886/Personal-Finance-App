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
