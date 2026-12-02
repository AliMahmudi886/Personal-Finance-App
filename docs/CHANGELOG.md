# Changelog

## Initial maintenance cycle

- Restored expense submission with descriptions and validated numeric and date input before new financial writes.
- Added fresh-schema initialization and configurable SQLite location.
- Required an environment-provided session key, added CSRF protection and made logout a protected POST.
- Made new profile images private and removed database files and generated caches from the maintenance branch tree.
- Fixed empty and short analytics paths, bounded clustering parameters and moved TensorFlow off the homepage request path.
- Added route and SQLite regression coverage, runtime pins and a repeatable quality workflow.

## Follow-up maintenance

- Show the latest recorded expense as a spending reference on the existing route.
- Index per-account expense, income and goal reads. Existing records and amount fields remain intact.

## Remediation milestones

- Added CI protection against tracking SQLite database files and sidecars. Documented the unresolved public main and historical exposure.
- Added user- and transaction-type-scoped submission receipts for expense and income creation. Receipt and ledger insert commit together. Replays return existing success, differing payloads return 409, and independent forms retain separate identities. Startup adds the receipt table to either supported schema without converting amounts. Browser clients with an old form must reload to obtain a submission identifier.
- Made minor-unit conversion independent of the caller's Decimal context and verified full SQLite bounds and a one-cent residual after a large offsetting refund.
- Publish migration and restore snapshots only after verification, preserving pre-existing destinations and keeping partial results away from the destination path on process interruption.
- Stream migration reconciliation against the same pinned SQLite snapshot used to create the target, reducing Python memory while preserving per-row checks.
- Added read-only migration inspection and reconciliation commands with counts-only JSON and explicit exit codes for automation.
- Paginated income history at 40 entries per page with stable date and ID ordering. A local Flask probe with 5,000 synthetic income entries returned 8,995 bytes on the first page and a 1.88 ms median across eight warm requests. SQLite used the user/date/ID index. The earlier unpaginated audit measured 538,356 bytes on a separate fixture with the same number of income entries.
- Linked the overview income and expense summaries to their exact date windows. Expense search and both pagers preserve the date range.
- Linked monthly cash-flow bars to income and expense entries, clipping each month to the selected report dates.
- Bound interactive clustering to 500 recent expenses, 500 description characters per row and 1,000 TF-IDF features. Both views explain the sampling scope. On a synthetic Windows fixture with 2,000 rows, one K-means run took 0.930 s before and 0.261 s after. The revised path took 0.234 s on a 50,000-row fixture while analyzing 500 rows. These are exploratory timings, not production latency guarantees.
- Reused the same monthly expense history for Autoencoder training and inference, removing a second history query. Training still runs synchronously.
- Limited interactive Autoencoder analysis to one request per WSGI process. Overlapping requests get HTTP 503 with Retry-After and a link to Isolation Forest. The slot is released on success and failure; other routes do not acquire this slot.
- Cached up to 16 Autoencoder history/flag pairs in process memory, scoped to ledger and owner. Dates or monthly totals changing cause recomputation; model weights are discarded. On one 24-month synthetic Windows fixture, the initial call with TensorFlow startup took 4.84 s and an identical repeat took 0.0053 s. Both returned the same anomaly rows.
- Stream monthly anomaly inputs without fetching descriptions or retaining all transactions as a DataFrame. Aggregate in Decimal before converting each month for the ML model; empty intervening months remain zero. A 50,000-row synthetic Windows run produced identical monthly totals, with Python allocation peak falling from 13.345 MiB to 0.124 MiB. Under tracemalloc, this single measurement took 0.370 s before and 0.877 s after. Native SQLite memory and production latency were not measured.
- Reuse the parsed date for adjacent same-day rows and bound parsed amount reuse to 256 values per scan. Two 50,000-row synthetic Windows fixtures produced identical monthly series. Median of five uninstrumented calls was 0.1312 s to 0.0724 s with repeated amounts and 0.1356 s to 0.1151 s with distinct amounts. Separate tracemalloc peaks were 0.1197 to 0.1211 MiB and 0.1196 to 0.2079 MiB respectively.
- Added a category spending breakdown with net refunds and exact category drill-down that preserves date range, search and pagination.
- Keep ledger date range, expense category/search and pagination when opening an edit form, cancelling it or saving changes.
- Added a shared date-range form to income and expense lists and a link back to the cash-flow report for the active period. Existing expense search and category state are kept when dates change.
- Show a Decimal subtotal across all matching pages when ledger filters are active. Expense refunds net against purchases. The subtotal and visible rows are read in the same SQLite snapshot; a malformed stored amount makes the subtotal unavailable without hiding the records.
- Unified Decimal precision for cash-flow reporting, filtered ledger subtotals and monthly anomaly preparation. The overview keeps small residuals after large offsetting values across metrics, chart labels and categories. Shared money formatting avoids rounding the magnitude before formatting.
- Redesigned the overview and guest welcome with a prominent net cash-flow hero, clearer primary actions, responsive financial cards and readable trend links. Verified the populated preview at desktop and mobile widths.
- Redesigned sign-in and registration with a responsive two-panel layout, and aligned profile, transaction forms, list empty states and forecast styling with the overview. Replaced the account dropdown with a native disclosure and exposed guest links directly.

- Removed the legacy fixed-header offset, unified page and sign-in spacing, and added dashboard navigation and category comparison bars.
