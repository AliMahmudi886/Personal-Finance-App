# Scoring details

Score is an engineering assessment at commit 369bf55, with the supplied category weights. Missing evidence limits scores. Measurements and findings are in the main report and bug register.

| Category | Points | Evidence and deductions | Improvement |
|---|---:|---|---|
| Financial Logic & Accuracy | 12 / 20 | Integer fixture reconciles refunds, edits, income and cash flow, but legacy REAL persists and double-submit duplicates entries. No transferable account balances or budget invariants. | Define ledger semantics, replay protection, currency and migration policy. |
| Core Functionality & Completeness | 7 / 15 | Basic records, reminders and goals work. No accounts, transfers, deletion history, budget, import/export or reconciliation UX. | Deliver complete essential workflows before expansion. |
| UI/UX & Visual Design | 9 / 15 | Consistent shared login/form system, responsive login, labels and explicit navigation. Dashboard drill-down, full mobile flow and accessibility remain unverified. | Improve dashboard hierarchy, drill-down, larger lists and keyboard/screen-reader quality. |
| Architecture & Code Quality | 7 / 12 | Clear active modules and tests, dual-schema migration and transaction context. Some monolithic routing, unused entry points and synchronous analytics. | Keep modular monolith, extract ledger/application services and background jobs. |
| Security & Privacy | 5 / 12 | bcrypt, CSRF, scoped queries and private uploads have synthetic coverage. Public main database paths and unverified abuse controls dominate. | Contain exposure, implement account safeguards and verify operational security. |
| Reliability & Data Integrity | 7 / 10 | Both CI runs pass, concurrent writes and recovery verified on fixtures. Retry duplicates and production recovery remain open. | Atomic operation IDs, bounded write failures and staged recovery drills. |
| Performance & Scalability | 4 / 8 | Expense pagination and small server times on several paths. Income response unbounded, reports/ML can scan all user rows. No load or production memory evidence. | Limit queries and workloads; profile concurrency and browser performance. |
| Testing & Maintainability | 6 / 8 | 49 tests, Windows CI, benchmark and restore probes. Coverage percentage, real browser matrix and production drills absent. | Add focused regression, CI browser coverage and operational release gates. |
| **Total** | **57 / 100** | **Weak** under requested bands. | Re-score after independently verified release gates. |
