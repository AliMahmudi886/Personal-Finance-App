# Improvement roadmap

| Sequence | Work | Evidence required to exit |
|---|---|---|
| 1 — Containment | Resolve public repository exposure and define secret rotation and ownership. Keep ledger and profiles outside public assets. | Document owner-approved containment and independent verification of current exposure scope. |
| 2 — Ledger correctness | Add atomic submission idempotency, explain duplicate handling, define rounding/currency/date policy, and rehearse exact migration on an authorized staging snapshot. | Identical request replay writes exactly one record, independent requests both succeed, reports reconcile by group and row, restore is exercised. |
| 3 — Essential workflows | Model financial accounts, balanced transfers, opening balance, reversal or delete history, import/export and budgets with explicit accounting rules. | Transfer totals are conserved; edit, reversal, import and report invariants pass across periods. |
| 4 — Daily UX | Add dashboard drill-down, income pagination and filters, clear editing feedback and accessible charts/tables. | Moderated task completion plus mobile, keyboard, screen reader and zoom checks on populated views. |
| 5 — Release operations | Bound analytics work, add managed staging with TLS and monitoring, set recovery objectives and measure under load. | Measured latency and memory SLOs, restored backup verification, incident rehearsal, abuse controls checked. |

90+ requires verified accounting invariants and recovery, effective privacy controls, a coherent set of everyday workflows, stronger accessibility and observed performance at realistic scale. 95+ additionally requires repeated independent security and accessibility reviews, measured reliability and recoverability over time, operational evidence at production scale, and user research showing competitive task completion. These are exit conditions, not projected scores.
