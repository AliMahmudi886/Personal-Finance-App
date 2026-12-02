# Data containment status

Only Git metadata was inspected. Remote main at 66f4cb5 still tracks finance.db and personal_finance.db. Git metadata shows these two paths added in 972be6f and removed from the maintenance tree in fab26ff. The audit branch contains neither database and its ignore rules cover SQLite files, sidecars, instance data and local environment files. CI now rejects newly tracked database paths and sidecars on this branch.

This is working-tree containment for the maintenance branch. Public main, prior Git objects, forks, caches and clones remain unresolved. No database rows, backups or credentials were accessed. Real exposure scope cannot be quantified from path metadata.

The documented deployment separates a private SQLite volume, private instance uploads and an environment-managed session secret. No production service, storage configuration or backup ACL was available for independent verification. Before production rollout, inventory every affected copy in a restricted environment, verify backup and volume permissions, rotate the session secret and revoke any exposed credentials as applicable, and plan owner-approved containment with GitHub. History changes and force-pushes require explicit approval. Revocation and credential reset scope depend on independently confirmed evidence.
