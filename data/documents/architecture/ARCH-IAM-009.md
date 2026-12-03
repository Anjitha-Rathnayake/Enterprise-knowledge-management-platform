---
doc_id: "ARCH-IAM-009"
title: "Identity and Access Management Design"
document_type: "architecture_doc"
department: "security"
access_level: "restricted"
created_date: "2026-03-03"
---

# Identity and Access Management Design
## Overview
Central directory for all staff accounts with single sign-on.
## Privileged Access
- Admin accounts kept in a privileged access vault.
- Sessions are recorded.
- Hardware tokens required for production access.
## Access Reviews
Quarterly for privileged accounts, yearly for normal accounts.
## Known Gaps
Some legacy systems still use local accounts (12 systems). Migration planned for 2027.
