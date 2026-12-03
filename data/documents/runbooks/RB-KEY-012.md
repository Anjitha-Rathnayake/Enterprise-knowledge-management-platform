---
doc_id: "RB-KEY-012"
title: "Runbook - HSM Key Rotation"
document_type: "runbook"
department: "security"
access_level: "restricted"
created_date: "2026-08-12"
---

# Runbook - HSM Key Rotation
## When to Use
Yearly zone key rotation with the card network.
## Rules
- Dual control: at least 2 key custodians present.
- Done in Zone A only.
## Steps
1. Custodians log in with hardware tokens.
2. Generate new zone key in the HSM.
3. Exchange key with the card network using the secure process.
4. Test with 3 transactions.
5. Record the ceremony in the key log.
## Note
No key values are written in this document.
