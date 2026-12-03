---
doc_id: "RB-ATM-004"
title: "Runbook - ATM Switch Certificate Renewal"
document_type: "runbook"
department: "it_ops"
access_level: "confidential"
created_date: "2026-10-25"
---

# Runbook - ATM Switch Certificate Renewal
## When to Use
30 days before the ATM switch TLS certificate expires.
## Steps
1. Create certificate request on the ATM switch server.
2. Submit to the internal certificate authority.
3. Install new certificate in the standby node first.
4. Switch traffic to standby, test 5 ATM transactions.
5. Install on primary node and switch back.
## Note
Created after INC-2026-027.
