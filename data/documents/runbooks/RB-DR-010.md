---
doc_id: "RB-DR-010"
title: "Runbook - Data Centre Failover"
document_type: "runbook"
department: "it_ops"
access_level: "confidential"
created_date: "2026-05-25"
---

# Runbook - Data Centre Failover
## When to Use
Primary data centre unavailable and expected to be down for more than 1 hour.
## Approval
Head of IT Operations and CIO.
## Steps
1. Declare disaster and open the crisis bridge.
2. Promote DR database to primary.
3. Start applications at DR site in order: core banking, payment switch, channels.
4. Update DNS.
5. Run test transactions.
## Expected Time
About 2 hours.
