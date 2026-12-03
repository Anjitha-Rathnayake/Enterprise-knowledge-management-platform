---
doc_id: "RB-CHG-009"
title: "Runbook - Standard Change Deployment Checklist"
document_type: "runbook"
department: "it_ops"
access_level: "internal"
created_date: "2026-10-01"
---

# Runbook - Standard Change Deployment Checklist
## Before Deployment
- Change is on the approved standard change list.
- Peer review completed.
- Rollback plan ready.
## Not Allowed as Standard Changes
- Connection pool or database settings
- Fraud rules
- Firewall rules
These need full CAB review.
## After Deployment
Monitor key metrics for 30 minutes.
