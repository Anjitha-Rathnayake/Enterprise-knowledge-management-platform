---
doc_id: "RB-PAY-002"
title: "Runbook - Payment Switch Failover"
document_type: "runbook"
department: "payments"
access_level: "confidential"
created_date: "2026-06-18"
---

# Runbook - Payment Switch Failover
## When to Use
Primary payment switch is unavailable for more than 5 minutes.
## Pre-checks
- Confirm DR switch health on the monitoring dashboard.
- Inform the Payments Operations Desk and incident manager.
## Steps
1. Freeze new configuration changes.
2. Redirect card network links to DR switch.
3. Update DNS for the payment gateway to DR.
4. Run test transactions (one POS, one ATM, one online).
5. Confirm success rate above 98% for 15 minutes.
## Failback
Plan failback during low traffic (02:00 - 04:00) with CAB approval.
## Expected Time
20 to 30 minutes.
