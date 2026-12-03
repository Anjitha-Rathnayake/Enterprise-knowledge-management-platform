---
doc_id: "RB-NOTIF-001"
title: "Runbook - Restart Customer Notification Service"
document_type: "runbook"
department: "it_ops"
access_level: "internal"
created_date: "2026-05-05"
---

# Runbook - Restart Customer Notification Service
## When to Use
SMS or email alerts are delayed by more than 10 minutes.
## Steps
1. Check the dashboard "Notification Queue Depth".
2. If the queue is growing, restart the service from the operations console.
3. Wait 5 minutes and check that the queue is going down.
4. If not resolved, escalate to the Digital Channels on-call engineer.
## Rollback
No rollback needed. Restart is safe.
