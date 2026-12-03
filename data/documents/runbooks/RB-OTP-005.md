---
doc_id: "RB-OTP-005"
title: "Runbook - OTP Provider Failover"
document_type: "runbook"
department: "it_ops"
access_level: "internal"
created_date: "2026-10-05"
---

# Runbook - OTP Provider Failover
## When to Use
OTP SMS delivery takes more than 60 seconds for over 5 minutes.
## Steps
1. Check OTP delivery dashboard.
2. Switch to backup SMS provider in the notification console.
3. Send a test OTP to the on-call phone.
4. Inform the call centre.
## Failback
Switch back when the primary provider confirms the fix.
