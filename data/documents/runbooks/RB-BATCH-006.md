---
doc_id: "RB-BATCH-006"
title: "Runbook - End-of-Day Batch Recovery"
document_type: "runbook"
department: "it_ops"
access_level: "confidential"
created_date: "2026-01-10"
---

# Runbook - End-of-Day Batch Recovery
## When to Use
End-of-day batch fails or is more than 30 minutes behind schedule.
## Steps
1. Check the batch monitor for the failed job.
2. Fix the cause (disk space, lock, data error).
3. Restart from the failed step, not from the beginning.
4. If not finished by 05:00, inform the Head of IT Operations.
## Rules
Do not run batch jobs manually during online peak hours.
