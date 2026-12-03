---
doc_id: "RB-CERT-007"
title: "Runbook - TLS Certificate Renewal (General)"
document_type: "runbook"
department: "it_ops"
access_level: "internal"
created_date: "2026-02-28"
---

# Runbook - TLS Certificate Renewal (General)
## When to Use
Any production certificate expiring in less than 30 days.
## Steps
1. Find the certificate owner in the certificate inventory.
2. Request a new certificate.
3. Install during a change window.
4. Update the expiry date in the inventory.
## Note
Created after INC-2025-112.
