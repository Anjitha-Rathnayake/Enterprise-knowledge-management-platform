# Mock Knowledge Base

70 fictional internal documents for **Northwind Commercial Bank**, used to demo the assistant.
All names, figures and events are made up.

| Folder | Documents | Examples |
|---|---|---|
| `incidents/` | 20 | Outage summaries (`-SUM`), root cause analyses (`-RCA`), security annexes (`-SEC`) |
| `architecture/` | 10 | Payment gateway, core banking, disaster recovery, HSM key management |
| `runbooks/` | 12 | Payment switch failover, batch recovery, certificate renewal |
| `product_specs/` | 10 | Savings, cards, loans, QR payments |
| `policies/` | 10 | Incident escalation, change management, data classification, AML |
| `meeting_notes/` | 8 | Operations reviews, change board, risk committee, town halls |

## Metadata

Every file starts with a YAML header, also listed in `manifest.csv`:

```yaml
doc_id: "INC-2026-014-RCA"
title: "Payment Gateway Outage - Root Cause Analysis"
document_type: "incident_report"
department: "payments"
access_level: "confidential"
created_date: "2026-09-15"
```

- **department:** `payments`, `it_ops`, `security`, `retail_products`, `risk_compliance`, `hr`
- **access_level:** `internal` (30), `confidential` (28), `restricted` (12). Used for role-based filtering.
- **created_date:** December 2025 to November 2026.

## Built-in test scenarios

- **Related documents:** one incident can have a summary (internal), a root cause analysis
  (confidential) and a security annex (restricted). Different roles see different levels of detail.
- **Cross-references:** documents refer to each other, e.g. the payment gateway architecture cites
  INC-2026-014 and INC-2026-008, for multi-hop questions.
- **RLM example:** several payments incident reports across the year, for
  "Summarize payment failure outages in the last year and find recurring root causes."
