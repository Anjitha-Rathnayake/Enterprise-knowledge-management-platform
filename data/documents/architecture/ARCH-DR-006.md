---
doc_id: "ARCH-DR-006"
title: "Disaster Recovery Architecture"
document_type: "architecture_doc"
department: "it_ops"
access_level: "confidential"
created_date: "2026-05-22"
---

# Disaster Recovery Architecture
## Sites
Primary data centre in Colombo. DR site in Kandy.
## Targets
| System | RTO | RPO |
|---|---|---|
| Core Banking | 2 hours | 15 minutes |
| Payment Switch | 30 minutes | 0 |
| Internet Banking | 1 hour | 15 minutes |
## Replication
Database replication is near real-time. File storage replicates every 15 minutes.
## Testing
Full DR test twice a year. Last test: June 2026, passed with 2 minor issues.
