---
doc_id: "ARCH-IB-001"
title: "Internet Banking Platform - High-Level Architecture"
document_type: "architecture_doc"
department: "it_ops"
access_level: "internal"
created_date: "2026-03-01"
---

# Internet Banking Platform - High-Level Architecture
## Components
- Web and Mobile channels
- API Gateway: single entry point, handles authentication and throttling
- Channel Services: accounts, transfers, bill payments
- Core Banking System: system of record for accounts and balances
- Notification Service: SMS, email and push alerts
## Flow
Customer request -> API Gateway -> Channel Service -> Core Banking -> response.
## Availability
Target availability is 99.9%. The platform runs in two data centres (primary and DR).
## Ownership
Digital Channels team owns the platform; IT Operations runs it.
