---
doc_id: "ARCH-PAY-005"
title: "Payment Gateway Architecture"
document_type: "architecture_doc"
department: "payments"
access_level: "confidential"
created_date: "2026-03-18"
---

# Payment Gateway Architecture
## Components
- Payment Gateway: receives online card and transfer requests.
- Authorization Service: checks balance and fraud score.
- Payment Switch: connects to card networks and the national inter-bank switch.
## Capacity
Peak: 450 transactions per second. Tested up to 700.
## Connection Pools
Gateway 200, Authorization Service 150. Any change needs CAB approval (see INC-2026-014).
## Known Risks
- Shared database between gateway and authorization service.
- No circuit breaker to the inter-bank switch (fix planned, see INC-2026-008).
