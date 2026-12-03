---
doc_id: "ARCH-CBS-002"
title: "Core Banking Integration Design"
document_type: "architecture_doc"
department: "it_ops"
access_level: "confidential"
created_date: "2026-04-12"
---

# Core Banking Integration Design
## Integration Pattern
Channel services call the Core Banking System through an Enterprise Service Bus (ESB). Asynchronous events use a message queue.
## Interfaces
| Interface | Protocol | Purpose |
|---|---|---|
| Account Inquiry | REST over ESB | Balance and statement |
| Fund Transfer | ISO 8583 / REST | Internal and inter-bank transfers |
| Card Auth | ISO 8583 | POS and ATM authorization |
## Database
Oracle RAC cluster with 3 nodes. Read replicas serve reporting.
## Connection Pools
Payment gateway: 200 connections. Authorization service: 150 connections. Changes need CAB approval.
## Known Risks
- ESB is a single point of failure during patching.
- Batch jobs at 23:00 compete with online load.
