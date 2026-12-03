---
doc_id: "ARCH-FRD-010"
title: "Fraud Detection System Architecture"
document_type: "architecture_doc"
department: "risk_compliance"
access_level: "confidential"
created_date: "2026-07-20"
---

# Fraud Detection System Architecture
## Overview
Every card and transfer transaction is scored in real time before approval.
## Components
Rules engine, machine learning model, case management tool.
## Performance
Scoring must finish in under 50 ms. Rules must be performance tested before deployment (see INC-2026-033).
## Results 2026 (Jan - Oct)
- Fraud prevented: LKR 38 million.
- False positive rate: 2.1%.
