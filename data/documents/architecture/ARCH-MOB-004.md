---
doc_id: "ARCH-MOB-004"
title: "Mobile Banking App Architecture"
document_type: "architecture_doc"
department: "it_ops"
access_level: "internal"
created_date: "2026-02-10"
---

# Mobile Banking App Architecture
## Overview
Native Android and iOS apps connect to the bank through the API Gateway.
## Main Features
Balance view, fund transfers, bill payments, QR payments, card controls.
## Security
- Device binding and biometric login.
- OTP for new payees and high-value transfers.
## Release Process
Monthly releases. Staged rollout: 10% of users first, then 100% after 48 hours.
