---
doc_id: "ARCH-SEC-003"
title: "Key Management and HSM Design"
document_type: "architecture_doc"
department: "security"
access_level: "restricted"
created_date: "2026-02-20"
---

# Key Management and HSM Design
## Overview
Card PINs and payment keys are protected by Hardware Security Modules (HSMs) in both data centres.
## Key Hierarchy
- Master keys are held in HSMs and split between 3 key custodians (dual control).
- Zone keys are exchanged with the card network every 12 months.
## Network Zones
- Zone A: HSM and key management (no internet access).
- Zone B: payment switch and authorization.
- Zone C: channel services.
## Access
Only the Security Operations team can access Zone A, through the privileged access network with hardware tokens.
## Note
This document contains no actual key material.
