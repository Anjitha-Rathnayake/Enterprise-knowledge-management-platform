---
doc_id: "ARCH-DATA-008"
title: "Data Warehouse and Reporting Architecture"
document_type: "architecture_doc"
department: "it_ops"
access_level: "internal"
created_date: "2026-04-08"
---

# Data Warehouse and Reporting Architecture
## Overview
Data from core banking, cards and channels is loaded nightly into the data warehouse.
## Layers
Raw layer -> cleaned layer -> reporting marts.
## Tools
ETL jobs run after the end-of-day batch. Dashboards are used by finance, risk and operations.
## Data Freshness
Reports are 1 day old (T-1).
