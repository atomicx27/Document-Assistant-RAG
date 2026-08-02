# Engineering Operating Procedures (2026)

## On-Call & Incident Escalation
* **P1 Incidents:** Severity 1 issues require immediate response within 15 minutes. 
* Primary contact: Incident Commander via PagerDuty (`#ops-p1-emergencies`).
* Post-incident reviews (PIRs) must be submitted to Confluence within 48 hours.

## Cloud Infrastructure Standards
* All production workloads must run on AWS `ap-south-1` (Mumbai) region.
* Default deployment environment utilizes Kubernetes (EKS Version 1.30).
* **Historical Note:** AWS `us-east-1` was deprecated in Q3 2025 and is no longer approved for production hosting.