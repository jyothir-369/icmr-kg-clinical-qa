# Knowledge Graph Ontology (ICMR STWs) — implementation_plan §4

## Nodes
| Label | Key | Properties |
|---|---|---|
| Document | id | title, specialty, volume, edition_year, url, sha256 |
| Workflow | id | name, population, icd_codes[] |
| Condition | id (ICD/slug) | name, aliases[], icd10, icd11 |
| Step | id | order, title, care_level, text |
| Decision | id | question, criteria_text |
| Criterion | id | name, threshold, components[] |
| Symptom / Sign | id | name, aliases[] (severity on Symptom) |
| Investigation | id | name, type (lab/imaging/bedside), when |
| Treatment | id | name, type (drug/procedure/non-pharm/supportive) |
| Drug | name | class, aliases[] |
| Dosing | id | dose_value, dose_unit, route, frequency, duration, population, condition_ctx, raw_text |
| Referral | id | destination, trigger, urgency |
| Complication / RiskFactor | id | name |
| Reference | id | citation text, year |
| CareLevel | name | primary/secondary/tertiary |
| Chunk | chunk_id | text, page, section_type, workflow_id, embedding(384) |

## Relationships
(Document)-[:CONTAINS]->(Workflow); (Workflow)-[:FOR_CONDITION]->(Condition);
(Workflow)-[:HAS_STEP]->(Step); (Step)-[:NEXT]->(Step); (Step)-[:HAS_DECISION]->(Decision);
(Decision)-[:BRANCH {label}]->(Step|Treatment|Referral);
(Condition)-[:PRESENTS_WITH]->(Symptom|Sign); (Condition)-[:HAS_RISK_FACTOR]->(RiskFactor);
(Condition)-[:DIAGNOSED_BY|:EVALUATED_BY]->(Investigation|Criterion);
(Condition)-[:TREATED_WITH]->(Treatment); (Treatment)-[:USES_DRUG]->(Drug);
(Treatment)-[:HAS_DOSING]->(Dosing); (Drug)-[:HAS_DOSING]->(Dosing);
(Condition)-[:MAY_CAUSE]->(Complication); (Condition)-[:REFERRED_VIA]->(Referral);
(Step)-[:AT_LEVEL]->(CareLevel); (Workflow)-[:CITES]->(Reference);
(any fact)-[:SUPPORTED_BY]->(Chunk); (Chunk)-[:FROM_DOC {page}]->(Document);
(Condition)-[:SEE_ALSO]->(Workflow)

Rules: provenance mandatory (no SUPPORTED_BY ⇒ no load); doses structured + raw_text;
canonical ICD/slug ids; aliases in aliases.yaml; care-level first-class; unique constraints per label.
