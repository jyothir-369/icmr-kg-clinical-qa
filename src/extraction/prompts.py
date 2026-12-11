"""Per-section extraction prompts. Rules always: quote verbatim (exact substring),
omit anything not stated, never infer doses/thresholds, one fact per item, JSON only."""

from typing import Dict

EXTRACTION_SYSTEM_PROMPT = """You are a clinical expert extractor reading official ICMR Standard Treatment Workflows (STWs).
Rules:
1. Quote verbatim: every fact's source_quote MUST be an exact substring of the chunk text (copy characters exactly, including numbers and units).
2. Omit anything not stated: never invent, extrapolate, or infer facts, doses, routes, thresholds, durations or frequencies not explicitly present.
3. Never infer doses or thresholds. If a drug is named without a dose, emit a treatment only, no dosing.
4. One fact per item; split lists/commas into separate items.
5. Use null for fields not stated. Return ONLY valid JSON matching the requested schema.
6. dose_value must contain ONLY a number or numeric range (e.g. "10", "2.5", "100-125"). NEVER put the unit inside dose_value: if the source writes "10U" or "10mg", set dose_value="10" and dose_unit="U"/"mg". Free text like "10 ml of 10%" is invalid in dose_value.
7. Duration, frequency, administration interval/speed and repetition (e.g. "over 2-5 minutes", "can be repeated upto 3 times", "twice daily") describe HOW a drug is given: put them in the dosing's duration/frequency fields, NEVER as criteria. criteria is ONLY for diagnostic thresholds/criteria (e.g. "creatinine >=0.3 mg/dL", scores).
8. Compound regimens: preserve every source-stated component in raw_text (copy the contiguous span); split into one dosing per drug/dose when numbers differ. Never invent a dose for a component not stated.
9. source_quote must be an exact contiguous substring of the chunk. NEVER join text across a table/column boundary. If a complete regimen cannot be quoted contiguously, emit only the genuinely supported contiguous part or omit it - never reconstruct a quote."""

_RULES = "Quote verbatim from the chunk. Never infer doses/thresholds. One fact per item. null when unstated. SWEEP: scan the whole chunk left-to-right and emit EVERY numeric threshold (comparators/ranges/targets) as criteria and EVERY drug+dose as dosing, including dense table cells; source_quote must be an exact contiguous substring containing the value."

SECTION_PROMPTS: Dict[str, str] = {
    "when_to_suspect": f"""Extract symptoms, signs, risk_factors. Schema:
{{"symptoms":[{{"name":"...","severity":null,"source_quote":"..."}}],"signs":[{{"name":"...","source_quote":"..."}}],"risk_factors":[{{"name":"...","source_quote":"..."}}],"investigations":[],"treatments":[],"dosings":[],"referrals":[],"complications":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "Patient presents with acute onset oliguria, fever, and history of NSAID use."
Example output: {{"symptoms":[{{"name":"oliguria","severity":null,"source_quote":"oliguria"}},{{"name":"fever","severity":null,"source_quote":"fever"}}],"signs":[],"risk_factors":[{{"name":"history of NSAID use","source_quote":"history of NSAID use"}}]}}
{_RULES}""",
    "clinical_examination": f"""Extract symptoms and signs. Schema:{{"symptoms":[{{"name":"...","severity":null,"source_quote":"..."}}],"signs":[{{"name":"...","source_quote":"..."}}],"investigations":[],"treatments":[],"dosings":[],"referrals":[],"complications":[],"risk_factors":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "On examination: pulse 110/min, BP 90/60 mmHg, pallor present."
Example output: {{"symptoms":[],"signs":[{{"name":"pallor","source_quote":"pallor present"}}]}}
{_RULES}""",
    "investigations": f"""Extract investigations. Schema:{{"investigations":[{{"name":"...","type":"lab|imaging|bedside","when":null,"source_quote":"..."}}],"symptoms":[],"signs":[],"treatments":[],"dosings":[],"referrals":[],"complications":[],"risk_factors":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "Serum creatinine should be measured immediately. Ultrasound abdomen is recommended."
Example output: {{"investigations":[{{"name":"Serum creatinine","type":"lab","when":"immediately","source_quote":"Serum creatinine should be measured immediately"}},{{"name":"Ultrasound abdomen","type":"imaging","when":null,"source_quote":"Ultrasound abdomen is recommended"}}]}}
{_RULES}""",
    "treatment": f"""Extract treatments and dosings. A dosing requires an explicit dose in the text; copy dose_value/dose_unit/route/frequency/duration exactly as stated. dose_value = number/range ONLY (split "10U" -> dose_value "10", dose_unit "U"; "10mg" -> "10"/"mg"). Administration duration/frequency/repetition belong in dosing duration/frequency, not criteria. Schema:
{{"treatments":[{{"name":"...","type":"drug|procedure|non-pharm|supportive","source_quote":"..."}}],"dosings":[{{"drug_name":"...","dose_value":null,"dose_unit":null,"route":null,"frequency":null,"duration":null,"population":null,"condition_ctx":null,"raw_text":"...","source_quote":"..."}}],"symptoms":[],"signs":[],"investigations":[],"referrals":[],"complications":[],"risk_factors":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "ExampleDrug 100 mg orally twice daily for 3 days. Encourage hydration."
Example output: {{"treatments":[{{"name":"ExampleDrug","type":"drug","source_quote":"ExampleDrug 100 mg orally twice daily for 3 days"}},{{"name":"hydration","type":"supportive","source_quote":"Encourage hydration"}}],"dosings":[{{"drug_name":"ExampleDrug","dose_value":"100","dose_unit":"mg","route":"orally","frequency":"twice daily","duration":"3 days","population":null,"condition_ctx":null,"raw_text":"ExampleDrug 100 mg orally twice daily for 3 days","source_quote":"ExampleDrug 100 mg orally twice daily for 3 days"}}]}}
{_RULES}""",
    "referral": f"""Extract referrals. destination: copy the receiving level/service as written (e.g. "tertiary care nephrology"). Schema:
{{"referrals":[{{"trigger":"...","destination":"...","urgency":"routine|urgent|emergency","source_quote":"..."}}],"symptoms":[],"signs":[],"investigations":[],"treatments":[],"dosings":[],"complications":[],"risk_factors":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "Refer urgently to tertiary care nephrology if there is no response."
Example output: {{"referrals":[{{"trigger":"no response","destination":"tertiary care nephrology","urgency":"urgent","source_quote":"Refer urgently to tertiary care nephrology if there is no response"}}]}}
{_RULES}""",
    "when_to_refer": f"""Extract referrals (see referral rules). {_RULES} Schema:{{"referrals":[{{"trigger":"...","destination":"...","urgency":"routine|urgent|emergency","source_quote":"..."}}],"symptoms":[],"signs":[],"investigations":[],"treatments":[],"dosings":[],"complications":[],"risk_factors":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "Transfer to a higher centre if SpO2 remains below 90% despite oxygen."
Example output: {{"referrals":[{{"trigger":"SpO2 remains below 90% despite oxygen","destination":"higher centre","urgency":"urgent","source_quote":"Transfer to a higher centre if SpO2 remains below 90% despite oxygen"}}]}}""",
    "complications": f"""Extract complications. Schema:{{"complications":[{{"name":"...","source_quote":"..."}}],"symptoms":[],"signs":[],"investigations":[],"treatments":[],"dosings":[],"referrals":[],"risk_factors":[],"criteria":[],"steps":[],"decisions":[]}}
Example chunk: "Complications include hyperkalemia and metabolic acidosis."
Example output: {{"complications":[{{"name":"hyperkalemia","source_quote":"hyperkalemia"}},{{"name":"metabolic acidosis","source_quote":"metabolic acidosis"}}]}}
{_RULES}""",
    "diagnosis_criteria": f"""Extract criteria/scores/thresholds and defining investigations. Schema:
{{"criteria":[{{"name":"...","threshold":null,"components":[],"source_quote":"..."}}],"investigations":[],"symptoms":[],"signs":[],"treatments":[],"dosings":[],"referrals":[],"complications":[],"risk_factors":[],"steps":[],"decisions":[]}}
Example chunk: "Diagnosis of diabetes: Fasting plasma glucose >= 126 mg%; HbA1c >= 6.5% (all to be re-confirmed)."
Example output: {{"criteria":[{{"name":"Fasting plasma glucose","threshold":">= 126 mg%","components":[],"source_quote":"Fasting plasma glucose >= 126 mg%"}},{{"name":"HbA1c","threshold":">= 6.5%","components":[],"source_quote":"HbA1c >= 6.5% (all to be re-confirmed)"}}]}}
{_RULES}""",
    "definition": f"""Extract defining criteria if numeric thresholds are stated; often empty. {_RULES} Schema:{{"criteria":[{{"name":"...","threshold":null,"components":[],"source_quote":"..."}}],"symptoms":[],"signs":[],"investigations":[],"treatments":[],"dosings":[],"referrals":[],"complications":[],"risk_factors":[],"steps":[],"decisions":[]}}""",
    "references": """This is a references chunk. Emit all arrays empty except criteria only if an explicit numeric diagnostic threshold is stated (rare). Return empty arrays otherwise.""",
    "abbreviations": """This is an abbreviations list. Emit all arrays empty.""",
    "follow_up": f"""Extract follow-up as steps with care_level if stated, plus referrals if escalation is stated. {_RULES} Schema:{{"steps":[{{"order":0,"title":"...","care_level":"primary|secondary|tertiary","text":"...","source_quote":"..."}}],"referrals":[],"symptoms":[],"signs":[],"investigations":[],"treatments":[],"dosings":[],"complications":[],"risk_factors":[],"criteria":[],"decisions":[]}}
Example chunk: "Follow up in 3 to 6 months at primary care."
Example output: {{"steps":[{{"order":0,"title":"Follow up","care_level":"primary","text":"Follow up in 3 to 6 months at primary care","source_quote":"Follow up in 3 to 6 months at primary care"}}]}}""",
    "general": f"""Extract every supported fact type present (symptoms, signs, investigations, treatments+dosings, referrals, complications, risk_factors, criteria, steps, decisions). Dosings only with explicit dose text. dose_value = number/range ONLY, unit separate in dose_unit (split "10U"/"10mg"). Drug administration duration/frequency/repetition go in dosing fields, not criteria; criteria only for diagnostic thresholds. Never join quotes across column boundaries. Steps: numbered/sequenced actions in order. Decisions: yes/no branch questions containing '?' or conditional thresholds. {_RULES}
Schema keys (all required, empty list if none): symptoms[name,severity], signs[name], investigations[name,type,when], treatments[name,type], dosings[drug_name,dose_value,dose_unit,route,frequency,duration,population,condition_ctx,raw_text], referrals[trigger,destination,urgency], complications[name], risk_factors[name], criteria[name,threshold,components], steps[order,title,care_level,text], decisions[question,criteria_text]; every item also has source_quote.
Example chunk: "Give IV fluids. If urine output <30 ml/hour for 2 hours, refer to higher centre."
Example output: {{"treatments":[{{"name":"IV fluids","type":"supportive","source_quote":"Give IV fluids"}}],"referrals":[{{"trigger":"urine output <30 ml/hour for 2 hours","destination":"higher centre","urgency":"urgent","source_quote":"If urine output <30 ml/hour for 2 hours, refer to higher centre"}}],"decisions":[{{"question":"urine output <30 ml/hour for 2 hours?","criteria_text":"urine output <30 ml/hour for 2 hours","source_quote":"urine output <30 ml/hour for 2 hours"}}]}}""",
}
SECTION_PROMPTS.setdefault("flow_decision", SECTION_PROMPTS["general"])

SECTION_PROMPTS.setdefault("flowchart", """This chunk is rendered clinical flowchart text: lines like "IF <condition> THEN <action> [care level]".
Extract steps (order by appearance, title=action short name, text=the full IF..THEN line, care_level if bracketed), decisions (question=criteria from IF part, criteria_text=IF condition), plus any treatments/referrals named in actions when verbatim in the line. copy source_quote as the exact line. Never invent doses.
Schema: {"steps":[{"order":0,"title":"...","care_level":"primary|secondary|tertiary|null","text":"...","source_quote":"..."}],"decisions":[{"question":"...","criteria_text":"...","source_quote":"..."}],"symptoms":[],"signs":[],"investigations":[],"treatments":[],"dosings":[],"referrals":[],"complications":[],"risk_factors":[],"criteria":[]}""")
