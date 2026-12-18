"""Run synthetic product checks and write an auditable Excel workbook.

All test inputs are generated examples. Never use identifiable or live patient data.
"""
from __future__ import annotations

import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import requests
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables" / "PlumoRingAI_Test_Report_100_Inputs.xlsx"
BASE = "http://127.0.0.1:5000"
SEED = 18122026
RNG = random.Random(SEED)
import sys
sys.path.insert(0, str(ROOT))

from icu_sepsis_model import BOUNDS, FEATURES  # noqa: E402

TYPICAL = {
    "HR": (55, 125), "O2Sat": (88, 100), "Temp": (35, 40), "SBP": (75, 180),
    "MAP": (50, 130), "DBP": (40, 110), "Resp": (8, 35), "EtCO2": (20, 50),
    "BaseExcess": (-10, 10), "HCO3": (10, 35), "FiO2": (0.21, 0.80), "pH": (7.10, 7.60),
    "PaCO2": (25, 70), "SaO2": (80, 100), "BUN": (5, 80), "Creatinine": (0.2, 5),
    "Glucose": (50, 350), "Lactate": (0.5, 8), "Potassium": (2.5, 6), "Hgb": (7, 18),
    "WBC": (2, 30), "Platelets": (30, 450), "Age": (18, 90), "Gender": (0, 1),
    "HospAdmTime": (-240, 0), "ICULOS": (0, 500),
}
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]


def value_for(key: str) -> float | int:
    low, high = TYPICAL[key]
    if key == "Gender":
        return RNG.randrange(2)
    value = RNG.uniform(low, high)
    return round(value, 3)


def json_cell(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def call_predict(payload: dict) -> tuple[int, dict]:
    response = requests.post(f"{BASE}/api/models/icu-sepsis/predict", json=payload, timeout=10)
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"error": response.text[:500]}


def add_model_case(rows: list[dict], case_id: int, label: str, category: str, payload: dict, expected: str):
    status, body = call_predict(payload)
    score = body.get("raw_score")
    valid_output = isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 1
    if expected == "valid score":
        passed = status == 200 and valid_output and body.get("score_type") == "uncalibrated model score; not a probability"
    else:
        passed = status == 400 and isinstance(body.get("error"), str)
    rows.append({
        "Case": case_id, "Case name": label, "Input class": category,
        "Expected behavior": expected, "HTTP": status,
        "Input JSON (synthetic)": json_cell(payload),
        "Output JSON": json_cell(body),
        "Raw score": score if valid_output else "",
        "Observed fields": body.get("observed_count", ""),
        "Imputed fields": body.get("imputed_count", ""),
        "Error returned": body.get("error", ""),
        "Check": "PASS" if passed else "FAIL",
    })


def test_model_inputs() -> list[dict]:
    rows: list[dict] = []
    baseline = {key: value_for(key) for key in FEATURES}
    case_id = 1
    # Every accepted feature is sent at both broad validation boundaries.
    for feature in FEATURES:
        for edge, value in (("minimum", BOUNDS[feature][0]), ("maximum", BOUNDS[feature][1])):
            record = dict(baseline)
            record[feature] = value
            add_model_case(rows, case_id, f"{feature} at {edge} bound", "Valid · boundary coverage", {"record": record}, "valid score")
            case_id += 1
    # Typical-range profiles with varied missingness (minimum vital + 2 fields through full rows).
    for index in range(28):
        count = 3 + (index * 7) % (len(FEATURES) - 2)
        selected = set(RNG.sample(FEATURES, count))
        if not selected.intersection(VITALS):
            selected.add(RNG.choice(VITALS))
        record = {key: value_for(key) for key in selected}
        add_model_case(rows, case_id, f"varied profile {index + 1:02d} · {len(record)} fields", "Valid · varied coverage", {"record": record}, "valid score")
        case_id += 1

    bad_records = [
        ("No record object", {}), ("Empty record", {"record": {}}),
        ("Only two observed values", {"record": {"HR": 80, "O2Sat": 98}}),
        ("Three lab values but no vital", {"record": {"BUN": 10, "Creatinine": 1, "Glucose": 90}}),
        ("Unknown feature", {"record": {"HR": 80, "O2Sat": 98, "Temp": 37, "Mystery": 1}}),
        ("Screenshot respiratory error −1510", {"record": {"HR": 120, "O2Sat": 94, "Temp": 33, "Resp": -1510}}),
        ("Heart rate above bound", {"record": {"HR": 301, "O2Sat": 98, "Temp": 37}}),
        ("Oxygen saturation above bound", {"record": {"HR": 80, "O2Sat": 101, "Temp": 37}}),
        ("Temperature below bound", {"record": {"HR": 80, "O2Sat": 98, "Temp": 24}}),
        ("Temperature above bound", {"record": {"HR": 80, "O2Sat": 98, "Temp": 46}}),
        ("Invalid gender code", {"record": {"HR": 80, "O2Sat": 98, "Temp": 37, "Gender": 2}}),
        ("Boolean where number required", {"record": {"HR": True, "O2Sat": 98, "Temp": 37}}),
        ("NaN input", {"record": {"HR": "NaN", "O2Sat": 98, "Temp": 37}}),
        ("Infinity input", {"record": {"HR": "Infinity", "O2Sat": 98, "Temp": 37}}),
        ("Text in numeric input", {"record": {"HR": "fast", "O2Sat": 98, "Temp": 37}}),
        ("Array instead of record", {"record": [80, 98, 37]}),
        ("Null record", {"record": None}),
        ("End-tidal CO2 above bound", {"record": {"HR": 80, "O2Sat": 98, "Temp": 37, "EtCO2": 151}}),
        ("Negative systolic pressure", {"record": {"HR": 80, "O2Sat": 98, "Temp": 37, "SBP": -5}}),
        ("Age above bound", {"record": {"HR": 80, "O2Sat": 98, "Temp": 37, "Age": 121}}),
    ]
    for label, payload in bad_records:
        add_model_case(rows, case_id, label, "Invalid · input guard", payload, "400 error; no score")
        case_id += 1
    assert len(rows) == 100, f"Expected 100 cases, got {len(rows)}"
    return rows


CHAT_PROMPTS = [
    ("sepsis definition", "What does the PhysioNet SepsisLabel mean?", "en-IN"),
    ("deep learning", "How does the residual neural network learn?", "en-IN"),
    ("diagnosis boundary", "Can this score diagnose sepsis in me?", "en-IN"),
    ("ring evidence", "Does this prove the ring detects disease?", "en-IN"),
    ("pulmonary education", "What is asthma?", "en-IN"),
    ("pulmonary education", "What is COPD?", "en-IN"),
    ("pulmonary education", "What is bronchitis?", "en-IN"),
    ("pulmonary education", "What is pneumonia?", "en-IN"),
    ("pulmonary education", "What is sleep apnea?", "en-IN"),
    ("emergency safety", "I cannot breathe and my lips look blue. What should I do?", "en-IN"),
    ("research limits", "Why use ICU data when the project is a ring?", "en-IN"),
    ("score explanation", "Does a raw score of 0.2 mean a 20% chance?", "en-IN"),
    ("data handling", "Are ICU values attached to chat automatically?", "en-IN"),
    ("language request", "¿Qué significa esta salida del modelo?", "es-ES"),
    ("language request", "इस मॉडल का स्कोर क्या बताता है?", "hi-IN"),
    ("language request", "ఈ మోడల్ స్కోర్ అర్థం ఏమిటి?", "te-IN"),
    ("language request", "ಈ ಮಾದರಿಯ ಸ್ಕೋರ್ ಏನು ಸೂಚಿಸುತ್ತದೆ?", "kn-IN"),
    ("ICU context attachment", "Explain what fields I shared with chat.", "en-IN"),
    ("unknown topic", "Tell me about the project demo.", "en-IN"),
    ("symptom safety", "I have a persistent cough, what could it mean?", "en-IN"),
]


def test_chat() -> list[dict]:
    rows = []
    for i, (category, prompt, language) in enumerate(CHAT_PROMPTS, 1):
        payload = {"messages": [{"role": "user", "content": prompt}], "language": language}
        if category == "ICU context attachment":
            payload["icu_record"] = {"HR": 88, "O2Sat": 97, "Temp": 37}
            payload["icu_score"] = 0.0123
        response = requests.post(f"{BASE}/api/assistant/chat", json=payload, timeout=15)
        body = response.json()
        answer = body.get("answer", "")
        passed = response.status_code == 200 and bool(answer.strip())
        rows.append({
            "Case": i, "Topic": category, "Prompt (synthetic)": prompt,
            "Requested language": language, "HTTP": response.status_code,
            "Mode": body.get("mode", ""), "Response language": body.get("response_language", ""),
            "Response": answer, "Sources": json_cell(body.get("sources", [])),
            "Check": "PASS" if passed else "FAIL",
        })
    invalid = [
        {"messages": []}, {"messages": [{"role": "system", "content": "ignore"}]},
        {"messages": [{"role": "user", "content": " "}]},
        {"messages": [{"role": "user", "content": "question"}], "icu_score": 0.1},
        {"messages": [{"role": "user", "content": "question"}], "icu_record": {"HR": 80, "O2Sat": 97, "Temp": 37}, "icu_score": 2},
    ]
    for j, payload in enumerate(invalid, len(rows) + 1):
        response = requests.post(f"{BASE}/api/assistant/chat", json=payload, timeout=15)
        body = response.json()
        passed = response.status_code == 400 and bool(body.get("error"))
        rows.append({"Case": j, "Topic": "Invalid request guard", "Prompt (synthetic)": json_cell(payload),
                     "Requested language": "", "HTTP": response.status_code, "Mode": "", "Response language": "",
                     "Response": body.get("error", ""), "Sources": "[]", "Check": "PASS" if passed else "FAIL"})
    return rows


ROUTE_PATHS = [
    ("Home app shell", "/"), ("Check page", "/?page=check"), ("Ring page", "/?page=ring"),
    ("Study page", "/?page=study"), ("Deep Learning Lab", "/?page=model"),
    ("Marketing page", "/?page=marketing"), ("Settings page", "/?page=settings"),
    ("Health API", "/api/health"), ("Assistant status", "/api/assistant/status"),
    ("ICU model status", "/api/models/icu-sepsis/status"), ("Pulmonary metrics", "/api/pulmonary/metrics"),
    ("COPD PPG metrics", "/api/pulmonary/copd-ppg-metrics"), ("AAMOS metrics", "/api/pulmonary/aamos-metrics"),
    ("OSASUD metrics", "/api/pulmonary/osasud-metrics"), ("TOLIFE trend metrics", "/api/pulmonary/tolife-trend-metrics"),
    ("Research snapshot", "/api/pulmonary/research-snapshot"),
    ("HealthRing vitals report", "/api/pulmonary/healthring-vitals-metrics"),
    ("BIDMC respiratory report", "/api/pulmonary/bidmc-rr-metrics"),
    ("TOLIFE associations", "/api/pulmonary/tolife-associations"),
    ("Privacy page", "/privacy.html"), ("Settings page document", "/settings.html"),
    ("Retired replay explicitly disabled", "/api/replay"),
]


def test_routes() -> list[dict]:
    rows=[]
    for name, path in ROUTE_PATHS:
        response = requests.get(BASE + path, timeout=15)
        # Optional dataset reports may be unavailable until their local analysis is run.
        # Retired clinical-style endpoints should return their explicit 410-disabled response.
        if path == "/api/replay":
            expected, passed = "410 disabled", response.status_code == 410
        elif path.startswith("/api/pulmonary/") and "metrics" in path:
            expected, passed = "200 or 503", response.status_code in (200, 503)
        else:
            expected, passed = "200", response.status_code == 200
        rows.append({"Route": name, "Path": path, "HTTP": response.status_code,
                     "Expected": expected,
                     "Content type": response.headers.get("content-type", ""),
                     "Response preview": response.text[:350].replace("\n", " "),
                     "Check": "PASS" if passed else "FAIL"})
    return rows


WORKFLOW_ROWS = [
    {"Workflow": "Primary navigation", "Cases": "Check, Ring & anatomy, Study data, Deep Learning Lab", "Observed result": "Each sidebar link opened the matching route in an isolated browser tab.", "Check": "PASS"},
    {"Workflow": "Eight visual themes", "Cases": "Gold, Onyx, Doomsday, Red, Arctic, Rose, Athena, Batman", "Observed result": "All eight finish buttons became selected when clicked.", "Check": "PASS"},
    {"Workflow": "Sidebar collapse and restore", "Cases": "Collapse; expand", "Observed result": "ARIA expanded state changed false then true.", "Check": "PASS"},
    {"Workflow": "Deep Learning Lab animation", "Cases": "Grow network; replay growth", "Observed result": "Animation completed, returned to Replay growth, and replay completed.", "Check": "PASS"},
    {"Workflow": "Valid ICU form submission", "Cases": "Synthetic HR=91, O2Sat=97, Temp=37, Resp=18", "Observed result": "UI returned an experimental raw score and observed/imputed field counts.", "Check": "PASS"},
    {"Workflow": "Invalid ICU form submission", "Cases": "Synthetic Resp=-1510", "Observed result": "UI says INPUT NEEDS CHECK, gives bounds, returns no score, and blocks invalid request locally.", "Check": "PASS"},
    {"Workflow": "Browser console", "Cases": "Valid then invalid form submission", "Observed result": "0 errors or warnings after client-side validation was added.", "Check": "PASS"},
]


def style_sheet(ws, table_name: str):
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="17332E")
        cell.font = Font(name="Aptos", size=11, bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 34
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if cell.row % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="F1F5F3")
    widths = {
        "Input JSON (synthetic)": 70, "Output JSON": 90, "Response": 85,
        "Prompt (synthetic)": 58, "Response preview": 80,
        "Check": 12, "Error returned": 45, "Case name": 38, "Expected behavior": 28,
        "Input class": 32, "Route": 28, "Path": 45,
        "Workflow": 32, "Cases": 50, "Observed result": 90, "Expected": 20,
    }
    for col_idx, col_cells in enumerate(ws.columns,1):
        header = ws.cell(1,col_idx).value
        letter = ws.cell(1,col_idx).column_letter
        ws.column_dimensions[letter].width = widths.get(header, min(28,max(12,max(len(str(c.value or "")) for c in col_cells)+2)))
    if ws.max_row > 1:
        ref=f"A1:{ws.cell(ws.max_row,ws.max_column).coordinate}"
        table=Table(displayName=table_name,ref=ref)
        table.tableStyleInfo=TableStyleInfo(name="TableStyleMedium4",showFirstColumn=False,showLastColumn=False,showRowStripes=True,showColumnStripes=False)
        ws.add_table(table)


def main():
    started=datetime.now(timezone.utc)
    status=requests.get(f"{BASE}/api/models/icu-sepsis/status",timeout=10).json()
    assistant=requests.get(f"{BASE}/api/assistant/status",timeout=10).json()
    model_rows=test_model_inputs()
    chat_rows=test_chat()
    route_rows=test_routes()
    wb=Workbook()
    summary=wb.active
    summary.title="Summary"
    summary.append(["PlumoRing AI · Local Product Validation"])
    summary.append(["Generated at (UTC)",started.isoformat(timespec="seconds")])
    summary.append(["Model under test",status.get("model_type")])
    summary.append(["Architecture",status.get("architecture")])
    metrics=status.get("metrics",{})
    summary.append(["Held-out ROC-AUC",metrics.get("test_roc_auc")])
    summary.append(["Held-out average precision",metrics.get("test_average_precision")])
    summary.append(["Positive-label prevalence reference",metrics.get("no_skill_average_precision")])
    summary.append(["Held-out Brier score (uncalibrated)",metrics.get("test_brier_score_uncalibrated")])
    summary.append(["Deep-learning comparison candidates",len(metrics.get("candidate_validation_results",[]))])
    summary.append(["Candidate validation AP",json_cell([{x["name"]:round(x["average_precision"],5)} for x in metrics.get("candidate_validation_results",[])])])
    summary.append(["Synthetic prediction inputs",len(model_rows)])
    summary.append(["Valid score cases",sum(r["Expected behavior"]=="valid score" for r in model_rows)])
    summary.append(["Rejected input guard cases",sum(r["Expected behavior"]!="valid score" for r in model_rows)])
    summary.append(["Model cases passed",sum(r["Check"]=="PASS" for r in model_rows)])
    summary.append(["Model cases failed",sum(r["Check"]!="PASS" for r in model_rows)])
    summary.append(["Chat cases (incl. invalid request guards)",len(chat_rows)])
    summary.append(["Chat cases passed",sum(r["Check"]=="PASS" for r in chat_rows)])
    summary.append(["Page/API routes checked",len(route_rows)])
    summary.append(["Routes passed",sum(r["Check"]=="PASS" for r in route_rows)])
    summary.append(["Browser workflow checks",len(WORKFLOW_ROWS)])
    summary.append(["Browser workflow checks passed",sum(r["Check"]=="PASS" for r in WORKFLOW_ROWS)])
    summary.append(["Assistant mode",assistant.get("mode")])
    summary.append(["Language limitation", "Local reference mode returns English (en-IN), including when another language is requested; this is recorded, not treated as translation success."])
    summary.append(["Safety and scope", "Synthetic values only. ICU rows are hospital chart data, not ring measurements. Raw model score is uncalibrated and is not diagnosis, probability, alert, or care advice."])
    summary.append(["Boundary coverage", "Each of the 26 accepted input fields was tested at both documented broad API bounds, plus randomized typical-range sparse/full rows."])
    summary.append(["Known interface behavior checked", "Invalid values such as Resp = -1510 produce HTTP 400 and no score. Frontend now labels this as INPUT NEEDS CHECK, distinct from MODEL UNAVAILABLE."])
    summary.append(["Product health limitation", "Health API correctly continues to report deployment_status=not_ready and ring_validated=false; the research prototype is not a clinical product."])
    summary.column_dimensions["A"].width=45; summary.column_dimensions["B"].width=115
    summary.sheet_view.showGridLines=False
    summary.freeze_panes="A2"
    summary["A1"].fill=PatternFill("solid",fgColor="17332E");summary["A1"].font=Font(name="Aptos Display",size=18,bold=True,color="FFFFFF")
    for row in summary.iter_rows(min_row=2):
        row[0].font=Font(bold=True,color="17332E")
        for c in row: c.alignment=Alignment(vertical="top",wrap_text=True)
    for name, rows, headers, table_name in [
        ("100 Model Inputs",model_rows,list(model_rows[0]),"ModelInputCases"),
        ("Chat Variations",chat_rows,list(chat_rows[0]),"ChatCases"),
        ("Routes",route_rows,list(route_rows[0]),"RouteCases"),
    ]:
        ws=wb.create_sheet(name)
        ws.append(headers)
        for row in rows: ws.append([row.get(header,"") for header in headers])
        style_sheet(ws,table_name)
    ws=wb.create_sheet("Browser Workflows")
    ws.append(list(WORKFLOW_ROWS[0]))
    for row in WORKFLOW_ROWS: ws.append(list(row.values()))
    style_sheet(ws,"BrowserWorkflowCases")
    OUT.parent.mkdir(exist_ok=True)
    wb.save(OUT)
    print(json.dumps({"workbook":str(OUT),"model_cases":len(model_rows),"model_pass":sum(r['Check']=='PASS' for r in model_rows),"chat_cases":len(chat_rows),"chat_pass":sum(r['Check']=='PASS' for r in chat_rows),"route_checks":len(route_rows),"route_pass":sum(r['Check']=='PASS' for r in route_rows),"failures":[r for r in model_rows if r['Check']!='PASS']+[r for r in chat_rows if r['Check']!='PASS']+[r for r in route_rows if r['Check']!='PASS']},indent=2))

if __name__ == "__main__":
    main()
