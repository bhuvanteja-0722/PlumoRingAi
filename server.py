"""Local PlumoRing AI research interface and pulmonary-evidence API."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from flask import Flask, abort, jsonify, request, send_from_directory

from icu_sepsis_model import predict as predict_icu_sepsis, status as icu_sepsis_status, validate_record as validate_icu_record


ROOT = Path(__file__).resolve().parent


def _load_local_env() -> None:
    """Load simple KEY=value entries from an ignored local .env file."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        if entry.startswith("export "):
            entry = entry[7:].strip()
        if "=" not in entry:
            continue
        name, value = entry.split("=", 1)
        name, value = name.strip(), value.strip()
        if name and name.replace("_", "").isalnum() and name not in os.environ:
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ[name] = value


_load_local_env()
METRICS_PATH = ROOT / "models" / "pulmonary_feasibility_metrics.json"
COPD_PPG_METRICS_PATH = ROOT / "models" / "copd_ppg_screening_metrics.json"
AAMOS_METRICS_PATH = ROOT / "models" / "aamos_asthma_worsening_metrics.json"
OSASUD_METRICS_PATH = ROOT / "models" / "osasud_ppg_event_metrics.json"
TOLIFE_TREND_METRICS_PATH = ROOT / "models" / "tolife_personalized_trend_metrics.json"
HEALTHRING_METRICS_PATH = ROOT / "models" / "healthring_ring_vitals_metrics.json"
BIDMC_RR_METRICS_PATH = ROOT / "models" / "bidmc_ppg_respiratory_rate_metrics.json"
TOLIFE_ASSOCIATION_PATH = ROOT / "models" / "tolife_clinical_associations.json"
PHYSIONET_SEPSIS_METRICS_PATH = ROOT / "models" / "physionet_sepsis_icu_baseline_metrics.json"
MODEL_REPORTS = {
    METRICS_PATH.name: METRICS_PATH,
    COPD_PPG_METRICS_PATH.name: COPD_PPG_METRICS_PATH,
    AAMOS_METRICS_PATH.name: AAMOS_METRICS_PATH,
    OSASUD_METRICS_PATH.name: OSASUD_METRICS_PATH,
    TOLIFE_TREND_METRICS_PATH.name: TOLIFE_TREND_METRICS_PATH,
    HEALTHRING_METRICS_PATH.name: HEALTHRING_METRICS_PATH,
    BIDMC_RR_METRICS_PATH.name: BIDMC_RR_METRICS_PATH,
    TOLIFE_ASSOCIATION_PATH.name: TOLIFE_ASSOCIATION_PATH,
    PHYSIONET_SEPSIS_METRICS_PATH.name: PHYSIONET_SEPSIS_METRICS_PATH,
}
WEB_PAGES = {"favicon.svg", "responsive.css", "pages.css", "privacy.html", "settings.html", "404.html"}
ASSET_ALLOWLIST = {"anatomical-heart.glb", "visible-human-lungs.glb"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024

ASSISTANT_PROVIDER = os.environ.get("AI_PROVIDER", "auto").strip().lower()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.2-astra")
NVIDIA_MODEL = os.environ.get("NVIDIA_MODEL", "qwen/qwen3-next-80b-a3b-instruct")
NVIDIA_CHAT_URL = os.environ.get("NVIDIA_CHAT_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
CHAT_LANGUAGES = {
    "en-IN": "English (India)", "hi-IN": "Hindi", "bn-IN": "Bengali", "te-IN": "Telugu",
    "mr-IN": "Marathi", "ta-IN": "Tamil", "ur-IN": "Urdu", "gu-IN": "Gujarati",
    "kn-IN": "Kannada", "or-IN": "Odia", "ml-IN": "Malayalam", "pa-IN": "Punjabi",
    "as-IN": "Assamese", "ks-IN": "Kashmiri", "ne-IN": "Nepali", "sd-IN": "Sindhi",
    "kok-IN": "Konkani", "doi-IN": "Dogri", "mni-IN": "Manipuri (Meitei)", "brx-IN": "Bodo",
    "sa-IN": "Sanskrit", "mai-IN": "Maithili", "sat-IN": "Santali",
}
PULMONARY_CHAT_SOURCES = {
    "sepsis": {"title": "CDC · About sepsis", "url": "https://www.cdc.gov/sepsis/about/index.html"},
    "physionet sepsis": {"title": "PhysioNet · 2019 sepsis challenge", "url": "https://physionet.org/content/challenge-2019/1.0.0/"},
    "heart rate": {"title": "MedlinePlus · Fast heart rate", "url": "https://medlineplus.gov/ency/article/007855.htm"},
    "rapid breathing": {"title": "MedlinePlus · Rapid shallow breathing", "url": "https://www.medlineplus.gov/ency/article/007198.htm"},
    "lung disease": {"title": "MedlinePlus · Lung diseases", "url": "https://medlineplus.gov/lungdiseases.html"},
    "copd who": {"title": "WHO · COPD fact sheet", "url": "https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(copd)"},
    "asthma": {"title": "CDC · Asthma symptoms", "url": "https://www.cdc.gov/asthma/about/index.html"},
    "copd": {"title": "CDC · COPD symptoms", "url": "https://www.cdc.gov/copd/about/index.html"},
    "pneumonia": {"title": "NHS · Pneumonia", "url": "https://www.nhs.uk/conditions/pneumonia/"},
    "bronchitis": {"title": "NHS · Bronchitis", "url": "https://www.nhs.uk/conditions/bronchitis/"},
    "sleep apnea": {"title": "NHLBI · Sleep apnea symptoms", "url": "https://www.nhlbi.nih.gov/health/sleep-apnea/symptoms"},
    "breathing": {"title": "NHS · Shortness of breath", "url": "https://www.nhs.uk/symptoms/shortness-of-breath/"},
}
CHANNEL_RANGES = {
    "hr": (40, 190), "spo2": (70, 100), "rr": (8, 40), "wheeze": (0, 10),
    "temp": (0, 2.5), "imu": (-3, 3), "eda": (0, 1), "pm25": (0, 250),
}


@app.after_request
def prevent_stale_html(response):
    if response.mimetype == "text/html":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/assets/<path:filename>")
def assets(filename: str):
    if filename not in ASSET_ALLOWLIST:
        abort(404)
    asset_dir = ROOT / "assets"
    accepts_gzip = "gzip" in request.headers.get("Accept-Encoding", "").lower()
    compressed = asset_dir / f"{filename}.gz"
    if accepts_gzip and compressed.is_file():
        response = send_from_directory(asset_dir, compressed.name, conditional=True, max_age=60 * 60 * 24 * 30)
        response.headers["Content-Encoding"] = "gzip"
        response.headers["Content-Type"] = "model/gltf-binary"
        response.headers["Vary"] = "Accept-Encoding"
    else:
        response = send_from_directory(asset_dir, filename, conditional=True, max_age=60 * 60 * 24 * 30)
    response.headers["Cache-Control"] = "public, max-age=2592000, immutable"
    return response


@app.get("/models/<path:filename>")
def model_artifacts(filename: str):
    report_path = MODEL_REPORTS.get(filename)
    if report_path is None:
        abort(404)
    if not report_path.is_file():
        return jsonify({"error": "Pulmonary feasibility evaluation has not been run yet."}), 503
    return send_from_directory(report_path.parent, report_path.name)


@app.get("/<path:filename>")
def pages(filename: str):
    if filename not in WEB_PAGES:
        abort(404)
    return send_from_directory(ROOT, filename)


def _metrics() -> dict[str, Any]:
    if not METRICS_PATH.is_file():
        return {}
    try:
        value = json.loads(METRICS_PATH.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _validated_readings(value: Any, *, limit: int = 12) -> list[dict[str, float]]:
    if not isinstance(value, list) or not value or len(value) > limit:
        raise ValueError(f"Provide between 1 and {limit} saved readings.")
    cleaned: list[dict[str, float]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Each saved reading must be an object.")
        values = item.get("readings", item.get("sensors"))
        if isinstance(values, list) and len(values) == len(CHANNEL_RANGES):
            values = dict(zip(CHANNEL_RANGES, values))
        if not isinstance(values, dict) or set(values) != set(CHANNEL_RANGES):
            raise ValueError("Each saved reading must contain the eight supported channels.")
        row: dict[str, float] = {}
        for channel, (minimum, maximum) in CHANNEL_RANGES.items():
            try:
                number = float(values[channel])
            except (TypeError, ValueError):
                raise ValueError(f"The {channel} reading must be numeric.") from None
            if not math.isfinite(number) or number < minimum or number > maximum:
                raise ValueError(f"The {channel} reading is outside the supported range.")
            row[channel] = number
        cleaned.append(row)
    return cleaned


def _configured_api_key(variable: str) -> str | None:
    value = os.environ.get(variable, "").strip()
    if not value or value.lower().startswith(("replace-with-", "your-api-key")):
        return None
    return value


def _assistant_config() -> dict[str, str] | None:
    nvidia_key = _configured_api_key("NVIDIA_API_KEY")
    openai_key = _configured_api_key("OPENAI_API_KEY")
    provider = ASSISTANT_PROVIDER
    if provider == "auto":
        provider = "nvidia" if nvidia_key else "openai" if openai_key else ""
    if provider == "nvidia" and nvidia_key:
        return {"provider": "nvidia", "key": nvidia_key, "model": NVIDIA_MODEL, "url": NVIDIA_CHAT_URL}
    if provider == "openai" and openai_key:
        return {"provider": "openai", "key": openai_key, "model": OPENAI_MODEL, "url": "https://api.openai.com/v1/responses"}
    return None


def _chat_language(value: Any) -> str:
    language = value if isinstance(value, str) else "en-IN"
    return language if language in CHAT_LANGUAGES else "en-IN"


def _language_instruction(language: str) -> str:
    name = CHAT_LANGUAGES.get(language, CHAT_LANGUAGES["en-IN"])
    return f"Reply entirely in {name} ({language}). Use clear, natural wording and preserve medical terms accurately. Do not switch to English unless the user asks. If you cannot express a point safely in that language, say so plainly."


def _assistant_text(instructions: str, input_value: Any, *, max_output_tokens: int = 360) -> str:
    config = _assistant_config()
    if not config:
        raise RuntimeError("AI features are not configured. Add NVIDIA_API_KEY or OPENAI_API_KEY to the local .env file and restart the app.")
    provider = config["provider"]
    if provider == "nvidia":
        messages = [{"role": "system", "content": instructions}]
        if isinstance(input_value, list):
            messages.extend(input_value)
        else:
            messages.append({"role": "user", "content": str(input_value)})
        body_value = {"model": config["model"], "messages": messages, "max_tokens": max_output_tokens, "temperature": 0.2, "stream": False}
    else:
        body_value = {"model": config["model"], "instructions": instructions, "input": input_value, "max_output_tokens": max_output_tokens, "store": False}
    req = Request(config["url"], data=json.dumps(body_value).encode("utf-8"), headers={
        "Authorization": f"Bearer {config['key']}", "Content-Type": "application/json",
    }, method="POST")
    try:
        with urlopen(req, timeout=35) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        provider_name = "NVIDIA" if provider == "nvidia" else "OpenAI"
        if exc.code in {401, 403}:
            raise RuntimeError(f"The {provider_name} API key was not accepted. Check the key and its model access.") from None
        if exc.code == 429:
            raise RuntimeError(f"The {provider_name} API rate limit or account quota was reached. Check the API project limits.") from None
        raise RuntimeError(f"The {provider_name} API could not complete this request (HTTP {exc.code}).") from None
    except (URLError, TimeoutError):
        provider_name = "NVIDIA" if provider == "nvidia" else "OpenAI"
        raise RuntimeError(f"Could not reach the {provider_name} API. Check the internet connection and try again.") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RuntimeError("The AI provider returned an unreadable response.") from None
    if provider == "nvidia":
        choices = result.get("choices", []) if isinstance(result, dict) else []
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(content, list):
            answer = "\n".join(item.get("text", "") for item in content if isinstance(item, dict))
        else:
            answer = content if isinstance(content, str) else ""
    else:
        output: list[str] = []
        for item in result.get("output", []) if isinstance(result, dict) else []:
            if item.get("type") == "message":
                output.extend(part.get("text", "") for part in item.get("content", []) if part.get("type") == "output_text")
        answer = "\n".join(part for part in output if part)
    answer = answer.strip()
    if not answer:
        raise RuntimeError("The AI provider did not return a text answer. Please try again.")
    return answer[:5000]


@app.get("/api/assistant/status")
def assistant_status():
    config = _assistant_config()
    configured = config is not None
    provider = config["provider"] if config else "local-reference"
    return jsonify({
        "provider": {"nvidia": "NVIDIA NIM", "openai": "OpenAI", "local-reference": "Local pulmonary reference"}[provider],
        "configured": configured,
        "chat_available": True,
        "mode": provider,
        "model": config["model"] if configured else None,
        "supported_languages": CHAT_LANGUAGES,
        "speech_input": "browser",
        "speech_output": "browser",
        "topics": ["Sepsis", "Asthma", "COPD", "Bronchitis", "Pneumonia", "Sleep apnea", "Project and model questions"],
    })


def _local_chat_answer(
    question: str,
    readings: list[dict[str, float]] | None = None,
    icu_record: dict[str, float] | None = None,
    icu_score: float | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Answer a small, cited set of general questions without a remote AI key."""
    text = " ".join(question.lower().replace("’", "'").split())
    symptom_question = any(word in text for word in ("symptom", "simptom", "sign", "feel"))
    emergency = any(phrase in text for phrase in (
        "can't breathe", "cannot breathe", "can't talk", "gasping", "blue lips", "grey lips", "gray lips",
        "coughing blood", "cough up blood", "fainting", "confused suddenly",
    ))
    sources: list[dict[str, str]] = []
    if emergency:
        answer = (
            "Severe breathing difficulty, gasping or being unable to speak, blue/grey lips, coughing blood, fainting, "
            "or sudden confusion can be an emergency. Contact your local emergency service now. This chat and the "
            "ring prototype cannot assess or manage an emergency."
        )
        sources.append(PULMONARY_CHAT_SOURCES["breathing"])
    elif "sepsis" in text:
        answer = (
            "Sepsis is life-threatening organ dysfunction caused by the body's dysregulated response to infection. "
            "Model 1 uses one hourly ICU chart row to score only the PhysioNet 2019 SepsisLabel early-warning window, "
            "defined as up to six hours before clinician-recorded onset. The displayed raw score is uncalibrated: it "
            "is not a percent probability, diagnosis, alert, or treatment recommendation. It cannot identify the "
            "infection source or detect asthma, COPD, pneumonia, or another disease. The training data are ICU "
            "hospital records, not ring measurements, so this experiment does not show that the ring detects sepsis. "
            "The held-out results are internal to this dataset and do not establish clinical accuracy or performance "
            "at another hospital."
        )
        sources.extend((PULMONARY_CHAT_SOURCES["sepsis"], PULMONARY_CHAT_SOURCES["physionet sepsis"]))
    elif any(term in text for term in ("at rest", "resting", "was resting", "not exercising", "wasn't exercising", "wasnt exercising", "without exercise", "could it be an issue", "could it matter", "repeated readings", "keeps showing", "again and again", "many times")):
        latest = readings[-1] if readings else None
        measured = ""
        if latest:
            hr, rr = latest["hr"], latest["rr"]
            measured = f" In the latest shared demo snapshot, the entered pulse is {hr:g} bpm and breathing rate is {rr:g} per minute."
        answer = (
            "Yes—if a high pulse or fast breathing is truly present while resting, especially across repeated checks, it can deserve attention; an activity/exercise model label is not proof that you exercised and is not an all-clear. "
            "For adults, common resting reference examples are pulse 60–100 beats/min and breathing 12–20 breaths/min, though age, health, medicines, and circumstances matter."
            + measured + " Similar readings can occur with asthma or COPD symptoms, pneumonia or another infection, and non-lung causes such as fever, recent exertion/recovery, dehydration, pain, anxiety, some medicines, anemia, or a heart-rhythm problem. These are general possibilities to discuss with a clinician, not diseases inferred by this ring or chatbot. "
            "If repeated readings stay high after quiet rest, contact a clinician. Severe breathing difficulty, chest pain, fainting, blue/gray lips, or rapidly worsening symptoms need urgent medical attention."
        )
        sources.extend((PULMONARY_CHAT_SOURCES["heart rate"], PULMONARY_CHAT_SOURCES["rapid breathing"], PULMONARY_CHAT_SOURCES["pneumonia"], PULMONARY_CHAT_SOURCES["asthma"], PULMONARY_CHAT_SOURCES["copd"]))
    elif any(term in text for term in ("detect", "diagnos", "predict my", "do i have", "probability", "disease from", "model output")):
        answer = (
            "Model 1 is an experimental ICU-record model for the PhysioNet 2019 SepsisLabel early-warning window "
            "only. It scores ordinary ICU chart fields, not ring measurements. Its output is uncalibrated and is not "
            "a diagnosis, probability, alert, or clinical decision threshold. It does not detect asthma, COPD, "
            "pneumonia, bronchitis, or other diseases. Reliable ring-based disease research would require many "
            "people wearing the ring for longer periods with clinically confirmed outcomes and reference measurements."
        )
    elif "asthma" in text:
        answer = (
            "Asthma symptoms can include coughing, wheezing, chest tightness, and trouble breathing; they can vary "
            "over time. These symptoms have other possible causes, and this prototype cannot diagnose asthma. "
            "A clinician can assess persistent or concerning symptoms."
        )
        sources.append(PULMONARY_CHAT_SOURCES["asthma"])
    elif "copd" in text or "emphysema" in text:
        answer = (
            "Common COPD symptoms include frequent cough or wheeze, shortness of breath during everyday activities, "
            "trouble taking deep breaths, and extra mucus. Symptoms alone do not confirm COPD; clinical assessment "
            "is needed, and this prototype cannot diagnose it."
        )
        sources.extend((PULMONARY_CHAT_SOURCES["copd"], PULMONARY_CHAT_SOURCES["copd who"]))
    elif "lung disease" in text or "lung diseases" in text:
        answer = (
            "Lung disease is a broad term that includes airway conditions such as asthma and COPD, infections such as pneumonia, and other disorders affecting lung tissue or circulation. Similar symptoms and vital-sign changes can have many causes; this prototype cannot identify which condition, if any, is present."
        )
        sources.extend((PULMONARY_CHAT_SOURCES["lung disease"], PULMONARY_CHAT_SOURCES["copd who"]))
    elif any(term in text for term in ("sleep apnea", "sleep apnoea", "apnea", "apnoea")):
        answer = (
            "Sleep-apnea symptoms can include breathing pauses during sleep, loud snoring, gasping for air, and "
            "daytime sleepiness or tiredness. A healthcare professional may recommend a sleep study; this ring "
            "prototype cannot diagnose sleep apnea."
        )
        sources.append(PULMONARY_CHAT_SOURCES["sleep apnea"])
    elif "bronchitis" in text:
        answer = (
            "Bronchitis can cause a cough (sometimes with mucus), shortness of breath, chest discomfort when "
            "coughing, sore throat, runny nose, or fever. Similar symptoms occur with other conditions, so this "
            "prototype cannot confirm bronchitis. Seek medical advice if symptoms persist or worsen."
        )
        sources.append(PULMONARY_CHAT_SOURCES["bronchitis"])
    elif "pneumonia" in text or "infection" in text or symptom_question:
        answer = (
            "Chest infections such as pneumonia can involve cough, shortness of breath, "
            "fever, chest pain, body aches, or fatigue. These symptoms overlap across conditions, so a clinician "
            "must assess them. Arrange a check-up for persistent or worsening symptoms."
        )
        sources.extend((PULMONARY_CHAT_SOURCES["pneumonia"], PULMONARY_CHAT_SOURCES["bronchitis"]))
    elif any(term in text for term in ("project", "dataset", "research", "history", "score", "model", "ring")):
        answer = (
            "This is a software research prototype. Model 1 uses named ICU chart values to score the PhysioNet "
            "2019 SepsisLabel early-warning target only. Its score is uncalibrated and is not a diagnosis or "
            "probability. The ICU data do not validate the proposed ring, and this model does not classify other "
            "diseases. You can ask about sepsis, asthma, COPD, bronchitis, pneumonia, or sleep-apnea symptoms for education."
        )
    else:
        answer = (
            "I can answer a limited set of general health and project questions locally. Try asking about sepsis, "
            "asthma, COPD, bronchitis, pneumonia, sleep apnea, or how PlumoRing's research results work. "
            "I cannot diagnose a condition from readings."
        )
    if icu_record:
        field_names = {
            "HR": "heart rate", "O2Sat": "oxygen saturation", "Temp": "body temperature",
            "SBP": "systolic blood pressure", "MAP": "mean arterial pressure",
            "DBP": "diastolic blood pressure", "Resp": "breathing rate", "EtCO2": "end-tidal carbon dioxide",
            "BaseExcess": "base excess", "HCO3": "bicarbonate", "FiO2": "inspired oxygen fraction",
            "pH": "blood acidity (pH)", "PaCO2": "arterial carbon dioxide pressure", "SaO2": "arterial oxygen saturation",
            "BUN": "blood urea nitrogen", "Creatinine": "creatinine", "Glucose": "glucose", "Lactate": "lactate",
            "Potassium": "potassium", "Hgb": "hemoglobin", "WBC": "white blood cell count",
            "Platelets": "platelet count", "Age": "age as recorded in the dataset", "Gender": "dataset-coded gender",
            "HospAdmTime": "hours from hospital admission", "ICULOS": "hours in ICU at the chart row",
        }
        field_list = ", ".join(f"{field_names.get(key, key)} ({key})" for key in sorted(icu_record))
        answer += f" The current example attached to this chat contains {len(icu_record)} named ICU chart fields ({field_list})."
        if icu_score is not None:
            answer += f" Its matching model output is {icu_score:.4f} on an uncalibrated 0-to-1 classifier scale. This is not a percent chance: it only expresses the model's relative output for the dataset label, and there is no validated cutoff. A low score cannot rule out sepsis; a high score cannot confirm it."
        answer += " The dataset label refers to an early-warning interval before clinician-recorded sepsis onset in ICU data. The model does not know whether readings were taken during exercise or at rest. These are hospital chart values, not ring readings; the form shows each measurement's unit, and I can explain the dataset target, but cannot determine a person's condition from this example."
    answer += "\n\nThis is general information, not a diagnosis or treatment plan."
    return answer, sources


@app.post("/api/assistant/insights")
def assistant_insights():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        readings = _validated_readings(payload.get("readings"))
        context = json.dumps(readings, separators=(",", ":"))
        language = _chat_language(payload.get("language"))
        answer = _assistant_text(
            _language_instruction(language) + " You are an educational assistant inside a pulmonary research prototype. Summarize only observable changes in the supplied numeric readings. Do not diagnose, name a likely disease, give probabilities, classify severity, or recommend treatment or medication. These are manually entered demo snapshots, not validated ring data, and the model has no pulmonary disease labels. Give a brief neutral trend summary and general low-risk lung-health habits; say that persistent or concerning symptoms merit a clinician check-up. If the data are too sparse, say so. Do not infer age, sex, height, weight, or identity.",
            "Summarize these recent readings as a short, plain-language research preview.\n" + context,
            max_output_tokens=300,
        )
        config = _assistant_config()
        return jsonify({"answer": answer, "model": config["model"] if config else None, "provider": config["provider"] if config else None, "language": language})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        code = 503 if _assistant_config() is None else 502
        return jsonify({"error": str(exc)}), code


@app.post("/api/assistant/chat")
def assistant_chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > 12:
        return jsonify({"error": "Send between 1 and 12 recent chat messages."}), 400
    include_history = bool(payload.get("include_readings"))
    language = _chat_language(payload.get("language"))
    message_limit = 4000 if include_history else 1200
    cleaned_messages: list[dict[str, str]] = []
    total_chars = 0
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
            return jsonify({"error": "Chat messages must have a user or assistant role."}), 400
        content = message.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > message_limit:
            return jsonify({"error": f"Each chat message must contain 1 to {message_limit:,} characters."}), 400
        total_chars += len(content)
        role = message["role"]
        if not cleaned_messages and role == "assistant":
            continue
        if cleaned_messages and cleaned_messages[-1]["role"] == role:
            cleaned_messages[-1]["content"] += "\n" + content.strip()
        else:
            cleaned_messages.append({"role": role, "content": content.strip()})
    if total_chars > 6000:
        return jsonify({"error": "The recent chat is too long. Clear the chat or shorten the messages."}), 400
    if not any(message["role"] == "user" for message in cleaned_messages):
        return jsonify({"error": "Add a user message before asking the chatbot."}), 400
    icu_record = None
    icu_score = None
    if payload.get("icu_record") is not None:
        try:
            icu_record = validate_icu_record(payload["icu_record"])
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    if payload.get("icu_score") is not None:
        if icu_record is None:
            return jsonify({"error": "Attach the current ICU chart row with its model score."}), 400
        try:
            icu_score = float(payload["icu_score"])
        except (TypeError, ValueError):
            return jsonify({"error": "The attached ICU model score must be numeric."}), 400
        if not math.isfinite(icu_score) or not 0 <= icu_score <= 1:
            return jsonify({"error": "The attached ICU model score is outside its valid numeric range."}), 400
    icu_context = ""
    if icu_record is not None:
        icu_context = "\n\nThe user explicitly attached the current named ICU chart fields for an educational explanation. These are hospital chart data, not ring readings. Do not diagnose, infer a likely disease, or describe the model score as a personal probability."
        icu_context += "\nICU chart fields: " + json.dumps(icu_record, separators=(",", ":"))
        if icu_score is not None:
            icu_context += f"\nLatest matching PhysioNet SepsisLabel raw score: {icu_score:.8f} (uncalibrated; not a probability, diagnosis, alert, or clinical threshold)."
    if _assistant_config() is None:
        question = next((message["content"] for message in reversed(cleaned_messages) if message["role"] == "user"), "")
        if not question:
            return jsonify({"error": "Add a user message before asking the local reference chat."}), 400
        readings = None
        if include_history:
            try:
                readings = _validated_readings(payload.get("readings"))
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        answer, sources = _local_chat_answer(question, readings, icu_record, icu_score)
        return jsonify({"answer": answer, "mode": "local-reference", "sources": sources, "requested_language": language, "response_language": "en-IN"})
    readings_context = ""
    if include_history:
        try:
            readings = _validated_readings(payload.get("readings"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        readings_context = "\nThe user explicitly included recent demo readings. They are not diagnostic or validated ring measurements. Discuss only their numeric trend, and do not infer a disease: " + json.dumps(readings, separators=(",", ":"))
        for message in reversed(cleaned_messages):
            if message["role"] == "user":
                message["content"] += readings_context
                break
    if icu_context:
        for message in reversed(cleaned_messages):
            if message["role"] == "user":
                message["content"] += icu_context
                break
    try:
        answer = _assistant_text(
            _language_instruction(language) + " You are PlumoRing AI's educational health-research chatbot. Model 1 is a research-only model trained on PhysioNet 2019 ICU chart data to score that dataset's SepsisLabel early-warning window only. The score is uncalibrated, not a percent probability, diagnosis, alert, or care threshold. It does not detect other diseases and is not based on ring data. Explain sepsis accurately when asked. Clearly distinguish ICU-record experiment results from the proposed ring: reliable ring disease research needs many people wearing it over longer periods with clinically confirmed outcomes and reference measurements. Never diagnose, infer a likely disease from readings, estimate personal disease probability, or give treatment/medication instructions. You may discuss possible diseases only as broad education and never as inferred from a user's values. For persistent or concerning symptoms suggest a qualified clinician. For severe breathing difficulty, blue/grey lips, fainting, or other emergency symptoms advise local emergency services now. Do not infer age, sex, height, weight, or identity. No medical tools are available.",
            cleaned_messages,
            max_output_tokens=450,
        )
        config = _assistant_config()
        return jsonify({"answer": answer, "mode": config["provider"] if config else "local-reference", "provider": config["provider"] if config else None, "model": config["model"] if config else None, "requested_language": language, "response_language": language})
    except RuntimeError as exc:
        code = 503 if _assistant_config() is None else 502
        return jsonify({"error": str(exc)}), code


@app.get("/api/health")
def health():
    report = _metrics()
    model_1_status = icu_sepsis_status()
    return jsonify({
        "ready": False,
        "model_version": report.get("model_version", "pulmonary-evidence-pending"),
        "task": "research-only ICU chart-row score for the PhysioNet 2019 SepsisLabel early-warning target",
        "disease_diagnosis_supported": [],
        "candidate_meets_exploratory_gate": report.get("candidate_meets_exploratory_gate", False),
        "candidate_gate_scope": "TOLIFE COPD exacerbation forecasting only; this is not a diagnosis or an overall project readiness check.",
        "deployment_status": "not_ready",
        "ring_validated": False,
        "continuous_ring_stream": False,
        "model_1_research_preview": model_1_status,
        "notices": [
            "Model 1 scores only an ICU dataset sepsis early-warning label; it is not a diagnosis, calibrated probability, or patient-facing risk score.",
            "The ICU model uses hospital-charted values and lab tests, not ring data; it does not validate the proposed ring.",
            "HealthRing provides partial-subset ring-vital estimation only; it has no pulmonary disease labels.",
            "The BIDMC respiratory-rate model did not transfer to HealthRing better than a mean baseline.",
            "The public COPD cohort uses smartwatch, mattress, mobility and spirometer-related sensors, not this proposed ring.",
            "The current grouped evaluation did not beat the no-skill reference; do not use for medical decisions.",
            "The separate PPG experiment has six independent people and is not a validated COPD detector.",
            "The AAMOS-00 asthma result is retrospective weekly classification and fails the held-out sensitivity gate.",
            "OSASUD showed an exploratory signal for annotated apnea/hypopnea windows, but model selection is optimistic; it is not a sleep-apnea diagnosis and uses hospital finger PPG, not this ring.",
            "The personalized TOLIFE trend baseline also failed its no-skill comparison on a small eligible subset; no alert is available.",
            "A larger 2026 continuous COPD wearable study has restricted participant data and has not been evaluated by PlumoRing AI.",
        ],
    })


@app.get("/api/models/icu-sepsis/status")
def icu_sepsis_model_status():
    return jsonify(icu_sepsis_status())


@app.post("/api/models/icu-sepsis/predict")
def icu_sepsis_model_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or set(payload) != {"record"}:
        return jsonify({"error": "Request body must contain only one named ICU chart record."}), 400
    try:
        return jsonify(predict_icu_sepsis(payload["record"]))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc), "status": icu_sepsis_status()}), 503


@app.get("/api/pulmonary/metrics")
def pulmonary_metrics():
    report = _metrics()
    if not report:
        return jsonify({"error": "Pulmonary feasibility evaluation has not been run yet."}), 503
    return jsonify(report)


@app.get("/api/pulmonary/copd-ppg-metrics")
def copd_ppg_metrics():
    if not COPD_PPG_METRICS_PATH.is_file():
        return jsonify({"error": "The COPD/PPG feasibility evaluation has not been run yet."}), 503
    try:
        report = json.loads(COPD_PPG_METRICS_PATH.read_text())
    except (OSError, ValueError):
        return jsonify({"error": "The COPD/PPG feasibility report is unavailable."}), 503
    return jsonify(report)


@app.get("/api/pulmonary/aamos-metrics")
def aamos_metrics():
    if not AAMOS_METRICS_PATH.is_file():
        return jsonify({"error": "The AAMOS-00 asthma-worsening evaluation has not been run yet."}), 503
    try:
        report = json.loads(AAMOS_METRICS_PATH.read_text())
    except (OSError, ValueError):
        return jsonify({"error": "The AAMOS-00 aggregate report is unavailable."}), 503
    return jsonify(report)


@app.get("/api/pulmonary/osasud-metrics")
def osasud_metrics():
    if not OSASUD_METRICS_PATH.is_file():
        return jsonify({"error": "The OSASUD PPG event evaluation has not been run yet."}), 503
    try:
        report = json.loads(OSASUD_METRICS_PATH.read_text())
    except (OSError, ValueError):
        return jsonify({"error": "The OSASUD aggregate report is unavailable."}), 503
    return jsonify(report)


@app.get("/api/pulmonary/tolife-trend-metrics")
def tolife_trend_metrics():
    if not TOLIFE_TREND_METRICS_PATH.is_file():
        return jsonify({"error": "The TOLIFE personalized trend evaluation has not been run yet."}), 503
    try:
        report = json.loads(TOLIFE_TREND_METRICS_PATH.read_text())
    except (OSError, ValueError):
        return jsonify({"error": "The TOLIFE personalized trend report is unavailable."}), 503
    return jsonify(report)


def _serve_aggregate_report(path: Path, label: str):
    if not path.is_file():
        return jsonify({"error": f"The {label} aggregate report has not been generated yet."}), 503
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return jsonify({"error": f"The {label} aggregate report is unavailable."}), 503
    return jsonify(report)


def _read_aggregate_report(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@app.get("/api/pulmonary/research-snapshot")
def pulmonary_research_snapshot():
    copd = _read_aggregate_report(METRICS_PATH)
    ppg = _read_aggregate_report(COPD_PPG_METRICS_PATH)
    asthma = _read_aggregate_report(AAMOS_METRICS_PATH)
    apnea = _read_aggregate_report(OSASUD_METRICS_PATH)
    trend = _read_aggregate_report(TOLIFE_TREND_METRICS_PATH)

    rf = copd.get("models", {}).get("random_forest", {})
    prevalence = copd.get("naive_average_precision_reference")
    ppg_logistic = ppg.get("duration_variants", {}).get("2s", {}).get("models", {}).get("regularized_logistic", {})
    asthma_result = asthma.get("nested_model_selection", {}).get("metrics", {})
    asthma_operating = asthma.get("nested_model_selection", {}).get("operating_point", {})
    apnea_result = apnea.get("best_candidate_metrics", {})
    trend_result = trend.get("metrics", {})
    trend_prevalence = trend.get("no_skill_average_precision_reference_equal_participant_weight")

    tracks = [
        {
            "id": "copd-flare",
            "condition": "COPD exacerbation forecast",
            "dataset": "TOLIFE · 68 eligible participants (86 with reading files)",
            "status": "research gate failed",
            "target": "Moderate/severe flare within seven days among people already diagnosed with COPD.",
            "roc_auc": rf.get("grouped_oof_roc_auc"),
            "average_precision": rf.get("grouped_oof_average_precision"),
            "reference_average_precision": prevalence,
            "note": "Grouped daily-data study on non-ring devices; no patient-facing model.",
        },
        {
            "id": "copd-ppg",
            "condition": "COPD vs control from PPG",
            "dataset": "Public COPD PPG · 6 independent people (4 COPD, 2 controls)",
            "status": "research gate failed",
            "target": "Participant-held-out COPD/control feasibility comparison.",
            "roc_auc": ppg_logistic.get("participant_level_roc_auc"),
            "average_precision": ppg_logistic.get("participant_level_average_precision"),
            "reference_average_precision": ppg.get("no_skill_average_precision_reference"),
            "note": "The 2-second logistic result is one of six durations on the same six people; not a diagnostic test.",
        },
        {
            "id": "asthma-worsening",
            "condition": "Asthma treatment-worsening week",
            "dataset": "AAMOS-00 · smartwatch summaries and weekly questionnaire",
            "status": "research gate failed",
            "target": "Past-week steroid use above usual among adults already diagnosed with asthma.",
            "roc_auc": asthma_result.get("roc_auc_equal_participant_weight"),
            "average_precision": asthma_result.get("average_precision_equal_participant_weight"),
            "sensitivity": asthma_operating.get("sensitivity_equal_participant_weight"),
            "participants": asthma.get("counts", {}).get("eligible_participants"),
            "note": "Retrospective weekly worsening label, not asthma diagnosis or future-attack detection.",
        },
        {
            "id": "apnea-events",
            "condition": "Apnea/hypopnea event windows",
            "dataset": "OSASUD · overnight hospital finger PPG + PSG labels",
            "status": "exploratory; external validation needed",
            "target": "Annotated apnea/hypopnea events in 30-second hospital windows.",
            "roc_auc": apnea_result.get("roc_auc_equal_participant_weight"),
            "average_precision": apnea_result.get("average_precision_equal_participant_weight"),
            "reference_average_precision": apnea.get("naive_average_precision_reference_equal_participant_weight"),
            "participants": apnea.get("counts", {}).get("source_participants"),
            "note": "Event-window screening is not sleep-apnea diagnosis and does not validate the proposed ring.",
        },
        {
            "id": "copd-personal-trend",
            "condition": "Personalized COPD flare trend",
            "dataset": "TOLIFE · sparse daily readings",
            "status": "research baseline failed",
            "target": "Seven-day flare-window ranking using a personal 14-day baseline.",
            "roc_auc": trend_result.get("roc_auc_equal_participant_weight"),
            "average_precision": trend_result.get("average_precision_equal_participant_weight"),
            "reference_average_precision": trend_prevalence,
            "participants": trend.get("counts", {}).get("participants"),
            "note": "Training-free research baseline; it did not beat its no-skill reference.",
        },
        {
            "id": "infection-no-match",
            "condition": "Pneumonia / bronchitis / respiratory infection",
            "dataset": "No matched dataset in this project",
            "status": "not testable with available labels",
            "target": "No ring-compatible, clinically labeled infection cohort is available here.",
            "note": "No test result or disease prediction was created for these conditions.",
        },
    ]
    return jsonify({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Aggregate dataset evaluation summaries only; no personal readings or patient-level predictions.",
        "tracks": tracks,
    })


@app.get("/api/pulmonary/healthring-vitals-metrics")
def healthring_vitals_metrics():
    return _serve_aggregate_report(HEALTHRING_METRICS_PATH, "HealthRing vitals")


@app.get("/api/pulmonary/bidmc-rr-metrics")
def bidmc_rr_metrics():
    return _serve_aggregate_report(BIDMC_RR_METRICS_PATH, "BIDMC respiratory-rate")


@app.get("/api/pulmonary/tolife-associations")
def tolife_associations():
    return _serve_aggregate_report(TOLIFE_ASSOCIATION_PATH, "TOLIFE clinical-association")


@app.get("/api/replay")
def legacy_replay():
    return jsonify({"error": "The retired hospital replay is not part of this pulmonary research workspace."}), 410


@app.post("/api/score-window")
def legacy_score_window():
    return jsonify({"error": "No patient-facing pulmonary inference endpoint is available. The COPD and asthma studies failed their research gates; OSASUD only screened overnight hospital event windows and does not diagnose a disease or validate this ring."}), 410


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
