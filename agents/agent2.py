from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
import re
import subprocess
from typing import Iterable
from urllib.parse import urlsplit

import requests


@dataclass
class DiagnosticOutput:
    label: str
    pathology: str
    confidence: float
    severity: str
    concordance: str
    decision: str
    argumentation: str
    recommendation: str
    warning: str

    def to_dict(self) -> dict:
        return asdict(self)


def _get_secret(key: str) -> str | None:
    value = os.getenv(key)
    if value is not None and str(value).strip():
        return value

    # Streamlit runtime overrides (optional):
    # - allow setting keys via widgets (st.session_state)
    # - allow setting keys via secrets.toml (st.secrets)
    try:
        import streamlit as st  # type: ignore

        try:
            session_value = st.session_state.get(key)
        except Exception:
            session_value = None

        if session_value is not None and str(session_value).strip():
            return str(session_value)

        try:
            if key in st.secrets:
                secret_value = st.secrets[key]
                if secret_value is not None and str(secret_value).strip():
                    return str(secret_value)
        except Exception:
            pass
    except Exception:
        pass

    return None


def _normalize_url(value: str) -> str:
    value = value.strip()
    if not value:
        return value

    if not (value.startswith("http://") or value.startswith("https://")):
        value = f"http://{value}"

    parsed = urlsplit(value)
    if not parsed.scheme or not parsed.netloc:
        return value

    return f"{parsed.scheme}://{parsed.netloc}"


def _llm_backend() -> str:
    backend = (_get_secret("MEDAI_LLM_BACKEND") or "auto").strip().lower()
    if backend not in {"auto", "ollama", "groq"}:
        return "auto"
    return backend


def _llm_temperature() -> float:
    raw = (_get_secret("MEDAI_LLM_TEMPERATURE") or "0.2").strip()
    try:
        return float(raw)
    except ValueError:
        return 0.2


def _ollama_base_url() -> str:
    raw = (
        _get_secret("MEDAI_OLLAMA_HOST")
        or _get_secret("OLLAMA_HOST")
        or "http://127.0.0.1:11434"
    )
    return _normalize_url(raw).rstrip("/")


def _ollama_generate(prompt: str, *, model: str, timeout_s: int, json_mode: bool) -> str | None:
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": _llm_temperature()},
    }
    if json_mode:
        payload["format"] = "json"

    try:
        resp = requests.post(
            f"{_ollama_base_url()}/api/generate",
            json=payload,
            timeout=(3.0, float(timeout_s)),
        )
    except requests.RequestException:
        return None

    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    text = str(data.get("response", "")).strip()
    return text or None


def _ollama_list_models(timeout_s: float = 3.0) -> list[str] | None:
    try:
        resp = requests.get(
            f"{_ollama_base_url()}/api/tags",
            timeout=(2.0, float(timeout_s)),
        )
    except requests.RequestException:
        return None

    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    models: list[str] = []
    for item in data.get("models", []) or []:
        try:
            name = str(item.get("name", "")).strip()
        except Exception:
            continue
        if name:
            models.append(name)

    return models


def _groq_model(default: str) -> str:
    return (_get_secret("MEDAI_GROQ_MODEL") or _get_secret("GROQ_MODEL") or default).strip()


def _groq_chat(prompt: str, *, model: str, timeout_s: int, json_mode: bool) -> str | None:
    api_key = _get_secret("MEDAI_GROQ_API_KEY") or _get_secret("GROQ_API_KEY")
    if not api_key:
        return None

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": _llm_temperature(),
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=body,
            timeout=(10.0, float(timeout_s)),
        )
    except requests.RequestException:
        return None

    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
    except Exception:
        return None

    content = str(content).strip()
    return content or None


def _groq_list_models(timeout_s: float = 8.0) -> list[str] | None:
    api_key = _get_secret("MEDAI_GROQ_API_KEY") or _get_secret("GROQ_API_KEY")
    if not api_key:
        return None

    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=(5.0, float(timeout_s)),
        )
    except requests.RequestException:
        return None

    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    models: list[str] = []
    for item in data.get("data", []) or []:
        try:
            model_id = str(item.get("id", "")).strip()
        except Exception:
            continue
        if model_id:
            models.append(model_id)

    return models


def _llm_generate(
    prompt: str,
    *,
    model_name: str,
    timeout_s: int,
    json_mode: bool,
) -> str | None:
    backend = _llm_backend()

    if backend in {"auto", "ollama"}:
        ollama_model = (_get_secret("MEDAI_OLLAMA_MODEL") or model_name).strip() or model_name
        text = _ollama_generate(prompt, model=ollama_model, timeout_s=timeout_s, json_mode=json_mode)
        if text is not None:
            return text
        if backend == "ollama":
            return None

    if backend in {"auto", "groq"}:
        groq_default = "llama-3.1-8b-instant"
        if ":" in model_name:
            model_for_groq = groq_default
        else:
            model_for_groq = model_name or groq_default
        groq_model = _groq_model(model_for_groq)
        text = _groq_chat(prompt, model=groq_model, timeout_s=timeout_s, json_mode=json_mode)
        if text is not None:
            return text

    return None


def llm_healthcheck(
    *,
    model_name: str = "llama3:8b",
    verify_groq: bool = False,
) -> dict:
    backend = _llm_backend()

    selected_ollama_model = (_get_secret("MEDAI_OLLAMA_MODEL") or model_name).strip() or model_name
    selected_groq_model = _groq_model("llama-3.1-8b-instant")

    status: dict = {
        "backend": backend,
        "ok": False,
        "provider": None,
        "ollama": {
            "base_url": _ollama_base_url(),
            "reachable": False,
            "model": selected_ollama_model,
            "model_available": None,
            "models": [],
            "detail": "",
        },
        "groq": {
            "configured": bool(_get_secret("MEDAI_GROQ_API_KEY") or _get_secret("GROQ_API_KEY")),
            "verified": False,
            "model": selected_groq_model,
            "models": [],
            "detail": "",
        },
    }

    # Ollama (local)
    if backend in {"auto", "ollama"}:
        models = _ollama_list_models()
        if models is None:
            status["ollama"]["detail"] = "Unreachable (is Ollama running and accessible?)"
        else:
            status["ollama"]["reachable"] = True
            status["ollama"]["models"] = models[:25]
            status["ollama"]["model_available"] = selected_ollama_model in models
            if status["ollama"]["model_available"]:
                status["ollama"]["detail"] = "OK"
            else:
                status["ollama"]["detail"] = "Server OK, but model not pulled"

            if backend == "ollama":
                status["ok"] = True
                status["provider"] = "ollama"

    # Groq (cloud) - verify only on demand to avoid repeated network calls
    if backend in {"auto", "groq"}:
        if status["groq"]["configured"]:
            if verify_groq or backend == "groq":
                models = _groq_list_models()
                if models is None:
                    status["groq"]["detail"] = "Configured, but not reachable (check network/API key)"
                else:
                    status["groq"]["verified"] = True
                    status["groq"]["models"] = models[:50]
                    status["groq"]["detail"] = "OK"
                    if backend == "groq":
                        status["ok"] = True
                        status["provider"] = "groq"
            else:
                status["groq"]["detail"] = "Configured (not verified)"
                if backend == "groq":
                    status["ok"] = True
                    status["provider"] = "groq"
        else:
            status["groq"]["detail"] = "Not configured (missing GROQ_API_KEY)"

    # Auto selection: prefer Ollama if reachable, otherwise Groq if configured.
    if backend == "auto":
        if status["ollama"]["reachable"]:
            status["ok"] = True
            status["provider"] = "ollama"
        elif status["groq"]["configured"]:
            status["ok"] = True
            status["provider"] = "groq"

    return status


def _build_argumentation(agent1_report: str, symptoms: str, probability: float) -> str:
    return (
        f"Le rapport Agent 1 indique des anomalies radiographiques compatibles avec une atteinte "
        f"infectieuse (score image {probability:.1%}). Symptomes rapportes: {symptoms.strip() or 'non specifies'}. "
        "La fusion image + clinique renforce l'hypothese de pneumonie communautaire."
    )


def run_agent2(agent1_report: str, symptoms: str, vital_signs: list[str], probability: float) -> DiagnosticOutput:
    suspicious_vitals   = len(vital_signs)
    boosted_confidence  = min(0.99, probability + 0.04 * suspicious_vitals)

    merged_text = (
        f"[Rapport Agent1]\n{agent1_report}\n\n"
        f"[Symptomes]\n{symptoms or 'non specifies'}\n\n"
        f"[Signes vitaux anormaux]\n{', '.join(vital_signs) or 'Aucun'}\n\n"
        f"[Score image Agent1]\n{probability:.1%}"
    )

    prompt = f"""Tu es le Dr. IA, medecin specialiste en pneumologie.
Analyse ce texte et reponds UNIQUEMENT en JSON valide, sans texte avant ni apres.

Texte:
{merged_text}

Reponds avec exactement ces champs:
{{"label": "POSITIF ou NEGATIF", "pathology": "nom pathologie", "confidence": 0.00, "severity": "Moderee|Faible|Severe", "concordance": "Elevee|Moyenne|Faible", "decision": "action recommandee", "argumentation": "raisonnement 2 phrases", "recommendation": "prochaine etape", "warning": "limite IA"}}

JSON:"""

    raw_llm = _llm_generate(prompt, model_name="llama3:8b", timeout_s=60, json_mode=True)
    if raw_llm:
        clean_llm = re.sub(r"```(?:json)?|```", "", raw_llm).strip()
        match_llm = re.search(r"\{.*\}", clean_llm, re.DOTALL)
        if match_llm:
            try:
                data_llm = json.loads(match_llm.group())
            except Exception:
                data_llm = None

            if isinstance(data_llm, dict):
                return DiagnosticOutput(
                    label          = data_llm.get("label", "NEGATIF"),
                    pathology      = data_llm.get("pathology", "Indetermine"),
                    confidence     = float(data_llm.get("confidence", boosted_confidence)),
                    severity       = data_llm.get("severity", "Faible"),
                    concordance    = data_llm.get("concordance", "Moyenne"),
                    decision       = data_llm.get("decision", "Surveillance clinique"),
                    argumentation  = data_llm.get("argumentation", _build_argumentation(agent1_report, symptoms, boosted_confidence)),
                    recommendation = data_llm.get("recommendation", "Reevaluation sous 24-48h"),
                    warning        = data_llm.get("warning", "Aide au diagnostic uniquement - validation medicale obligatoire."),
                )

    try:
        result = subprocess.run(
            ["ollama", "run", "llama3:8b", "--nowordwrap", prompt],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            encoding="utf-8",
        )
        if result.returncode == 0 and result.stdout.strip():
            raw   = result.stdout.strip()
            clean = re.sub(r"```(?:json)?|```", "", raw).strip()
            match = re.search(r'\{.*\}', clean, re.DOTALL)
            if match:
                data = json.loads(match.group())
                return DiagnosticOutput(
                    label          = data.get("label", "NEGATIF"),
                    pathology      = data.get("pathology", "Indetermine"),
                    confidence     = float(data.get("confidence", boosted_confidence)),
                    severity       = data.get("severity", "Faible"),
                    concordance    = data.get("concordance", "Moyenne"),
                    decision       = data.get("decision", "Surveillance clinique"),
                    argumentation  = data.get("argumentation", _build_argumentation(agent1_report, symptoms, boosted_confidence)),
                    recommendation = data.get("recommendation", "Reevaluation sous 24-48h"),
                    warning        = data.get("warning", "Aide au diagnostic uniquement — validation medicale obligatoire."),
                )
    except Exception:
        pass  # fallback ci-dessous si Ollama indisponible

    # ── Fallback déterministe si Ollama est indisponible ──────────────────
    if boosted_confidence >= 0.58:
        label = "POSITIF"; pathology = "Pneumonie bacterienne probable"
        severity = "Moderee"; concordance = "Elevee"
        decision = "Hospitaliser / antibiotherapie a discuter"
        recommendation = "Verifier NFS/CRP, gaz du sang si necessaire, surveillance SpO2 et avis pneumologue."
    else:
        label = "NEGATIF"; pathology = "Pas d'atteinte pneumonique franche"
        severity = "Faible"; concordance = "Moyenne"
        decision = "Surveillance clinique"
        recommendation = "Reevaluation clinique sous 24-48h, repetition imagerie si aggravation."

    return DiagnosticOutput(
        label=label, pathology=pathology, confidence=boosted_confidence,
        severity=severity, concordance=concordance, decision=decision,
        argumentation=_build_argumentation(agent1_report, symptoms, boosted_confidence),
        recommendation=recommendation,
        warning="Ceci est une aide au diagnostic. Toute decision medicale doit etre validee par un medecin qualifie.",
    )


def _history_to_text(messages: Iterable[dict]) -> str:
    lines = []
    for msg in messages:
        role = msg.get("role", "user")
        speaker = "DrIA" if role == "assistant" else "User"
        lines.append(f"{speaker}: {msg.get('content', '')}")
    return "\n".join(lines)


def _fallback_reply(question: str, diagnosis: DiagnosticOutput) -> str:
    question_l = question.lower()
    if "confiance" in question_l or "score" in question_l:
        return f"Le score de confiance estime est de {diagnosis.confidence:.1%}."
    if "pourquoi" in question_l or "argument" in question_l:
        return diagnosis.argumentation
    if "recommand" in question_l or "suite" in question_l:
        return diagnosis.recommendation
    return (
        f"Diagnostic actuel: {diagnosis.pathology} ({diagnosis.label}, {diagnosis.confidence:.1%}). "
        "Je peux preciser l'argumentation, la severite ou les prochaines etapes."
    )


def run_agent2_with_memory(
    messages: list[dict],
    diagnosis: DiagnosticOutput,
    model_name: str = "llama3:8b",
) -> str:
    if not messages:
        return _fallback_reply("", diagnosis)

    user_question = messages[-1]["content"]
    history = _history_to_text(messages[-12:]) # Augmenté pour une meilleure mémoire

    # Prompt Expert optimisé
    system_context = f"""Tu es le Dr. IA, un expert senior en pneumologie et imagerie médicale.
Ton rôle est d'interpréter les résultats et d'accompagner le clinicien ou le patient avec une expertise de haut niveau.

FICHE CLINIQUE DU PATIENT:
- Diagnostic suspecté : {diagnosis.pathology}
- Statut : {diagnosis.label}
- Certitude algorithmique : {diagnosis.confidence:.1%}
- Niveau de sévérité : {diagnosis.severity}
- Analyse des biomarqueurs/images : {diagnosis.argumentation}
- Protocole suggéré : {diagnosis.recommendation}

DIRECTIVES D'INTELLIGENCE :
1. RAISONNEMENT CLINIQUE : Ne te contente pas de citer les résultats. Si on te pose une question, fais le lien entre les signes cliniques (toux, fièvre) et les observations radiologiques (opacités, foyers).
2. CAPACITÉ D'EXPLICATION : Si l'utilisateur pose une question complexe ou générale, utilise ta base de connaissances médicale pour expliquer les mécanismes physiopathologiques.
3. ADAPTABILITÉ : Si l'utilisateur semble inquiet, adopte un ton rassurant mais restez factuel.
4. NUANCE : Rappelle subtilement que l'IA complète l'examen clinique mais ne remplace pas la palpation ou l'auscultation réelle.
5. CONCISION EXPERTE : Va droit au but, évite les répétitions inutiles du diagnostic si la question est précise.

HISTORIQUE DES ÉCHANGES :
{history}
"""
    
    # Structure de réponse forcée pour éviter les bavardages inutiles d'Ollama
    prompt = f"{system_context}\nQuestion : {user_question}\nRéponse structurée du Dr. IA :"

    reply_llm = _llm_generate(prompt, model_name=model_name, timeout_s=120, json_mode=False)
    if reply_llm:
        return reply_llm

    try:
        result = subprocess.run(
            ["ollama", "run", model_name, prompt],
            capture_output=True, 
            text=True, 
            timeout=120,
            check=False,
            encoding='utf-8'
        )
        
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
            
    except Exception as e:
        print(f"Erreur système Ollama: {e}")
        pass

    fallback = _fallback_reply(user_question, diagnosis)
    return (
        f"{fallback}\n\n"
        "Note: LLM backend unavailable. Configure Ollama or Groq to enable the real LLaMA assistant.\n"
        "- Ollama: start it locally and (optionally) set `OLLAMA_HOST` / `MEDAI_OLLAMA_HOST`.\n"
        "- Groq: set `GROQ_API_KEY` and (optionally) `MEDAI_LLM_BACKEND=groq`."
    )
