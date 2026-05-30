from __future__ import annotations

import os
import random
import time
from datetime import datetime
from html import escape
from io import BytesIO

from PIL import Image
import streamlit as st

from agents.agent1 import DenseNet121Agent1
from agents.agent2 import DiagnosticOutput, llm_healthcheck, run_agent2_with_memory
from pipeline.graph import node_agent1, node_agent2, node_fusion
from utils.report import generate_pdf_report


st.set_page_config(layout="wide", page_title="MedAI Vision")


DEFAULT_VISION_REPORT = (
    "No image has been analyzed yet. Upload a chest X-ray to start the Vision Expert."
)
DEFAULT_DIAGNOSIS_TEXT = (
    "The final diagnosis will be generated after combining the vision report with the clinical symptoms."
)
AI_WARNING_TEXT = (
    "Decision support only. Any medical decision must be validated by a qualified clinician."
)
CLINICAL_PARAMETER_OPTIONS = {
    "Fever / temperature": [
        "<37.5 deg C",
        "37.5-38.4 deg C",
        ">=38.5 deg C",
    ],
    "SpO2": [
        ">=95%",
        "90-94%",
        "<90%",
    ],
    "Respiratory rate": [
        "12-20/min",
        "21-29/min",
        ">=30/min",
    ],
    "Heart rate": [
        "60-100 bpm",
        "101-120 bpm",
        ">120 bpm",
    ],
    "Blood pressure": [
        "SBP 90-139 and DBP 60-89 mmHg",
        "SBP >=140 or DBP >=90 mmHg",
        "SBP <90 or DBP <60 mmHg",
    ],
    "Cough": [
        "No cough",
        "Dry cough",
        "Productive cough",
    ],
    "Dyspnea": [
        "No dyspnea",
        "Dyspnea on exertion",
        "Dyspnea at rest",
    ],
    "Chest pain": [
        "No chest pain",
        "Pleuritic chest pain",
        "Severe or persistent chest pain",
    ],
}


def init_state() -> None:
    temp_raw = os.getenv("MEDAI_LLM_TEMPERATURE")
    try:
        temp_default = float(temp_raw) if temp_raw else 0.2
    except ValueError:
        temp_default = 0.2

    defaults = {
        "uploaded_image": None,
        "uploaded_signature": None,
        "gradcam_result": None,
        "rapport_agent1": DEFAULT_VISION_REPORT,
        "diagnosis": None,
        "messages": [],
        "pipeline_status": "idle",
        "pipeline_details": {},
        "case_id": None,
        "agent1_probability": 0.0,
        "last_symptoms": "",
        "last_vitals": [],
        "chat_init_case": None,
        # LLM config (read by agents.agent2 via st.session_state/env/secrets)
        "MEDAI_LLM_BACKEND": "auto",
        "MEDAI_OLLAMA_HOST": (
            os.getenv("MEDAI_OLLAMA_HOST")
            or os.getenv("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        ),
        "MEDAI_OLLAMA_MODEL": os.getenv("MEDAI_OLLAMA_MODEL") or "llama3:8b",
        "MEDAI_GROQ_API_KEY": "",
        "MEDAI_GROQ_MODEL": (
            os.getenv("MEDAI_GROQ_MODEL") or os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant"
        ),
        "MEDAI_LLM_TEMPERATURE": temp_default,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_case_outputs() -> None:
    st.session_state.gradcam_result = None
    st.session_state.rapport_agent1 = DEFAULT_VISION_REPORT
    st.session_state.diagnosis = None
    st.session_state.pipeline_status = "idle"
    st.session_state.pipeline_details = {}
    st.session_state.messages = []
    st.session_state.chat_init_case = None
    st.session_state.agent1_probability = 0.0
    st.session_state.last_symptoms = ""
    st.session_state.last_vitals = []


def html_text(value: str) -> str:
    return escape(value).replace("\n", "<br>")


def make_case_id() -> str:
    return f"#P2M-{random.randint(10000, 99999)}-X"


def get_uploaded_metadata(uploaded_file, image: Image.Image) -> str:
    size_kb = len(uploaded_file.getvalue()) / 1024
    width, height = image.size
    return (
        f"File: {uploaded_file.name} | Size: {size_kb:.1f} KB | "
        f"Dimensions: {width}x{height} px"
    )


def load_uploaded_image(uploaded_file) -> Image.Image:
    return Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")


def ensure_case_from_upload(uploaded_file) -> None:
    if uploaded_file is None:
        return
    signature = f"{uploaded_file.name}:{len(uploaded_file.getvalue())}"
    if signature != st.session_state.uploaded_signature:
        st.session_state.uploaded_signature = signature
        st.session_state.uploaded_image = load_uploaded_image(uploaded_file)
        st.session_state.case_id = make_case_id()
        reset_case_outputs()


def get_diagnosis_object() -> DiagnosticOutput | None:
    diagnosis = st.session_state.diagnosis
    if isinstance(diagnosis, dict):
        return DiagnosticOutput(**diagnosis)
    return None


def ensure_welcome_message() -> None:
    diagnosis = get_diagnosis_object()
    if diagnosis is None or st.session_state.case_id is None:
        return
    if st.session_state.chat_init_case == st.session_state.case_id:
        return

    welcome = (
        "Hi - I reviewed the patient file. The diagnosis suggests "
        f"{diagnosis.pathology}. Do you have any questions about the results or need clarifications?"
    )
    st.session_state.messages.append({"role": "assistant", "content": welcome})
    st.session_state.chat_init_case = st.session_state.case_id


def run_pipeline(uploaded_file, symptoms: str, vital_signs: list[str]) -> None:
    st.session_state.pipeline_status = "running"
    state = {
        "uploaded_file": uploaded_file,
        "symptoms": symptoms,
        "vital_signs": vital_signs,
        "agent1": DenseNet121Agent1(),
    }

    with st.status("Execution pipeline - P2M", expanded=True) as status:
        st.markdown(
            "<div class='pipeline-step'>Vision Expert (Agent 1) - Radiographic analysis in progress...</div>",
            unsafe_allow_html=True,
        )
        with st.spinner("Running DenseNet121..."):
            time.sleep(2.3)
            state = node_agent1(state)
        st.success(
            f"Report generated - Score: {state['agent1_probability']:.1%}"
        )

        st.markdown(
            "<div class='pipeline-step'>Data fusion - Report + Clinical symptoms...</div>",
            unsafe_allow_html=True,
        )
        fusion_progress = st.progress(0)
        for value in range(0, 101, 20):
            fusion_progress.progress(value)
            time.sleep(0.11)
        state = node_fusion(state)
        st.success("Merged text ready for Agent 2")

        st.markdown(
            "<div class='pipeline-step'>Diagnostic Expert (Agent 2) - Clinical reasoning (LLaMA 3 8B)...</div>",
            unsafe_allow_html=True,
        )
        llm_status = st.session_state.get("llm_health_current") or llm_healthcheck(
            model_name=str(st.session_state.get("MEDAI_OLLAMA_MODEL") or "llama3:8b"),
            verify_groq=False,
        )
        if not llm_status.get("ok"):
            st.warning(
                "LLM backend offline: Agent 2 will use a deterministic fallback until you start Ollama "
                "or configure Groq in the LLM settings.",
            )
        elif llm_status.get("provider") == "ollama" and llm_status["ollama"].get("model_available") is False:
            st.warning(
                f"Ollama is running but the model isn't pulled yet: {llm_status['ollama']['model']}. "
                "Run `ollama pull <model>` once, then rerun.",
            )
        with st.spinner("Generating clinical reasoning..."):
            time.sleep(2.0)
            state = node_agent2(state)
        st.success("Structured diagnosis generated")
        status.update(label="Pipeline completed", state="complete")

    st.session_state.pipeline_status = "done"
    st.session_state.gradcam_result = state["gradcam_result"]
    st.session_state.rapport_agent1 = state["rapport_agent1"]
    st.session_state.diagnosis = state["diagnosis"]
    st.session_state.agent1_probability = state["agent1_probability"]
    clinical_summary = [f"Additional notes: {symptoms}"] if symptoms else []
    clinical_summary.extend(vital_signs)
    st.session_state.last_symptoms = "\n".join(clinical_summary)
    st.session_state.last_vitals = vital_signs
    st.session_state.pipeline_details = {
        "step1": (
            f"Model: DenseNet121 v1.0\n"
            f"Active zone: {state['gradcam_result']['zone_activee']}\n"
            f"Image score: {state['agent1_probability']:.1%}\n"
            f"Raw report:\n{state['rapport_agent1']}"
        ),
        "step2": (
            "Merged text prepared for Agent 2:\n"
            f"{state['fusion_text'][:650]}"
        ),
        "step3": (
            f"Label: {state['diagnosis']['label']}\n"
            f"Pathology: {state['diagnosis']['pathology']}\n"
            f"Confidence: {state['diagnosis']['confidence']:.1%}\n"
            f"Decision: {state['diagnosis']['decision']}"
        ),
    }
    ensure_welcome_message()


def render_pipeline_details() -> None:
    if st.session_state.pipeline_status == "idle":
        return
    st.markdown("#### Execution pipeline - P2M")
    with st.expander(
        "Step 1: Vision Expert (Agent 1) - Radiographic analysis",
        expanded=st.session_state.pipeline_status == "running",
    ):
        st.code(st.session_state.pipeline_details.get("step1", "Waiting..."))
    with st.expander(
        "Step 2: Data fusion - Report + Symptoms",
        expanded=False,
    ):
        st.code(st.session_state.pipeline_details.get("step2", "Waiting..."))
    with st.expander(
        "Step 3: Diagnostic Expert (Agent 2) - Clinical reasoning",
        expanded=False,
    ):
        st.code(st.session_state.pipeline_details.get("step3", "Waiting..."))


def render_header() -> None:
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    st.markdown(
        f"""
<div class="top-header">
  <div class="top-left">
    <div class="brand">MedAI Vision</div>
  </div>
  <div class="top-right">
    <div class="datetime-chip">{now_str}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    with st.container(border=True, key="card_sidebar"):
        st.markdown("<div class='sidebar-logo'>MedAI Vision</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='sidebar-subtitle'>Precision Diagnostics</div>",
            unsafe_allow_html=True,
        )
        options = ["Overview", "Diagnostics"]
        if st.session_state.get("sidebar_nav") not in options:
            st.session_state.sidebar_nav = "Overview"
        nav = st.radio(
            "Navigation",
            options,
            index=0,
            label_visibility="collapsed",
            key="sidebar_nav",
        )

        with st.expander("LLM settings", expanded=False):
            backend_labels = {
                "auto": "Auto (prefer Ollama, else Groq)",
                "ollama": "Ollama (local)",
                "groq": "Groq (cloud)",
            }
            st.selectbox(
                "Backend",
                ["auto", "ollama", "groq"],
                key="MEDAI_LLM_BACKEND",
                format_func=lambda x: backend_labels.get(x, x),
            )

            temp_value = st.session_state.get("MEDAI_LLM_TEMPERATURE")
            if isinstance(temp_value, str):
                try:
                    st.session_state["MEDAI_LLM_TEMPERATURE"] = float(temp_value)
                except ValueError:
                    st.session_state["MEDAI_LLM_TEMPERATURE"] = 0.2
            st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="MEDAI_LLM_TEMPERATURE",
            )

            if st.session_state.get("MEDAI_LLM_BACKEND") in {"auto", "ollama"}:
                st.text_input(
                    "Ollama host",
                    key="MEDAI_OLLAMA_HOST",
                    help="Default: http://127.0.0.1:11434",
                )
                st.text_input(
                    "Ollama model",
                    key="MEDAI_OLLAMA_MODEL",
                    help="Example: llama3:8b",
                )

            if st.session_state.get("MEDAI_LLM_BACKEND") in {"auto", "groq"}:
                st.text_input(
                    "Groq API key",
                    key="MEDAI_GROQ_API_KEY",
                    type="password",
                    placeholder="gsk_...",
                )
                st.text_input(
                    "Groq model",
                    key="MEDAI_GROQ_MODEL",
                    help="Example: llama-3.1-8b-instant",
                )

            if st.button("Test LLM connection", use_container_width=True, key="llm_test"):
                st.session_state["llm_health"] = llm_healthcheck(
                    model_name=str(st.session_state.get("MEDAI_OLLAMA_MODEL") or "llama3:8b"),
                    verify_groq=True,
                )

            status = st.session_state.get("llm_health") or llm_healthcheck(
                model_name=str(st.session_state.get("MEDAI_OLLAMA_MODEL") or "llama3:8b"),
                verify_groq=False,
            )
            st.session_state["llm_health_current"] = status

            if status.get("ok"):
                provider = status.get("provider") or status.get("backend")
                if provider == "ollama":
                    st.success(
                        f"Ollama OK: {status['ollama']['model']} @ {status['ollama']['base_url']}",
                    )
                    if status["ollama"].get("model_available") is False:
                        st.warning(
                            "Model not pulled yet. Run: `ollama pull "
                            f"{status['ollama']['model']}`",
                        )
                elif provider == "groq":
                    msg = f"Groq configured: {status['groq']['model']}"
                    if status["groq"].get("verified"):
                        st.success(msg)
                    else:
                        st.info(f"{msg} (not verified)")
            else:
                st.warning(
                    "LLM offline: Agent 2 will fall back to deterministic replies until you start Ollama "
                    "or configure Groq.",
                )
    return nav


def render_landing_page() -> None:
    def _go_to_diagnostics() -> None:
        st.session_state.sidebar_nav = "Diagnostics"
        st.rerun()

    st.markdown(
        "<div class='landing-breadcrumbs'>Home <span class='sep'>/</span> Health topics <span class='sep'>/</span> Pneumonia</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True, key="card_landing_welcome"):
        st.markdown(
            """
<div class="landing-kicker">AI-assisted radiology</div>
<div class="landing-title">Welcome to <span>MedAI Vision</span></div>
<div class="landing-subtitle">
  Clinical decision support for chest X-ray analysis. Review pneumonia background information,
  then start a diagnosis workflow when you are ready.
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button("Start diagnosis", type="primary", key="landing_start"):
            _go_to_diagnostics()

    st.markdown(
        """
<div class="who-hero">
  <div class="who-hero-overlay"></div>
  <div class="who-hero-image" aria-label="Hero image placeholder"></div>
  <div class="who-title-card">
    <div class="topic-chip">HEALTH TOPIC</div>
    <div class="topic-title">Pneumonia</div>
    <div class="topic-subtitle">
      Pneumonia is an acute respiratory infection that affects the lungs. It can be caused by bacteria,
      viruses, or fungi, and may range from mild to life-threatening disease.
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.55, 1], gap="large")

    with col_left:
        with st.container(border=True, key="card_landing_tabs"):
            tabs = st.tabs(["Overview", "Symptoms", "Treatment", "At-risk groups"])
            with tabs[0]:
                st.markdown(
                    """
Pneumonia is the single largest infectious cause of death in children worldwide.

It killed more than 808 000 children under the age of 5 in 2017, accounting for 15% of all deaths of children under 5 years.  People at-risk for pneumonia also include adults over the age of 65 and people with preexisting health problems.

The lungs are made up of small sacs called alveoli, which fill with air when a healthy person breathes. When an individual has pneumonia, the alveoli are filled with pus and fluid, which makes breathing painful and limits oxygen intake. These infections are generally spread by direct contact with infected people.

Vaccines can help prevent pneumonia.
"""
                )
            with tabs[1]:
                st.markdown(
                    """
Depending on the severity of the pneumonia, signs and symptoms may include:

Cough
Shortness of breath
Fever, sweating and shaking chills
Fatigue
Chest pain 
Nausea, vomiting or diarrhea
Confusion, especially in older adults
"""
                )
            with tabs[2]:
                st.markdown(
                    """
Treatment depends on the cause and severity:
- **Bacterial pneumonia** often requires antibiotics.
- **Viral pneumonia** may be managed with supportive care; antivirals are used in specific cases.
- **Severe disease** may require hospitalization, oxygen therapy, and close monitoring.
"""
                )
            with tabs[3]:
                st.markdown(
                    """
People at higher risk of complications include:
- Children under 5 and adults over 65
- People with chronic heart or lung disease
- Immunocompromised patients
- Smokers

Vaccination and early medical evaluation when symptoms worsen can reduce risk.
"""
                )

    with col_right:
        with st.container(border=True, key="card_landing_more"):
            st.markdown(
                "<div class='side-title'>More on this topic</div>",
                unsafe_allow_html=True,
            )
            with st.expander("Fact sheets", expanded=False):
                st.markdown(
                    "Key points about pneumonia burden, prevention, and access to care."
                )
            with st.expander("Questions and answers", expanded=False):
                st.markdown("Common questions about symptoms, contagion, and recovery.")
            with st.expander("Databases and tools", expanded=False):
                st.markdown("Surveillance, guidelines, and clinical decision tools.")
            with st.expander("Resolutions and decisions", expanded=False):
                st.markdown("Policy and programmatic actions for pneumonia prevention.")

    with st.container(border=True, key="card_landing_cta"):
        cta_left, cta_right = st.columns([1.8, 1], gap="large")
        with cta_left:
            st.markdown(
                """
<div class="landing-cta-title">Ready to begin?</div>
<div class="landing-cta-text">
  Upload a chest X-ray and add clinical symptoms to receive an AI-assisted diagnostic assessment.
</div>
""",
                unsafe_allow_html=True,
            )
        with cta_right:
            if st.button(
                "Start diagnosis →",
                type="primary",
                use_container_width=True,
                key="landing_cta_start",
            ):
                _go_to_diagnostics()


def render_gradcam_section() -> None:
    st.markdown(
        """
<div class="section-row">
  <h3>Grad-CAM Visualization</h3>
  <span class="badge-agent">Agent 1 Output</span>
</div>
""",
        unsafe_allow_html=True,
    )
    gradcam_result = st.session_state.gradcam_result
    image = st.session_state.uploaded_image

    if gradcam_result is None or image is None:
        st.markdown(
            """
<div class="gradcam-placeholder">
  The Grad-CAM analysis will appear here after processing by the Vision Expert
</div>
""",
            unsafe_allow_html=True,
        )
        return

    col1, col2, col3 = st.columns(3, gap="small")
    with col1:
        st.caption("Original X-ray")
        st.image(image, use_container_width=True)
    with col2:
        st.caption("Activation map")
        st.image(gradcam_result["heatmap"], use_container_width=True)
    with col3:
        st.caption("Overlay")
        st.image(gradcam_result["overlay"], use_container_width=True)

    st.markdown(
        f"<div class='zone-note'>Active zone: {html_text(gradcam_result['zone_activee'])}</div>",
        unsafe_allow_html=True,
    )


def render_diagnostic_output() -> None:
    st.markdown("## AI Diagnostic Output")
    diagnosis = st.session_state.diagnosis

    if diagnosis is None:
        st.markdown("**Confidence Score: 0%**")
        st.markdown(
            f"<div class='info-card'>{html_text(DEFAULT_VISION_REPORT)}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='info-card'>{html_text(DEFAULT_DIAGNOSIS_TEXT)}</div>",
            unsafe_allow_html=True,
        )
        return

    label_raw = diagnosis.get("label", "")
    label_display = label_raw
    if label_raw == "POSITIF":
        label_display = "POSITIVE"
    elif label_raw == "NEGATIF":
        label_display = "NEGATIVE"

    is_positive = label_raw == "POSITIF"
    header_class = "result-header positive" if is_positive else "result-header negative"
    st.markdown(
        f"""
<div class="{header_class}">
  Result: {label_display}
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(f"**Detected pathology: {diagnosis['pathology']}**")

    confidence = float(diagnosis["confidence"])
    st.markdown(f"**Confidence Score: {confidence:.1%}**")
    st.progress(confidence)

    m1, m2, m3 = st.columns(3, gap="small")
    m1.metric("Severity", diagnosis["severity"])
    m2.metric("Concordance", diagnosis["concordance"])
    m3.metric("Decision", diagnosis["decision"])

    st.info(diagnosis["argumentation"])
    st.success(diagnosis["recommendation"])
    st.warning(AI_WARNING_TEXT)

    gradcam = st.session_state.gradcam_result or {}
    report_bytes = generate_pdf_report(
        case_id=st.session_state.case_id or "--",
        diagnosis=diagnosis,
        report_agent1=st.session_state.rapport_agent1,
        symptoms=st.session_state.last_symptoms,
        active_zone=gradcam.get("zone_activee", "--"),
    )
    st.download_button(
        "Download PDF report",
        data=report_bytes,
        file_name=f"{(st.session_state.case_id or 'P2M').replace('#', '')}_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


def render_chatbot() -> None:
    st.markdown(
        """
<div class="chat-title-row">
  <h3>Dr. AI - Clinical Follow-up</h3>
  <span class="badge-memory">Conversation active</span>
</div>
<div class="chat-subtitle">Ask your follow-up questions to the virtual doctor</div>
""",
        unsafe_allow_html=True,
    )

    llm_status = st.session_state.get("llm_health_current") or llm_healthcheck(
        model_name=str(st.session_state.get("MEDAI_OLLAMA_MODEL") or "llama3:8b"),
        verify_groq=False,
    )
    if not llm_status.get("ok"):
        st.warning(
            "LLM backend offline: answers will be deterministic until you start Ollama or configure Groq "
            "in the LLM settings.",
        )
    else:
        provider = llm_status.get("provider") or llm_status.get("backend")
        if provider == "ollama":
            note = ""
            if llm_status["ollama"].get("model_available") is False:
                note = " (model not pulled)"
            st.caption(
                f"LLM: Ollama `{llm_status['ollama']['model']}` @ {llm_status['ollama']['base_url']}{note}"
            )
        elif provider == "groq":
            note = "" if llm_status["groq"].get("verified") else " (not verified)"
            st.caption(f"LLM: Groq `{llm_status['groq']['model']}`{note}")

    with st.container(height=300):
        for msg in st.session_state.messages:
            content = html_text(msg["content"])
            if msg["role"] == "assistant":
                st.markdown(
                    f"""
<div class="chat-row bot">
  <div class="chat-message bot">{content}</div>
</div>
""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
<div class="chat-row user">
  <div class="chat-message user">{content}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

    prompt = st.chat_input("Ask Dr. AI a question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        diagnosis_obj = get_diagnosis_object()
        if diagnosis_obj is None:
            reply = (
                "There is no structured diagnosis for this case yet. "
                "Please run the AI analysis first."
            )
        else:
            reply = run_agent2_with_memory(st.session_state.messages, diagnosis_obj)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button("Reset conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_init_case = None
        ensure_welcome_message()
        st.rerun()


def render_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* { font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }

header, #MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }

.stApp {
  background:
    radial-gradient(circle at 8% 8%, rgba(26,115,232,.09), transparent 28%),
    radial-gradient(circle at 92% 10%, rgba(41,181,232,.10), transparent 30%),
    #f2f6fb;
}

.block-container { max-width: 1700px; padding-top: 12px; padding-bottom: 20px; }

.top-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  padding: 12px 16px;
  border: 1px solid #dbe5f0;
  border-radius: 14px;
  background: rgba(255,255,255,.84);
  box-shadow: 0 8px 24px rgba(16,24,40,.06);
  margin-bottom: 10px;
}

.top-left { display: flex; align-items: center; gap: 28px; }
.brand { font-size: 24px; font-weight: 800; color: #10233f; }

.top-right { display: flex; align-items: center; gap: 10px; }
.datetime-chip {
  font-size: 12px;
  color: #5f738e;
  border: 1px solid #dce7f3;
  border-radius: 10px;
  padding: 7px 9px;
  background: #f9fcff;
}

div[class*="st-key-card_sidebar"] {
  position: sticky;
  top: 12px;
  border: 1px solid rgba(219, 229, 240, 0.90) !important;
  border-radius: 14px !important;
  background: rgba(255,255,255,.72) !important;
  box-shadow: 0 10px 26px rgba(16,24,40,.06), inset 0 1px 0 rgba(255,255,255,.70);
  padding: 14px !important;
  backdrop-filter: blur(16px) saturate(150%);
  -webkit-backdrop-filter: blur(16px) saturate(150%);
}
.sidebar-logo { font-weight: 800; font-size: 22px; color: #122744; }
.sidebar-subtitle {
  margin-top: 2px;
  margin-bottom: 14px;
  color: #6e839f;
  font-size: 12px;
  letter-spacing: 1px;
  text-transform: uppercase;
}

div[data-testid="stRadio"] > div[role="radiogroup"] label {
  border: 1px solid transparent;
  border-radius: 10px;
  background: #f3f7fc;
  margin-bottom: 8px;
  padding: 7px 8px;
}

div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
  border-color: #d0def0;
}

div[data-testid="stRadio"] > div[role="radiogroup"] input:checked + div {
  color: #1a73e8 !important;
  font-weight: 700 !important;
}

.sidebar-spacer { height: 50px; }

.section-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}

.badge-agent {
  border-radius: 999px;
  background: #e9f3fe;
  color: #1a73e8;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 700;
}

.gradcam-placeholder {
  height: 180px;
  border-radius: 10px;
  border: 1px dashed #c8d7ea;
  display: grid;
  place-items: center;
  text-align: center;
  color: #7388a3;
  background: #f2f6fb;
  padding: 0 14px;
}

.zone-note {
  margin-top: 6px;
  color: #3f5672;
  font-size: 13px;
  font-weight: 600;
}

.pipeline-step {
  font-weight: 600;
  color: #244261;
  margin-top: 4px;
  animation: pulse 1.5s ease-in-out infinite;
}

@keyframes pulse {
  0% { opacity: .55; }
  50% { opacity: 1; }
  100% { opacity: .55; }
}

.info-card {
  border: 1px solid #d9e4f2;
  border-radius: 12px;
  background: #f4f7fb;
  color: #526884;
  padding: 12px;
  margin-bottom: 10px;
}

.result-header {
  border-radius: 10px;
  padding: 10px 12px;
  color: white;
  font-weight: 800;
  margin-bottom: 8px;
}
.result-header.positive { background: #E24B4A; }
.result-header.negative { background: #1D9E75; }

.chat-title-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 12px;
}
.chat-title-row h3 { margin: 0; }
.badge-memory {
  border-radius: 999px;
  padding: 4px 9px;
  font-size: 11px;
  font-weight: 700;
  background: #ebf7ef;
  color: #1b8f69;
}
.chat-subtitle {
  color: #657b97;
  font-size: 13px;
  margin-bottom: 8px;
}

.chat-row { display: flex; margin-bottom: 8px; }
.chat-row.user { justify-content: flex-end; }
.chat-row.bot { justify-content: flex-start; align-items: flex-end; gap: 6px; }

.chat-message {
  max-width: 90%;
  padding: 8px 10px;
  font-size: 13px;
  line-height: 1.45;
}
.chat-message.user {
  background: #E8F0FE;
  border-radius: 12px 12px 2px 12px;
}
.chat-message.bot {
  background: #F1F3F4;
  border-radius: 2px 12px 12px 12px;
}

div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar { width: 7px; }
div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-thumb {
  background: #c4d2e5;
  border-radius: 8px;
}

div[data-testid="stFileUploader"] section {
  border-radius: 12px;
  border: 1px dashed #b9cbe2;
  background: #f7fafe;
}

.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, #1a73e8, #1557b0) !important;
  color: white !important;
  border: none !important;
  height: 48px !important;
  border-radius: 12px !important;
  font-weight: 800 !important;
}

.landing-breadcrumbs {
  font-size: 13px;
  font-weight: 700;
  color: #446584;
  margin-bottom: 10px;
}

.landing-breadcrumbs .sep {
  opacity: 0.6;
  padding: 0 6px;
}

.landing-kicker {
  font-size: 12px;
  font-weight: 800;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #6c7f98;
}

.landing-title {
  font-size: 34px;
  font-weight: 900;
  letter-spacing: -0.02em;
  color: #10233f;
  margin-top: 8px;
}

.landing-title span {
  color: #1a73e8;
}

.landing-subtitle {
  margin-top: 10px;
  color: #526781;
  font-size: 15px;
  line-height: 1.7;
  max-width: 80ch;
}

.landing-welcome-actions {
  margin-top: 14px;
}

div[class*="st-key-card_"]:not([class*="st-key-card_sidebar"]) {
  border: 1px solid rgba(219, 229, 240, 0.90) !important;
  border-radius: 14px !important;
  background: rgba(255,255,255,.72) !important;
  box-shadow: 0 10px 26px rgba(16,24,40,.06), inset 0 1px 0 rgba(255,255,255,.70);
  padding: 16px !important;
  margin-bottom: 12px !important;
  backdrop-filter: blur(16px) saturate(150%);
  -webkit-backdrop-filter: blur(16px) saturate(150%);
}

div[class*="st-key-card_"]:not([class*="st-key-card_sidebar"]) > div {
  gap: 0.75rem;
}

.who-hero {
  position: relative;
  border: 1px solid rgba(219, 229, 240, 0.92);
  border-radius: 16px;
  overflow: hidden;
  background:
    linear-gradient(145deg, rgba(255,255,255,.78), rgba(255,255,255,.54)),
    radial-gradient(circle at 18% 24%, rgba(26,115,232,.16), transparent 46%),
    radial-gradient(circle at 78% 66%, rgba(41,181,232,.14), transparent 48%);
  box-shadow: 0 14px 34px rgba(16,24,40,.08);
  backdrop-filter: blur(18px) saturate(150%);
  -webkit-backdrop-filter: blur(18px) saturate(150%);
  margin-top: 12px;
  margin-bottom: 12px;
}

.who-hero-overlay {
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, rgba(255,255,255,.36), rgba(255,255,255,0));
  pointer-events: none;
}

.who-hero-image {
  height: 260px;
  background:
    radial-gradient(circle at 12% 28%, rgba(41,181,232,.22), transparent 40%),
    radial-gradient(circle at 78% 60%, rgba(26,115,232,.24), transparent 45%),
    linear-gradient(90deg, rgba(255,255,255,.10), rgba(255,255,255,.02));
}

.who-title-card {
  position: absolute;
  left: 18px;
  bottom: 18px;
  width: min(740px, calc(100% - 36px));
  background: rgba(255,255,255,.74);
  border: 1px solid rgba(255,255,255,.58);
  border-radius: 14px;
  padding: 16px 16px;
  box-shadow: 0 18px 46px rgba(16,24,40,.14);
  backdrop-filter: blur(14px) saturate(150%);
  -webkit-backdrop-filter: blur(14px) saturate(150%);
}

.topic-chip {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  padding: 6px 10px;
  font-size: 11px;
  font-weight: 900;
  letter-spacing: 0.08em;
  color: #0f294a;
  background: rgba(231, 242, 255, 0.92);
  border: 1px solid rgba(26,115,232,.18);
}

.topic-title {
  margin-top: 10px;
  font-size: 34px;
  font-weight: 900;
  letter-spacing: -0.02em;
  color: #10233f;
}

.topic-subtitle {
  margin-top: 8px;
  font-size: 14px;
  line-height: 1.6;
  color: #526781;
}

.side-title {
  font-size: 14px;
  font-weight: 900;
  color: #10233f;
  margin-bottom: 10px;
}

.landing-cta-title {
  color: #10233f;
  font-size: 18px;
  font-weight: 900;
}

.landing-cta-text {
  margin-top: 6px;
  color: #526781;
  font-size: 13px;
  line-height: 1.6;
  max-width: 80ch;
}

@media (max-width: 1100px) {
  .top-header, .top-left, .top-right, .section-row, .chat-title-row { display: block; }
  .who-title-card { position: static; width: auto; margin: 14px; }
}
</style>
""",
        unsafe_allow_html=True,
    )


init_state()
render_css()
render_header()


@st.dialog("Patient Clinical Data Entry", width="large")
def render_clinical_entry_dialog(uploaded_file) -> None:
    st.caption("Complete the structured clinical assessment before running the diagnostic pipeline.")

    demographics_col, history_col = st.columns(2)
    with demographics_col:
        st.number_input(
            "Patient age", min_value=0, max_value=120, value=45, key="age"
        )
        st.selectbox("Sex", ["Not specified", "Male", "Female"], key="sex")
    with history_col:
        st.text_input(
            "Medical history",
            placeholder="e.g., type 2 diabetes, smoking...",
            key="antecedents",
        )
        symptoms = st.text_area(
            "Additional clinical notes",
            placeholder="e.g., symptom duration, comorbidities, recent antibiotics...",
            height=90,
            key="clinical_notes",
        )

    st.markdown("#### Structured pneumonia assessment")
    clinical_parameters: dict[str, str] = {}
    parameter_items = list(CLINICAL_PARAMETER_OPTIONS.items())
    for row_start in range(0, len(parameter_items), 2):
        row_columns = st.columns(2)
        for column, (parameter, options) in zip(
            row_columns, parameter_items[row_start : row_start + 2]
        ):
            with column:
                clinical_parameters[parameter] = st.selectbox(
                    parameter,
                    ["Select..."] + options,
                    key=f"clinical_{parameter.lower().replace(' ', '_').replace('/', '_')}",
                )

    missing_parameters = [
        parameter
        for parameter, selected_value in clinical_parameters.items()
        if selected_value == "Select..."
    ]
    vital_signs = [
        f"{parameter}: {selected_value}"
        for parameter, selected_value in clinical_parameters.items()
        if selected_value != "Select..."
    ]

    submit_col, helper_col = st.columns([1, 2])
    with submit_col:
        launch = st.button(
            "Submit and run analysis",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None or bool(missing_parameters),
        )
    with helper_col:
        if missing_parameters:
            st.caption("Select one option for every structured parameter to continue.")
        else:
            st.caption("All structured parameters are complete.")

    if launch and uploaded_file is not None:
        run_pipeline(uploaded_file, symptoms.strip(), vital_signs)
        st.rerun()


def render_diagnostics_page() -> None:
    col_centrale, col_droite = st.columns([2, 2], gap="large")

    with col_centrale:
        with st.container(border=True, key="card_visual"):
            st.markdown("## Visual Analysis")

            uploaded_file = st.file_uploader(
                "Upload X-ray",
                type=["jpg", "jpeg", "png"],
                help="Supported formats: JPG, JPEG, PNG",
            )
            ensure_case_from_upload(uploaded_file)

            current_case_id = st.session_state.case_id or "#P2M-00000-X"
            st.caption(f"CASE ID: {current_case_id}")

            if uploaded_file and st.session_state.uploaded_image is not None:
                st.image(st.session_state.uploaded_image, use_container_width=True)
                st.caption(
                    get_uploaded_metadata(
                        uploaded_file, st.session_state.uploaded_image
                    )
                )
            else:
                st.info("Upload a chest X-ray to start the analysis.")

        with st.container(border=True, key="card_clinical_launcher"):
            st.markdown("### Clinical data")
            clinical_status = (
                f"{len(st.session_state.last_vitals)} structured parameters submitted"
                if st.session_state.last_vitals
                else "Not submitted yet"
            )
            status_col, action_col = st.columns([1.6, 1])
            with status_col:
                st.caption(clinical_status)
                if st.session_state.last_vitals:
                    st.markdown(
                        f"**Latest:** {html_text(st.session_state.last_vitals[0])}",
                        unsafe_allow_html=True,
                    )
            with action_col:
                if st.button(
                    "Enter clinical data",
                    type="primary",
                    use_container_width=True,
                    disabled=uploaded_file is None,
                ):
                    render_clinical_entry_dialog(uploaded_file)
            if uploaded_file is None:
                st.caption("Upload a chest X-ray before entering clinical data.")

        if st.session_state.gradcam_result is not None:
            with st.expander("Grad-CAM visual evidence", expanded=False):
                render_gradcam_section()

        if st.session_state.pipeline_status in {"running", "done"}:
            with st.expander("Pipeline details", expanded=False):
                render_pipeline_details()

    with col_droite:
        ensure_welcome_message()
        diagnosis_tab, chat_tab = st.tabs(["Diagnosis", "Assistant"])
        with diagnosis_tab:
            with st.container(border=True, key="card_output"):
                render_diagnostic_output()
        with chat_tab:
            with st.container(border=True, key="card_chat"):
                render_chatbot()


col_gauche, col_main = st.columns([1.05, 4], gap="large")
with col_gauche:
    nav = render_sidebar()

with col_main:
    if nav == "Overview":
        render_landing_page()
    elif nav == "Diagnostics":
        render_diagnostics_page()
    else:
        st.info("This section will be available soon.")
