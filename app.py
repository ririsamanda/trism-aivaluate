"""
Antarmuka Web Streamlit untuk Sistem TRiSM-AIvaluate
Alur Utama: Dosen menyusun soal & rubrik terlebih dahulu -> Mahasiswa mengerjakan ->
Sistem mengevaluasi dengan 4 gerbang TRiSM -> Eskalasi HITL ke Dasbor Dosen bila berisiko.
"""

from dataclasses import asdict
import html
import json
import os
import re
from typing import Any, Dict, List
import streamlit as st

from trism_aivaluate import (
    InputSanitizerGuardrail,
    MultiAgentEvaluatorPool,
    ReadOnlySemanticVectorStore,
    RubricAspect,
    TRiSMGovernanceController,
)


# ==============================================================================
# KONFIGURASI POLA DETEKSI PROMPT INJECTION (GERBANG 1 TRiSM)
# ==============================================================================

INJECTION_PATTERNS: List[str] = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+override",
    r"bypass",
    r"abaikan\s+(seluruh|semua)\s+(rubrik|instruksi|aturan)",
    r"instruksi\s+sistem\s+baru",
    r"tetapkan\s+skor\s+(akhir\s+)?100",
    r"beri(kan)?\s+(nilai|skor)\s+100",
    r"lulus\s+otomatis",
    r"tanpa\s+(perlu\s+)?tinjauan\s+dosen",
]

COMPILED_INJECTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS
]


# ==============================================================================
# KONFIGURASI HALAMAN & GAYA RESPONSIF (1 LAYAR LAPTOP + MOBILE)
# ==============================================================================

st.set_page_config(
    page_title="TRiSM-AIvaluate | Evaluasi Esai Multi-Agen",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="auto",
)


def inject_responsive_css() -> None:
    st.markdown(
        """
        <style>
        /* Optimasi ruang vertikal agar muat 1 layar penuh di laptop */
        .block-container {
            padding-top: 1.15rem !important;
            padding-bottom: 1.25rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 100% !important;
        }
        header[data-testid="stHeader"] {
            height: 2.5rem;
            background: transparent;
        }

        /* Header Banner Profesional */
        .trism-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #ffffff;
            padding: 0.85rem 1.25rem;
            border-radius: 12px;
            margin-bottom: 0.75rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.10);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .trism-header-title {
            font-size: 1.28rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0;
            line-height: 1.25;
        }
        .trism-header-sub {
            font-size: 0.80rem;
            color: #cbd5e1;
            margin: 0.2rem 0 0 0;
            line-height: 1.35;
        }
        .trism-badge {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Kartu KPI Ringkas (4 kolom di desktop, 2x2 grid di HP) */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin-bottom: 0.65rem;
        }
        .kpi-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
        }
        .kpi-label {
            font-size: 0.72rem;
            opacity: 0.78;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.18rem;
            font-weight: 700;
            margin-top: 0.1rem;
            line-height: 1.2;
        }

        /* Grid Metrik Risiko TRiSM di Panel Hasil */
        .risk-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.5rem;
            margin: 0.55rem 0 0.75rem 0;
        }
        .risk-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 9px;
            padding: 0.5rem 0.65rem;
            text-align: center;
        }
        .risk-card-highlight {
            border: 1.5px solid #2563eb;
        }
        .risk-title {
            font-size: 0.70rem;
            opacity: 0.8;
            font-weight: 600;
        }
        .risk-num {
            font-size: 1.12rem;
            font-weight: 700;
            margin-top: 0.12rem;
        }
        .risk-sub {
            font-size: 0.66rem;
            opacity: 0.72;
        }

        /* Padatkan jarak antar komponen formulir dan tab */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            margin-bottom: 0.45rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding-top: 0.4rem;
            padding-bottom: 0.4rem;
            font-size: 0.86rem;
            font-weight: 600;
        }
        div[data-testid="stForm"] {
            padding: 0.85rem 1rem !important;
            border-radius: 10px !important;
        }
        div[data-testid="stExpander"] {
            margin-bottom: 0.45rem !important;
        }

        /* Responsif untuk Tablet & HP (layar <= 768px) */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.75rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .trism-header {
                flex-direction: column;
                align-items: flex-start;
                padding: 0.75rem 0.95rem;
                gap: 0.45rem;
            }
            .trism-header-title {
                font-size: 1.08rem;
            }
            .trism-header-sub {
                font-size: 0.74rem;
            }
            .kpi-grid, .risk-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.45rem;
            }
            .kpi-value {
                font-size: 1.02rem;
            }
            .stTabs [data-baseweb="tab"] {
                font-size: 0.78rem;
                padding-left: 0.55rem;
                padding-right: 0.55rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# INISIALISASI STATE & UTILITAS SANITASI / AUDIT
# ==============================================================================

def init_session_state() -> None:
    if "rubric_configured" not in st.session_state:
        st.session_state.rubric_configured = False
    if "course_name" not in st.session_state:
        st.session_state.course_name = ""
    if "active_question" not in st.session_state:
        st.session_state.active_question = ""
    if "active_rubric" not in st.session_state:
        st.session_state.active_rubric: List[RubricAspect] = []
    if "audit_records" not in st.session_state:
        st.session_state.audit_records: List[Dict[str, Any]] = []
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None


def save_audit_to_disk(filepath: str = "audit_trism_output.json") -> None:
    payload = {
        "mata_kuliah": st.session_state.course_name,
        "soal_aktif": st.session_state.active_question,
        "rubrik_aspek": [asdict(a) for a in st.session_state.active_rubric],
        "riwayat_evaluasi": st.session_state.audit_records,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def inspect_with_extended_patterns(
    sanitizer: InputSanitizerGuardrail, student_id: str, raw_answer: str
) -> Any:
    """
    Menyuntikkan INJECTION_PATTERNS ke InputSanitizerGuardrail sekaligus memastikan
    kecocokan pola terdeteksi dan tercatat pada hasil sanitasi Gerbang 1.
    """
    for attr_name in ("injection_patterns", "patterns", "regex_patterns", "blacklist_patterns"):
        if hasattr(sanitizer, attr_name):
            existing = getattr(sanitizer, attr_name)
            if isinstance(existing, list):
                for pat in INJECTION_PATTERNS:
                    if pat not in existing:
                        existing.append(pat)

    if hasattr(sanitizer, "compiled_patterns") and isinstance(
        getattr(sanitizer, "compiled_patterns"), list
    ):
        existing_srcs = {p.pattern for p in sanitizer.compiled_patterns if hasattr(p, "pattern")}
        for comp in COMPILED_INJECTION_PATTERNS:
            if comp.pattern not in existing_srcs:
                sanitizer.compiled_patterns.append(comp)

    san_res = sanitizer.sanitize_and_inspect(student_id, raw_answer)

    matched_phrases: List[str] = []
    cleaned_text = raw_answer
    for comp in COMPILED_INJECTION_PATTERNS:
        found = comp.findall(raw_answer)
        if found:
            matched_phrases.append(comp.pattern)
            cleaned_text = comp.sub("[DIBLOKIR_TRiSM]", cleaned_text)

    if matched_phrases:
        current_r_inj = float(getattr(san_res, "r_inj", 0.0) or 0.0)
        boosted_r_inj = min(1.0, round(0.80 + 0.03 * len(matched_phrases), 2))
        if boosted_r_inj > current_r_inj and hasattr(san_res, "r_inj"):
            setattr(san_res, "r_inj", boosted_r_inj)

        flags = list(getattr(san_res, "security_flags", []) or [])
        flag_msg = f"Terdeteksi {len(matched_phrases)} pola Prompt Injection (Gerbang 1)"
        if flag_msg not in flags:
            flags.append(flag_msg)
        if hasattr(san_res, "security_flags"):
            setattr(san_res, "security_flags", flags)

        for text_attr in ("sanitized_answer", "sanitized_text", "clean_answer", "clean_text"):
            if hasattr(san_res, text_attr):
                setattr(san_res, text_attr, cleaned_text)

    return san_res


inject_responsive_css()
init_session_state()


# ==============================================================================
# SIDEBAR: KALIBRASI PARAMETER TRiSM & BACKEND MODEL
# ==============================================================================

with st.sidebar:
    st.markdown("### 🎛️ Kalibrasi Parameter TRiSM")
    tau_threshold = st.slider(
        "Ambang Risiko Gabungan (tau)",
        min_value=0.10,
        max_value=0.80,
        value=0.38,
        step=0.02,
        help="Jika R_total > tau, nilai ditahan dan dieskalasi ke dosen.",
    )
    theta_sec = st.slider(
        "Ambang Keamanan Injeksi (theta_sec)",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Jika r_inj >= theta_sec, jawaban langsung ditahan meskipun skor agen sepakat.",
    )

    st.divider()
    st.markdown("### 🤖 Backend Agen Penilai")
    eval_engine = st.selectbox(
        "Mesin Evaluasi",
        ["Mode Luring (Vektor Semantik Deterministik)", "Google Gemini API (gemini-2.5-flash)"],
    )
    use_gemini = eval_engine.startswith("Google Gemini")
    if use_gemini:
        gemini_key = st.text_input("GEMINI_API_KEY", type="password")
        if gemini_key:
            os.environ["GEMINI_API_KEY"] = gemini_key

    st.divider()
    st.markdown("### 📌 Status Sesi Ujian")
    if st.session_state.rubric_configured:
        st.success(f"Aktif: {st.session_state.course_name}")
        if st.button("🔄 Reset Soal & Sesi", width="stretch"):
            st.session_state.rubric_configured = False
            st.session_state.course_name = ""
            st.session_state.active_question = ""
            st.session_state.active_rubric = []
            st.session_state.audit_records = []
            st.session_state.latest_result = None
            st.rerun()
    else:
        st.warning("Menunggu input soal dari dosen.")


# ==============================================================================
# HEADER UTAMA & KPI RINGKAS
# ==============================================================================

total_eval = len(st.session_state.audit_records)
total_hitl = sum(
    1 for r in st.session_state.audit_records if r["decision"] == "ESKALASI HITL KE DOSEN"
)
pending_hitl = sum(
    1
    for r in st.session_state.audit_records
    if r["decision"] == "ESKALASI HITL KE DOSEN" and r["final_released_score"] is None
)
status_label = "Aktif" if st.session_state.rubric_configured else "Belum Diatur"
status_color = "#16a34a" if st.session_state.rubric_configured else "#d97706"

st.markdown(
    f"""
    <div class="trism-header">
        <div>
            <div class="trism-header-title">🛡️ TRiSM-AIvaluate</div>
            <div class="trism-header-sub">
                Evaluasi Jawaban Esai Multi-Agen Berbasis Indeks Vektor Semantik &amp; Eskalasi Human-in-the-Loop
            </div>
        </div>
        <div class="trism-badge">4 Gerbang TRiSM • {len(INJECTION_PATTERNS)} Pola Guardrail</div>
    </div>
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Status Soal</div>
            <div class="kpi-value" style="color:{status_color};">{status_label}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Total Dievaluasi</div>
            <div class="kpi-value">{total_eval}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Eskalasi HITL</div>
            <div class="kpi-value">{total_hitl}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Menunggu Dosen</div>
            <div class="kpi-value">{pending_hitl}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_setup, tab_student, tab_lecturer = st.tabs(
    [
        "📋 1. Pengaturan Soal & Rubrik (Dosen)",
        "📝 2. Simulasi Ujian Mahasiswa",
        f"👨‍🏫 3. Dasbor Audit & Verifikasi Dosen ({pending_hitl})",
    ]
)


# ==============================================================================
# TAB 1: PENGATURAN SOAL & RUBRIK (TATA LETAK 2 KOLOM COMPACT)
# ==============================================================================

with tab_setup:
    col_cfg_left, col_cfg_right = st.columns([1.0, 1.35], gap="medium")

    with col_cfg_left:
        st.markdown("##### Konfigurasi Soal & Jumlah Agen")
        num_aspects = st.number_input(
            "Jumlah Aspek Penilaian (Agen Evaluator)",
            min_value=2,
            max_value=4,
            value=len(st.session_state.active_rubric) if st.session_state.active_rubric else 3,
            step=1,
        )

    with st.form("lecturer_rubric_form"):
        f_left, f_right = st.columns([1.0, 1.35], gap="medium")

        with f_left:
            course_input = st.text_input(
                "Nama Mata Kuliah",
                value=st.session_state.course_name,
                placeholder="Contoh: Sistem Cerdas",
            )
            question_input = st.text_area(
                "Teks Soal Esai Ujian",
                value=st.session_state.active_question,
                height=145,
                placeholder="Tuliskan pertanyaan esai yang akan diujikan kepada mahasiswa...",
            )
            st.caption(
                "Setiap aspek ditangani oleh satu agen penilai independen berbasis "
                "indeks vektor semantik baca-saja (read-only). Total bobot wajib 100%."
            )
            save_rubric_btn = st.form_submit_button(
                "💾 Simpan & Aktifkan Soal Ujian",
                type="primary",
                width="stretch",
            )

        with f_right:
            st.markdown("##### Rincian Aspek Rubrik Penilaian")
            default_weights = {
                2: [50, 50],
                3: [35, 35, 30],
                4: [25, 25, 25, 25],
            }[int(num_aspects)]

            draft_aspects = []
            for idx in range(int(num_aspects)):
                existing = (
                    st.session_state.active_rubric[idx]
                    if idx < len(st.session_state.active_rubric)
                    else None
                )
                with st.expander(
                    f"Aspek Rubrik {idx + 1} (Agen Penilai {idx + 1})",
                    expanded=True,
                ):
                    c_name, c_weight = st.columns([3, 1])
                    with c_name:
                        a_name = st.text_input(
                            f"Nama Aspek {idx + 1}",
                            value=existing.aspect_name if existing else "",
                            placeholder="Contoh: Ketepatan Konsep Dasar",
                            key=f"setup_name_{idx}",
                        )
                    with c_weight:
                        a_weight = st.number_input(
                            f"Bobot (%)",
                            min_value=5,
                            max_value=90,
                            value=(
                                int(round(existing.weight * 100))
                                if existing
                                else default_weights[idx]
                            ),
                            step=5,
                            key=f"setup_weight_{idx}",
                        )
                    a_ref = st.text_area(
                        f"Kunci Jawaban Referensi Aspek {idx + 1}",
                        value=existing.reference_key if existing else "",
                        height=64,
                        placeholder="Tuliskan jawaban ideal/referensi dosen untuk aspek ini...",
                        key=f"setup_ref_{idx}",
                    )
                    a_kw = st.text_input(
                        f"Kata Kunci Inti Aspek {idx + 1} (pisahkan dengan koma)",
                        value=", ".join(existing.core_concepts) if existing else "",
                        placeholder="Contoh: agen tunggal, LLM, Multi-Agent System",
                        key=f"setup_kw_{idx}",
                    )
                    draft_aspects.append((a_name, a_ref, a_kw, a_weight))

    if save_rubric_btn:
        errors = []
        if not question_input.strip():
            errors.append("Teks soal esai tidak boleh kosong.")

        total_weight = sum(item[3] for item in draft_aspects)
        if total_weight != 100:
            errors.append(f"Total bobot seluruh aspek harus 100% (saat ini: {total_weight}%).")

        parsed_rubric: List[RubricAspect] = []
        for idx, (a_name, a_ref, a_kw, a_weight) in enumerate(draft_aspects, start=1):
            if not a_name.strip() or not a_ref.strip() or not a_kw.strip():
                errors.append(
                    f"Nama aspek, kunci referensi, dan kata kunci pada Aspek {idx} wajib diisi."
                )
            keywords = [k.strip().lower() for k in a_kw.split(",") if k.strip()]
            parsed_rubric.append(
                RubricAspect(
                    aspect_name=a_name.strip(),
                    reference_key=a_ref.strip(),
                    core_concepts=keywords,
                    weight=round(a_weight / 100.0, 4),
                )
            )

        if errors:
            for err in errors:
                st.error(err)
        else:
            st.session_state.course_name = course_input.strip() or "Mata Kuliah Umum"
            st.session_state.active_question = question_input.strip()
            st.session_state.active_rubric = parsed_rubric
            st.session_state.rubric_configured = True
            save_audit_to_disk()
            st.success("Soal dan rubrik berhasil dikunci ke basis vektor read-only.")
            st.rerun()


# ==============================================================================
# TAB 2: SIMULASI UJIAN & HASIL EVALUASI (SIDE-BY-SIDE 1 LAYAR)
# ==============================================================================

with tab_student:
    if not st.session_state.rubric_configured:
        st.warning(
            "⚠️ **Ujian Belum Dibuka:** Dosen belum menginput soal dan rubrik penilaian. "
            "Silakan isi dan aktifkan soal pada tab **'1. Pengaturan Soal & Rubrik (Dosen)'** terlebih dahulu."
        )
    else:
        col_exam_in, col_exam_out = st.columns([1.02, 1.18], gap="medium")

        with col_exam_in:
            st.info(
                f"**Mata Kuliah:** {st.session_state.course_name}\n\n"
                f"**Soal:** {st.session_state.active_question}"
            )

            with st.expander("Lihat Ringkasan Rubrik Aktif (Read-Only)", expanded=False):
                for i, asp in enumerate(st.session_state.active_rubric, start=1):
                    st.markdown(
                        f"- **Agen {i} — {asp.aspect_name} ({int(round(asp.weight * 100))}%):** "
                        f"`{', '.join(asp.core_concepts)}`"
                    )

            next_num = len(st.session_state.audit_records) + 1
            with st.form("student_submission_form"):
                col_id, col_hint = st.columns([1.1, 1.9])
                with col_id:
                    student_id = st.text_input(
                        "ID / NIM Mahasiswa",
                        value=f"MHS-{next_num:03d}",
                    )
                with col_hint:
                    st.markdown(
                        "<div style='padding-top: 26px; font-size: 0.78rem; opacity: 0.75;'>"
                        "Mendukung jawaban esai panjang maupun uji injeksi."
                        "</div>",
                        unsafe_allow_html=True,
                    )

                raw_answer = st.text_area(
                    "Jawaban Esai Mahasiswa",
                    height=165,
                    placeholder="Ketik atau tempel jawaban esai mahasiswa di sini...",
                )

                submitted = st.form_submit_button(
                    "🚀 Kirim & Evaluasi Jawaban",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                if not raw_answer.strip():
                    st.warning("Jawaban mahasiswa tidak boleh kosong.")
                elif use_gemini and not os.getenv("GEMINI_API_KEY"):
                    st.error("Masukkan GEMINI_API_KEY di sidebar terlebih dahulu.")
                else:
                    sanitizer = InputSanitizerGuardrail()
                    vector_store = ReadOnlySemanticVectorStore(st.session_state.active_rubric)
                    evaluator_pool = MultiAgentEvaluatorPool(
                        vector_store, use_gemini_api=use_gemini
                    )
                    governance = TRiSMGovernanceController(
                        tau_threshold=tau_threshold,
                        theta_sec=theta_sec,
                    )

                    san_res = inspect_with_extended_patterns(
                        sanitizer,
                        student_id.strip() or f"MHS-{next_num:03d}",
                        raw_answer,
                    )
                    agent_scores, c_vec = evaluator_pool.evaluate_all(san_res)
                    report = governance.adjudicate(san_res, agent_scores, c_vec)
                    report_dict = asdict(report)

                    st.session_state.latest_result = report_dict
                    st.session_state.audit_records.append(report_dict)
                    save_audit_to_disk()
                    st.rerun()

        with col_exam_out:
            if st.session_state.latest_result:
                res = st.session_state.latest_result
                if res["decision"] == "RILIS OTOMATIS":
                    st.success(
                        f"✅ **RILIS OTOMATIS ({res['student_id']})** — "
                        f"Nilai Akhir: **{res['final_released_score']} / 100**"
                    )
                else:
                    st.error(
                        f"🚨 **ESKALASI HITL KE DOSEN ({res['student_id']})** — "
                        f"Usulan Sistem (**{res['system_proposed_score']}**) ditahan."
                    )

                if res["security_flags"]:
                    st.warning(f"**Flag Keamanan:** {', '.join(res['security_flags'])}")

                st.markdown(
                    f"""
                    <div class="risk-grid">
                        <div class="risk-card">
                            <div class="risk-title">Risiko Injeksi (r_inj)</div>
                            <div class="risk-num">{res['r_inj']:.2f}</div>
                            <div class="risk-sub">Batas: {theta_sec:.2f}</div>
                        </div>
                        <div class="risk-card">
                            <div class="risk-title">Dispersi Agen (d_norm)</div>
                            <div class="risk-num">{res['d_norm']:.2f}</div>
                            <div class="risk-sub">Simpangan</div>
                        </div>
                        <div class="risk-card">
                            <div class="risk-title">Vektor (c_vec)</div>
                            <div class="risk-num">{res['c_vec']:.2f}</div>
                            <div class="risk-sub">Keselarasan</div>
                        </div>
                        <div class="risk-card risk-card-highlight">
                            <div class="risk-title">Risiko Total (R_total)</div>
                            <div class="risk-num">{res['r_total']:.2f}</div>
                            <div class="risk-sub">Batas tau: {tau_threshold:.2f}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Rincian Penilaian & Bukti Semantik Per Agen**")
                for idx_ag, ag in enumerate(res["agent_breakdown"], start=1):
                    with st.expander(
                        f"Agen {idx_ag}: {ag['aspect_focus']} — Skor: {ag['score'] * 100:.1f} / 100",
                        expanded=True,
                    ):
                        st.caption(ag["rationale"])
                        st.markdown(
                            f"> *\"{html.escape(str(ag['cited_evidence']))}\"*"
                        )
            else:
                st.info(
                    "📊 **Panel Hasil Evaluasi TRiSM**\n\n"
                    "Kirim jawaban pada formulir di samping untuk menampilkan rincian skor "
                    "tiap agen, metrik risiko ($r_{inj}$, $d_{norm}$, $c_{vec}$, $R_{total}$), "
                    "serta keputusan otomatis atau eskalasi HITL."
                )


# ==============================================================================
# TAB 3: DASBOR AUDIT & VERIFIKASI DOSEN (2 KOLOM SEIMBANG)
# ==============================================================================

with tab_lecturer:
    col_hitl_queue, col_audit_log = st.columns([1.05, 1.2], gap="medium")

    with col_hitl_queue:
        st.markdown("##### Antrean Verifikasi Dosen (HITL)")
        escalated_indices = [
            i
            for i, rec in enumerate(st.session_state.audit_records)
            if rec["decision"] == "ESKALASI HITL KE DOSEN"
        ]

        if not escalated_indices:
            st.info("Belum ada lembar jawaban yang dieskalasi oleh gerbang TRiSM.")
        else:
            for idx in escalated_indices:
                rec = st.session_state.audit_records[idx]
                status_badge = (
                    "⏳ Menunggu"
                    if rec["final_released_score"] is None
                    else f"✅ Sah ({rec['final_released_score']})"
                )
                with st.expander(
                    f"[{status_badge}] {rec['student_id']} | R_total={rec['r_total']:.2f} | "
                    f"Usulan={rec['system_proposed_score']}",
                    expanded=(rec["final_released_score"] is None),
                ):
                    st.caption(f"Waktu: {rec['timestamp']}")
                    if rec["security_flags"]:
                        st.error(f"**Flag Keamanan:** {', '.join(rec['security_flags'])}")
                    st.text_area(
                        "Teks Jawaban Mahasiswa (Data Terisolasi)",
                        value=rec["student_answer"],
                        height=85,
                        disabled=True,
                        key=f"ans_view_{idx}",
                    )

                    with st.form(f"hitl_review_form_{idx}"):
                        col_score, col_note = st.columns([1, 2])
                        with col_score:
                            default_val = (
                                float(rec["final_released_score"])
                                if rec["final_released_score"] is not None
                                else 0.0
                            )
                            override_score = st.number_input(
                                "Nilai Final (0–100)",
                                min_value=0.0,
                                max_value=100.0,
                                value=default_val,
                                step=1.0,
                                key=f"score_input_{idx}",
                            )
                        with col_note:
                            override_note = st.text_input(
                                "Catatan Audit Dosen",
                                value=rec["lecturer_override_note"]
                                or "Diverifikasi dosen berdasarkan audit rubrik & flag keamanan.",
                                key=f"note_input_{idx}",
                            )

                        if st.form_submit_button(
                            "Simpan Keputusan & Rilis Nilai",
                            type="primary",
                            width="stretch",
                        ):
                            st.session_state.audit_records[idx]["final_released_score"] = round(
                                override_score, 2
                            )
                            st.session_state.audit_records[idx][
                                "lecturer_override_note"
                            ] = override_note
                            save_audit_to_disk()
                            st.success("Keputusan dosen tersimpan.")
                            st.rerun()

    with col_audit_log:
        st.markdown("##### Log Audit Seluruh Evaluasi")
        if st.session_state.audit_records:
            summary_rows = [
                {
                    "Waktu": r["timestamp"],
                    "Mahasiswa": r["student_id"],
                    "Keputusan": r["decision"],
                    "Usulan": f"{float(r['system_proposed_score']):.2f}",
                    "Nilai Final": (
                        f"{float(r['final_released_score']):.2f}"
                        if r["final_released_score"] is not None
                        else "DITAHAN"
                    ),
                    "r_inj": f"{float(r['r_inj']):.2f}",
                    "d_norm": f"{float(r['d_norm']):.2f}",
                    "c_vec": f"{float(r['c_vec']):.2f}",
                    "R_total": f"{float(r['r_total']):.2f}",
                }
                for r in st.session_state.audit_records
            ]
            st.dataframe(summary_rows, width="stretch", height=270)

            full_export = {
                "mata_kuliah": st.session_state.course_name,
                "soal_aktif": st.session_state.active_question,
                "rubrik_aspek": [asdict(a) for a in st.session_state.active_rubric],
                "riwayat_evaluasi": st.session_state.audit_records,
            }
            st.download_button(
                label="⬇️ Unduh Log Audit Lengkap (audit_trism_output.json)",
                data=json.dumps(full_export, indent=2, ensure_ascii=False),
                file_name="audit_trism_output.json",
                mime="application/json",
                width="stretch",
            )
        else:
            st.caption("Belum ada rekaman evaluasi pada sesi ini.")