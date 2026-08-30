# ── stdlib ────────────────────────────────────────────────────────────────────
import argparse
import json
import math
import os
import re
import uuid
from pathlib import Path

# ── third-party ───────────────────────────────────────────────────────────────
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from pinecone import Pinecone, ServerlessSpec

# Docling — lightweight text-only extraction
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

load_dotenv()


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX   = os.getenv("PINECONE_INDEX",   "bearingbot")
PINECONE_CLOUD   = os.getenv("PINECONE_CLOUD",   "aws")
PINECONE_REGION  = os.getenv("PINECONE_REGION",  "us-east-1")

OLLAMA_URL     = os.getenv("OLLAMA_URL",     "http://localhost:11434/api/chat")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",   "qwen2.5:7b")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))

EMBED_MODEL     = "all-mpnet-base-v2"
EMBED_DIM       = 768
CHUNK_SIZE      = 600
CHUNK_OVERLAP   = 120
TOP_K           = 4
BATCH_SIZE      = 64
RAG_CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "4000"))
HISTORY_TURNS   = int(os.getenv("HISTORY_TURNS",   "3"))

E_STEEL = 200e9  # Pa


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  PINECONE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_pinecone_index():
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is not set. Add it to your .env file.")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    existing = [i.name for i in pc.list_indexes()]
    if PINECONE_INDEX not in existing:
        print(f"[Pinecone] Creating index '{PINECONE_INDEX}' (dim={EMBED_DIM}) …")
        pc.create_index(
            name=PINECONE_INDEX,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
    else:
        print(f"[Pinecone] Using existing index '{PINECONE_INDEX}'.")
    return pc.Index(PINECONE_INDEX)


def list_ingested_sources(index) -> list[str]:
    try:
        ids = []
        for page in index.list(prefix="", limit=100):
            ids.extend(page)
            if len(ids) >= 1000:
                break
        return sorted({i.split("__")[0] for i in ids if "__" in i})
    except Exception:
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  DOCLING PDF → TEXT
# ═══════════════════════════════════════════════════════════════════════════════

def _make_converter() -> DocumentConverter:
    opts = PdfPipelineOptions()
    opts.do_ocr                    = False
    opts.do_table_structure        = True
    opts.do_picture_classification = False
    opts.do_picture_description    = False
    opts.do_chart_extraction       = False
    opts.do_code_enrichment        = False
    opts.do_formula_enrichment     = True
    opts.generate_page_images      = False
    opts.generate_picture_images   = False
    opts.generate_table_images     = False
    opts.force_backend_text        = True
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=opts,
                backend=PyPdfiumDocumentBackend,
            )
        }
    )


def extract_text_docling(pdf_path: str) -> str:
    print(f"  [Docling] Converting '{Path(pdf_path).name}' …")
    converter = _make_converter()
    result    = converter.convert(pdf_path)
    markdown  = result.document.export_to_markdown()
    print(f"  [Docling] Extracted {len(markdown):,} characters.")
    return markdown


def chunk_text(text: str, source: str,
               size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    slug   = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(source).stem)[:60]
    chunks, start, idx = [], 0, 0
    while start < len(text):
        end = min(start + size, len(text))
        cid = f"{slug}__{idx}__{uuid.uuid4().hex[:8]}"
        chunks.append({
            "id":        cid,
            "text":      text[start:end],
            "source":    Path(source).name,
            "chunk_idx": idx,
        })
        start += size - overlap
        idx   += 1
    return chunks


def ingest_pdf(pdf_path: str, index, embed_model=None, force: bool = False) -> int:
    if embed_model is None:
        embed_model = SentenceTransformer(EMBED_MODEL)
    source_name = Path(pdf_path).name
    if not force:
        slug     = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(pdf_path).stem)[:60]
        existing = list_ingested_sources(index)
        if any(slug == s for s in existing):
            print(f"  [skip] '{source_name}' already ingested.")
            return 0
    markdown = extract_text_docling(pdf_path)
    chunks   = chunk_text(markdown, pdf_path)
    print(f"  [chunk] {len(chunks)} chunks from '{source_name}'")
    texts      = [c["text"] for c in chunks]
    embeddings = embed_model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    ).tolist()
    vectors = [
        {
            "id":     c["id"],
            "values": embeddings[i],
            "metadata": {
                "text":      c["text"],
                "source":    c["source"],
                "chunk_idx": c["chunk_idx"],
            },
        }
        for i, c in enumerate(chunks)
    ]
    for start in tqdm(range(0, len(vectors), BATCH_SIZE), desc="Upserting", unit="batch"):
        index.upsert(vectors=vectors[start : start + BATCH_SIZE])
    print(f"  [done] Upserted {len(vectors)} vectors for '{source_name}'.")
    return len(vectors)


def delete_source(source_name: str, index, embed_model) -> int:
    dummy   = np.zeros(EMBED_DIM, dtype="float32").tolist()
    results = index.query(
        vector=dummy, top_k=10_000,
        filter={"source": {"$eq": source_name}},
        include_metadata=False,
    )
    ids = [m["id"] for m in results.get("matches", [])]
    if ids:
        index.delete(ids=ids)
        print(f"  [delete] Removed {len(ids)} vectors for '{source_name}'.")
    return len(ids)

def retrieve(query: str, index, embed_model, top_k: int = TOP_K) -> list[str]:
    q_emb   = embed_model.encode([query], normalize_embeddings=True).tolist()[0]
    results = index.query(vector=q_emb, top_k=top_k, include_metadata=True)
    return [m["metadata"]["text"] for m in results.get("matches", [])]

def shaft_from_deflection(force_n: float, deflection_mm: float,
                           span_mm: float, beam_type: str) -> dict:
    coeff = 48.0 if beam_type == "simply_supported" else 3.0
    I_m4  = (force_n * (span_mm / 1000) ** 3) / (coeff * E_STEEL * (deflection_mm / 1000))
    d_mm  = ((64.0 * I_m4 / math.pi) ** 0.25) * 1000.0
    return {"I_required_mm4": round(I_m4 * 1e12, 4), "d_min_mm": round(d_mm, 3)}


def iso281_equivalent_load(radial_kn: float, axial_kn: float,
                            X: float, Y: float, num_bearings: int) -> dict:
    fr_per = radial_kn / max(num_bearings, 1)
    fa_fr  = axial_kn / fr_per if fr_per > 0 else 0.0
    P      = X * fr_per + Y * axial_kn
    return {
        "X": X, "Y": Y,
        "fa_fr_ratio":       round(fa_fr,  3),
        "fr_per_bearing_kn": round(fr_per, 4),
        "P_kn":              round(P,      4),
    }


def l10_life(C_kn: float, P_kn: float,
             speed_rpm: float, exponent: float) -> float:
    return round((1e6 / (60.0 * max(speed_rpm, 1.0))) * (C_kn / P_kn) ** exponent, 0)


def bearings_needed_for_life(C_kn, radial_kn, axial_kn, X, Y,
                              life_exp, speed_rpm, req_life_h, start_n=1):
    P = 0.0
    for n in range(start_n, 20):
        ld  = iso281_equivalent_load(radial_kn, axial_kn, X, Y, n)
        P   = ld["P_kn"]
        if P <= 0:
            break
        L10 = l10_life(C_kn, P, speed_rpm, life_exp)
        if L10 >= req_life_h:
            return {"num_bearings": n, "L10h": L10, "P_kn": round(P, 4)}
    return {"num_bearings": 19, "L10h": 0, "P_kn": round(P, 4)}


def bearing_arrangement(num_bearings, span_mm, axial_kn, radial_kn,
                         fa_fr_ratio, d_min_mm):
    """Compute front/back split and arrangement type from engineering rules."""
    if fa_fr_ratio <= 0.05:
        arr_type  = "Float–Float"
        fixed_end = "neither (pure radial load)"
        front     = num_bearings // 2 if num_bearings > 1 else 1
        back      = num_bearings - front
        note      = ("Both ends float. Deep groove ball or cylindrical roller "
                     "bearings at both ends.")
    elif fa_fr_ratio <= 0.35:
        arr_type  = "Fixed–Float"
        fixed_end = "back / drive end"
        back      = math.ceil(num_bearings / 2)
        front     = num_bearings - back
        note      = (f"Fixed end ({back} bearing(s)): carries axial + radial. "
                     f"Float end ({front} bearing(s)): radial only. "
                     "Angular contact or paired DGBB at fixed end.")
    else:
        fixed_end = "back / drive end"
        if num_bearings == 1:
            arr_type = "Fixed–Float (upgrade recommended for high axial)"
            back, front = 1, 0
            note = ("Single bearing on high axial load — consider 2 angular "
                    "contact bearings at fixed end.")
        else:
            back  = max(2, math.ceil(num_bearings * 0.6))
            front = num_bearings - back
            pair  = ("DB Back-to-Back" if fa_fr_ratio > 0.8 else "DF Face-to-Face")
            arr_type = f"Fixed–Float ({pair} at fixed end)"
            note = (f"Fixed end: {back} bearings in {pair} arrangement. "
                    f"Float end: {front} bearing(s), radial only.")

    span_to_d = round(span_mm / d_min_mm, 2) if d_min_mm > 0 else 0
    if span_to_d < 6:
        span_verdict = f"Span/d = {span_to_d} — below 6:1 minimum, consider wider span."
    elif span_to_d <= 10:
        span_verdict = f"Span/d = {span_to_d} — within optimal 6–10:1 range ✓"
    else:
        span_verdict = f"Span/d = {span_to_d} — above 10:1, shaft flexibility risk."

    return {
        "total": num_bearings, "front": front, "back": back,
        "arrangement": arr_type, "fixed_end": fixed_end,
        "fa_fr": round(fa_fr_ratio, 3),
        "span_mm": round(span_mm, 1), "span_to_d": span_to_d,
        "note": note, "span_verdict": span_verdict,
    }


def run_calculations(
    force_n:             float,
    deflection_mm:       float,
    span_mm:             float,
    beam_type:           str,
    C_kn:                float,
    X:                   float,
    Y:                   float,
    life_exponent:       float,
    axial_kn:            float      = 0.0,
    speed_rpm:           float|None = None,
    num_bearings:        int        = 1,
    required_life_hours: float|None = None,
    bearing_types:       list|None  = None,
    bearing_designation: str        = "",  # exact code from catalog, filled by LLM
) -> dict:
    for name, val in [("C_kn", C_kn), ("X", X), ("Y", Y), ("life_exponent", life_exponent)]:
        if val is None:
            raise ValueError(f"'{name}' missing — ingest a catalog PDF first.")

    shaft = shaft_from_deflection(force_n, deflection_mm, span_mm, beam_type)
    load  = iso281_equivalent_load(force_n / 1000.0, axial_kn, X, Y, num_bearings)

    # Select bearing type from list provided by LLM
    if bearing_types:
        rec = next(
            (e for e in sorted(bearing_types, key=lambda e: e.get("max_fa_fr", 0))
             if load["fa_fr_ratio"] <= e.get("max_fa_fr", float("inf"))),
            bearing_types[-1],
        )
    else:
        rec = {"type": "—", "series": "—", "reason": ""}

    result: dict = {
        "designation": bearing_designation,
        "shaft":  shaft,
        "load":   load,
        "rec":    rec,
        "C_kn":   C_kn,
        "inputs": {
            "force_n": force_n, "deflection_mm": deflection_mm,
            "span_mm": span_mm, "beam_type": beam_type,
            "axial_kn": axial_kn, "speed_rpm": speed_rpm,
            "num_bearings": num_bearings,
            "required_life_hours": required_life_hours,
            "X": X, "Y": Y, "life_exponent": life_exponent,
        },
    }

    final_n = num_bearings

    if speed_rpm:
        P      = load["P_kn"]
        L10    = l10_life(C_kn, P, speed_rpm, life_exponent)
        safety = round(C_kn / P, 2) if P > 0 else None

        # L10 progression table (used in expandable UI section)
        progression = []
        for n_try in range(1, min(num_bearings + 5, 9)):
            ld   = iso281_equivalent_load(force_n / 1000.0, axial_kn, X, Y, n_try)
            l10n = l10_life(C_kn, ld["P_kn"], speed_rpm, life_exponent)
            progression.append({"n": n_try, "P_kn": ld["P_kn"], "L10h": l10n})

        life_entry: dict = {
            "C_kn": C_kn, "P_kn": P, "L10h": L10,
            "safety": safety, "progression": progression,
        }

        if required_life_hours and L10 < required_life_hours:
            life_entry["life_met"] = False
            rec2 = bearings_needed_for_life(
                C_kn, force_n / 1000.0, axial_kn,
                X, Y, life_exponent, speed_rpm, required_life_hours, num_bearings,
            )
            life_entry["suggested_n"]  = rec2["num_bearings"]
            life_entry["achieved_L10"] = rec2["L10h"]
            life_entry["P_at_n"]       = rec2["P_kn"]
            final_n = rec2["num_bearings"]
        else:
            life_entry["life_met"] = True

        result["life"] = life_entry

    result["arrangement"] = bearing_arrangement(
        num_bearings=final_n,
        span_mm=span_mm,
        axial_kn=axial_kn,
        radial_kn=force_n / 1000.0,
        fa_fr_ratio=load["fa_fr_ratio"],
        d_min_mm=shaft["d_min_mm"],
    )
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  SYSTEM PROMPT  — answer-first, concise, bearing-code-focused
# ═══════════════════════════════════════════════════════════════════════════════

BASE_SYSTEM_PROMPT = """You are BearingBot — a bearing selection expert.
Answer the user's question directly and concisely.
Do NOT show intermediate calculation steps unless explicitly asked.

══════════════════════════════════════════════════════
CARDINAL RULE
══════════════════════════════════════════════════════
ALL bearing data — designations, C ratings, C0 ratings,
X/Y factors, bore tables, life exponents, series names —
MUST come verbatim from [REFERENCE KNOWLEDGE].
Never use training-memory for bearing specs.
If a value is absent from [REFERENCE KNOWLEDGE], say so and
ask the user to ingest the relevant catalog page.
══════════════════════════════════════════════════════

═══════════════════════════════════════
HOW TO RESPOND TO EACH QUESTION TYPE
═══════════════════════════════════════

The user may ask any question below, or several at once.
Answer exactly what is asked. Ask only for inputs still missing
(max 2 at a time — never dump a full input checklist on the user).

──────────────────────────────────────────────────────
Q1  "Which bearing?" / "What bearing should I use?"
──────────────────────────────────────────────────────
Inputs needed: radial_force_N, axial_force_N (0 if none),
               deflection_mm, span_mm, beam_type.

Python computes d_min internally (not shown to user).
YOU search [REFERENCE KNOWLEDGE] for the first available bore
≥ d_min that suits the application's Fa/Fr ratio.

Answer format — lead with the code, nothing else first:
  **Bearing: [EXACT DESIGNATION]**
  Type: [type] | Series: [series] | Bore: [X] mm
  C = [X] kN | C₀ = [X] kN
  (one sentence reason from reference)

──────────────────────────────────────────────────────
Q2  "How many bearings?" / "How many do I need?"
──────────────────────────────────────────────────────
Inputs needed: Q1 inputs + speed_rpm + required_life_hours.

Python iterates bearing count until L10 ≥ target.

Answer format:
  **[N] × [DESIGNATION] required**
  L10 = [X,XXX] h at N bearings (target: [T] h)
  (one sentence: why N-1 is insufficient, if applicable)
  Show the L10 table only if the user asks for it.

──────────────────────────────────────────────────────
Q3  "Front and back?" / "How many at each end?"
──────────────────────────────────────────────────────
Inputs needed: Q2 result (total count already known).

Answer format:
  **Front end (float): [N_front] × [DESIGNATION]**
  **Back end (fixed):  [N_back]  × [DESIGNATION]**
  Arrangement: [type] | Fixed end: [location]
  (one sentence reason based on Fa/Fr)

──────────────────────────────────────────────────────
Q4  "Bearing span?" / "What is the configuration?"
──────────────────────────────────────────────────────
Inputs needed: span_mm (already known from shaft calc).

Answer format:
  **Span: [X] mm | Span/d = [ratio]:1**
  [verdict: optimal / too short / too long]

──────────────────────────────────────────────────────
General / follow-up questions
──────────────────────────────────────────────────────
Answer conversationally from [REFERENCE KNOWLEDGE].
State explicitly if the reference is silent on a point
(mounting fits, lubrication, preload, seals, etc.).

═══════════════════════════════════
WORKFLOW
═══════════════════════════════════
1. Identify which question(s) the user is asking.
2. Check which inputs are already in the conversation.
3. Ask ONLY for still-missing inputs (1–2, not a full list).
4. Once all needed inputs are known, emit <CALC>…</CALC>.
5. After receiving [SYSTEM: {…}] with results, give the
   clean answer above. No formulas. No I/mm⁴ values.
   ALWAYS show the full bearing designation in bold.

═════════════════════════════════════════
CALC TRIGGER — emit when all inputs known
═════════════════════════════════════════
bearing_designation = exact code copied from [REFERENCE KNOWLEDGE]
(e.g. "6308-2Z", "NU 2310 ECP", "7210 BECBP")

<CALC>{"force_n": <N>, "deflection_mm": <mm>, "span_mm": <mm>,
"beam_type": "<simply_supported|cantilever>",
"axial_kn": <kN>, "speed_rpm": <rpm or null>,
"num_bearings": <n>, "required_life_hours": <h or null>,
"C_kn": <from catalog>, "X": <from catalog>, "Y": <from catalog>,
"life_exponent": <3 or 3.333>,
"bearing_designation": "<EXACT CODE from [REFERENCE KNOWLEDGE]>",
"bearing_types": [{"type": "<name>", "max_fa_fr": <ratio>,
                   "series": "<series>", "reason": "<why>"}]}</CALC>

Do NOT emit CALC until C_kn, X, Y, life_exponent, and
bearing_designation are all confirmed from [REFERENCE KNOWLEDGE].

═════════════════════════════════════════
AFTER RECEIVING [SYSTEM: {…}] RESULTS
═════════════════════════════════════════
• Answer only what the user asked — keep it short.
• ALWAYS open with the bearing designation in bold.
• Never show raw JSON, I values, or intermediate formulas.
• Show units on every number."""


def build_system_prompt(rag_context: str) -> str:
    sep = "\n\n══════════════════════════════════════════════════════\n"
    if rag_context:
        return (
            BASE_SYSTEM_PROMPT + sep
            + "[REFERENCE KNOWLEDGE — from ingested PDFs]\n"
            + "══════════════════════════════════════════════════════\n"
            + rag_context
        )
    return (
        BASE_SYSTEM_PROMPT + sep
        + "⚠️  REFERENCE KNOWLEDGE IS EMPTY — no PDFs ingested yet.\n"
        + "Upload a bearing catalog PDF in the sidebar to begin."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 8.  OLLAMA INTERFACE
# ═══════════════════════════════════════════════════════════════════════════════

def extract_calc(text: str) -> dict | None:
    m = re.search(r"<CALC>(.*?)</CALC>", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def _truncate_rag(rag_context: str, max_chars: int = RAG_CHUNK_CHARS) -> str:
    if len(rag_context) <= max_chars:
        return rag_context
    truncated = rag_context[:max_chars]
    last_sep  = truncated.rfind("\n\n---\n")
    if last_sep > max_chars // 2:
        truncated = truncated[:last_sep]
    return truncated + "\n\n[… RAG context truncated …]"


def _trim_history(messages: list, keep_turns: int = HISTORY_TURNS) -> list:
    """Keep all messages in chronological order; drop oldest beyond window."""
    system_msgs = [m for m in messages if m["role"] == "system"]
    other_msgs  = [m for m in messages if m["role"] != "system"]
    return system_msgs + other_msgs[-(keep_turns * 2):]


def chat_with_ollama(messages: list, placeholder=None) -> str:
    collected, display = [], ""
    try:
        with requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": messages,
                  "stream": True, "options": {"temperature": 0.1}},
            timeout=(10, OLLAMA_TIMEOUT),
            stream=True,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                token = chunk.get("message", {}).get("content", "")
                collected.append(token)
                if placeholder is not None:
                    display += token
                    visible  = re.sub(r"<CALC>.*?</CALC>", "", display, flags=re.DOTALL)
                    placeholder.markdown(visible + "▌")
                if chunk.get("done"):
                    break
    except requests.exceptions.Timeout:
        return (
            "⚠️ Ollama timed out.\n\n"
            f"- Increase `OLLAMA_TIMEOUT` in `.env` (current: {OLLAMA_TIMEOUT} s)\n"
            f"- Reduce `RAG_CHUNK_CHARS` (current: {RAG_CHUNK_CHARS})\n"
            "- Try a smaller model via `OLLAMA_MODEL`"
        )
    except Exception as e:
        return f"⚠️ Ollama error: {e}"

    full_reply = "".join(collected)
    if placeholder is not None:
        visible = re.sub(r"<CALC>.*?</CALC>\n?", "", full_reply, flags=re.DOTALL).strip()
        placeholder.markdown(visible)
    return full_reply


# ═══════════════════════════════════════════════════════════════════════════════
# 9.  RESULT CARDS  — clean answer view, no raw numbers
# ═══════════════════════════════════════════════════════════════════════════════

def render_result_cards(result: dict):
    shaft       = result.get("shaft",       {})
    load        = result.get("load",        {})
    life        = result.get("life",        {})
    rec         = result.get("rec",         {})
    arrangement = result.get("arrangement", {})
    designation = result.get("designation", "")
    C_kn        = result.get("C_kn")

    st.divider()

    # ── Hero: bearing designation ─────────────────────────────────────────────
    if designation:
        st.success(f"### 🏷️  `{designation}`")
    else:
        st.warning("### 🏷️  Bearing code — see explanation above")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Type",           rec.get("type",   "—"))
        st.metric("Series",         rec.get("series", "—"))
    with c2:
        st.metric("Min bore (d_min)", f"{shaft.get('d_min_mm', '?')} mm")
        st.metric("C — dyn. rating",  f"{C_kn} kN" if C_kn else "—")
    with c3:
        st.metric("Equiv. load P",  f"{load.get('P_kn', '?')} kN")
        st.metric("Fa/Fr",          str(load.get("fa_fr_ratio", "—")))

    st.divider()

    # ── Count + Arrangement side by side ──────────────────────────────────────
    count_col, arr_col = st.columns(2)

    with count_col:
        st.subheader("🔢 Bearing Count")
        life_met = life.get("life_met", True) if life else True
        final_n  = (life.get("suggested_n") if (life and not life_met)
                    else result["inputs"].get("num_bearings", 1))
        req_life = result["inputs"].get("required_life_hours")

        if life:
            if life_met:
                st.success(
                    f"**{final_n} bearing(s)** meet the target\n\n"
                    f"L10 = **{int(life.get('L10h', 0)):,} h**"
                    + (f"  (target: {int(req_life):,} h)" if req_life else "")
                )
            else:
                st.error(
                    f"**{final_n} bearings required**\n\n"
                    f"L10 = **{int(life.get('achieved_L10', 0)):,} h**"
                    + (f"  (target: {int(req_life):,} h)" if req_life else "")
                )
        else:
            st.info(
                f"**{final_n} bearing(s)** specified.\n\n"
                "Provide speed & life target to check L10 life."
            )

        # Collapsible progression table
        progression = life.get("progression", []) if life else []
        if len(progression) > 1:
            with st.expander("L10 vs bearing count"):
                for row in progression:
                    hit = req_life and row["L10h"] >= req_life
                    st.write(
                        f"n = {row['n']}:  P = {row['P_kn']} kN  →  "
                        f"L10 = {int(row['L10h']):,} h" + ("  ✓" if hit else "")
                    )

    with arr_col:
        if arrangement:
            st.subheader("📐 Front / Back Split")
            desig_tag = f"`{designation}`" if designation else "this bearing"
            st.markdown(
                f"**Front end (float):** {arrangement.get('front', '?')} × {desig_tag}\n\n"
                f"**Back end (fixed):**  {arrangement.get('back',  '?')} × {desig_tag}\n\n"
                f"**Arrangement:** {arrangement.get('arrangement', '—')}\n\n"
                f"**Fixed end:** {arrangement.get('fixed_end', '—')}"
            )
            if arrangement.get("note"):
                st.caption(arrangement["note"])
            if arrangement.get("span_verdict"):
                st.caption(f"📏 {arrangement['span_verdict']}")

    st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
# 10.  STREAMLIT APP
# ═══════════════════════════════════════════════════════════════════════════════

def run_app():
    st.set_page_config(page_title="BearingBot", layout="wide")
    st.title("BearingBot — Bearing Selection Assistant")

    if not PINECONE_API_KEY:
        st.error("PINECONE_API_KEY not set — add to .env and restart.")
        st.stop()

    @st.cache_resource
    def _get_index():
        return get_pinecone_index()

    @st.cache_resource
    def _get_embed():
        return SentenceTransformer(EMBED_MODEL)

    pinecone_index = _get_index()
    embed_model    = _get_embed()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("📚 Knowledge Base")
        try:
            vec_count = pinecone_index.describe_index_stats().get("total_vector_count", 0)
            st.metric("Vectors in index", f"{vec_count:,}")
        except Exception as e:
            st.warning(f"Stats unavailable: {e}")

        sources = list_ingested_sources(pinecone_index)
        if sources:
            st.markdown("**Ingested PDFs**")
            for src in sources:
                ca, cb = st.columns([3, 1])
                ca.write(f"📄 `{src}`")
                if cb.button("🗑", key=f"del_{src}"):
                    with st.spinner(f"Deleting '{src}' …"):
                        delete_source(src, pinecone_index, embed_model)
                    st.cache_resource.clear()
                    st.rerun()
        else:
            st.warning("⚠️ No PDFs ingested yet.")

        st.divider()
        st.subheader("➕ Add PDF")
        uploaded       = st.file_uploader("Drop a bearing catalog PDF", type=["pdf"])
        force_reingest = st.checkbox("Force re-ingest", value=False)
        if uploaded and st.button("Ingest PDF", type="primary"):
            tmp_path = Path(f"E:/smart manufacturing/{uploaded.name}")
            tmp_path.write_bytes(uploaded.read())
            with st.spinner(f"Ingesting '{uploaded.name}' …"):
                n = ingest_pdf(str(tmp_path), pinecone_index, embed_model,
                               force=force_reingest)
            st.success(f"✅ {n} chunks ingested." if n > 0
                       else "Already ingested (tick Force re-ingest to update).")
            st.cache_resource.clear()
            st.rerun()

        st.divider()
        st.subheader("Quick starts")
        quick_starts = {
            "Pump shaft":      "Pump: 8000 N radial, 2 kN axial, 500 mm span, simply supported, 1450 rpm, 40000 h target.",
            "Gearbox shaft":   "Gearbox: 12000 N radial, 300 mm span, cantilever, 0.2 mm deflection, 3000 rpm, 20000 h.",
            "Electric motor":  "Motor: 5000 N radial, no axial, 1500 rpm, 25000 h, simply supported 400 mm, 0.3 mm deflection.",
            "Conveyor roller": "Conveyor: 15000 N radial, 1 kN axial, 600 mm span, simply supported, 960 rpm, 50000 h.",
        }
        for label, msg in quick_starts.items():
            if st.button(label):
                st.session_state.messages.append({"role": "user", "content": msg})
                st.rerun()

        st.divider()
        st.caption(
            f"Model: {OLLAMA_MODEL}  ·  Top-K: {TOP_K}\n\n"
            f"RAG chars: {RAG_CHUNK_CHARS}  ·  History: {HISTORY_TURNS} turns"
        )
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    # ── Chat history ──────────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        if msg["role"] == "system":
            continue
        if msg["role"] == "user" and msg["content"].startswith("[SYSTEM:"):
            continue
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Chat input ────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask about your bearing application …"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Retrieve using only current prompt — fast and focused
        retrieved   = retrieve(prompt, pinecone_index, embed_model, TOP_K)
        rag_context = _truncate_rag("\n\n---\n".join(retrieved))

        system_prompt = build_system_prompt(rag_context)
        conv_history  = _trim_history(
            [m for m in st.session_state.messages
             if m["role"] in ("user", "assistant")],
            HISTORY_TURNS,
        )
        ollama_msgs = [{"role": "system", "content": system_prompt}] + conv_history

        with st.chat_message("assistant"):
            placeholder = st.empty()
            reply       = chat_with_ollama(ollama_msgs, placeholder=placeholder)
            params      = extract_calc(reply)

            if params:
                try:
                    with st.spinner("Calculating …"):
                        result = run_calculations(**params)

                    # Second targeted retrieval — confirm designation & C in catalog
                    d_min  = result["shaft"]["d_min_mm"]
                    desig  = result.get("designation", "")
                    calc_q = (f"{desig} bore {d_min:.0f}mm C kN dynamic load "
                              "rating designation catalog")
                    retrieved2   = retrieve(calc_q, pinecone_index, embed_model, TOP_K)
                    rag_context2 = _truncate_rag("\n\n---\n".join(retrieved2))
                    system2      = build_system_prompt(rag_context2)

                    # Continue conversation — no duplicated history
                    ollama_msgs2 = (
                        [{"role": "system", "content": system2}]
                        + conv_history
                        + [
                            {"role": "assistant", "content": reply},
                            {"role": "user",
                             "content": f"[SYSTEM: {json.dumps(result)}]"},
                        ]
                    )

                    placeholder2 = st.empty()
                    reply        = chat_with_ollama(ollama_msgs2, placeholder=placeholder2)

                    # Show clean result cards
                    render_result_cards(result)

                except ValueError as exc:
                    st.error(f"**Missing catalog data:** {exc}")

        st.session_state.messages.append({"role": "assistant", "content": reply})


# ═══════════════════════════════════════════════════════════════════════════════
# 11.  CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BearingBot")
    parser.add_argument("--ingest",       metavar="PDF_PATH")
    parser.add_argument("--force",        action="store_true")
    parser.add_argument("--delete",       metavar="SOURCE_NAME")
    parser.add_argument("--list-sources", action="store_true")
    args, _ = parser.parse_known_args()

    if args.ingest or args.delete or args.list_sources:
        idx = get_pinecone_index()
        em  = SentenceTransformer(EMBED_MODEL)
        if args.list_sources:
            srcs = list_ingested_sources(idx)
            print("\n".join(f"  {s}" for s in srcs) if srcs else "No sources.")
        elif args.ingest:
            ingest_pdf(args.ingest, idx, em, force=args.force)
        elif args.delete:
            delete_source(args.delete, idx, em)
    else:
        run_app()