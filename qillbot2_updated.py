# fixed_qillbot.py
# Paste this entire file and run with: streamlit run fixed_qillbot.py

import os
import tempfile
import pickle
import urllib.request
from collections import Counter
from difflib import SequenceMatcher

import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords, wordnet
from textblob import TextBlob
import language_tool_python
from symspellpy.symspellpy import SymSpell, Verbosity

# Optional imports for downloads
from docx import Document
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

# Transformers summarizer (optional)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


# ---------------------------
# NLTK downloads (run once)
# ---------------------------
nltk.download('stopwords')
nltk.download('wordnet')

STOPWORDS = set(stopwords.words("english"))

# A reduced COMMON_WORDS placeholder — keep yours if you want the big list
COMMON_WORDS = {
    "the","be","to","of","and","a","in","that","have","i","it","for","not","on",
    "with","he","as","you","do","at","this","but","his","by","from","they","we","does","don't","can't"
}
# (You can merge your large name list into COMMON_WORDS or maintain SAFE_NAMES file)

# ---------------------------
# APP CONFIG
# ---------------------------
st.set_page_config(page_title="Auto-correct Tool updated 🧠", page_icon="✨", layout="wide")

# ---------------------------
# Helper: load names file
# ---------------------------
def load_name_list(path="human_names.txt"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            names = {line.strip().lower() for line in f if line.strip()}
        return names
    except Exception:
        return set()

SAFE_NAMES = load_name_list()

# ---------------------------
# Safety check
# ---------------------------
def is_safe_word(word):
    lw = word.lower()
    if lw in STOPWORDS:
        return True
    if wordnet.synsets(lw):
        return True
    if lw in COMMON_WORDS:
        return True
    if lw in SAFE_NAMES:
        return True
    return False

# ---------------------------
# Load LanguageTool (cached)
# ---------------------------
@st.cache_resource
def load_tool():
    return language_tool_python.LanguageTool('en-US')

tool = load_tool()

# ---------------------------
# Load SymSpell (cached)
# ---------------------------
@st.cache_resource
def load_symspell():
    sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    dict_path = os.path.join(tempfile.gettempdir(), "frequency_dictionary_en_82_765.txt")
    if not os.path.exists(dict_path):
        url = "https://raw.githubusercontent.com/wolfgarbe/SymSpell/master/SymSpell/frequency_dictionary_en_82_765.txt"
        urllib.request.urlretrieve(url, dict_path)
    sym_spell.load_dictionary(dict_path, 0, 1)
    return sym_spell

sym_spell = load_symspell()

# ---------------------------
# Load user corrections dataset (cached)
# ---------------------------
DATASET_PATH = "final_corrections_50k.csv"
if not os.path.exists(DATASET_PATH):
    pd.DataFrame(columns=["wrong", "correct"]).to_csv(DATASET_PATH, index=False)

@st.cache_data
def load_dataset():
    df = pd.read_csv(DATASET_PATH)
    # Ensure columns
    if len(df.columns) < 2:
        df.columns = ["wrong", "correct"]
    else:
        df.columns = [c.strip().lower() for c in df.columns]
        df.rename(columns={"wrong ": "wrong", "correct ": "correct"}, inplace=True)
    # Clean
    df["wrong"] = df["wrong"].astype(str).str.strip().str.lower()
    df["correct"] = df["correct"].astype(str).str.strip().str.lower()
    df = df[(df["wrong"] != "nan") & (df["correct"] != "nan")]
    df["wrong"] = df["wrong"].str.replace(r"[^a-zA-Z]", "", regex=True)
    df["correct"] = df["correct"].str.replace(r"[^a-zA-Z]", "", regex=True)
    df = df.drop_duplicates(subset=["wrong"])
    return dict(zip(df["wrong"], df["correct"]))

correction_dict = load_dataset()

# ---------------------------
# Load trained model (optional)
# ---------------------------
@st.cache_resource
def load_trained_model():
    try:
        with open("autocorrect_model.pkl", "rb") as f:
            model = pickle.load(f)
        vocab = model.get("vocab", [])
        correction_dict_local = model.get("correction_dict", {})
        # st.info(f"📘 Loaded trained model | Vocab: {len(vocab)} words | Corrections: {len(correction_dict_local)}")
        return vocab, correction_dict_local
    except Exception as e:
        # Not fatal; continue without
        # st.warning(f"⚠️ Error loading model: {e}")
        return [], {}

trained_vocab, trained_corrections = load_trained_model()

# ---------------------------
# N-gram model (tiny example)
# ---------------------------
@st.cache_resource
def load_ngram_model():
    corpus = """the cat is on the mat the cat is cute the dog is on the road
                he goes to school she goes to market this is an animal"""
    words = corpus.lower().split()
    bigrams = list(zip(words[:-1], words[1:]))
    return Counter(bigrams)

ngram_model = load_ngram_model()

def ngram_score(prev_word, candidate):
    return ngram_model.get((prev_word.lower(), candidate.lower()), 0)

# ---------------------------
# Correction helpers
# ---------------------------
def correct_with_trained(word):
    if not trained_vocab:
        return word
    best_match = word
    highest = 0
    for v in trained_vocab:
        score = SequenceMatcher(None, word.lower(), v).ratio()
        if score > highest and score > 0.75:
            highest = score
            best_match = v
    return best_match

# ---------------------------
# Core: full_correct (preserve formatting)
# ---------------------------
def full_correct(text):
    """
    Correct words and run grammar corrections while preserving newlines/spaces.
    Approach:
      - Tokenize on whitespace for word-level correction but keep original text string `text`.
      - Build a corrected token list for words, and reconstruct a joined string using original whitespace places.
      - Finally use LanguageTool matches to replace only the error spans on the original text (replacements applied in reverse).
    """
    # If input empty
    if not text:
        return text

    # Split by whitespace but keep original separators to rebuild
    import re
    # Produce a list of tokens and separators: tokens are non-whitespace, seps are whitespace
    parts = re.split(r'(\s+)', text)
    # parts example: ['Hello,', ' ', 'world', '\n', 'How', ' ', 'are', ...]

    corrected_parts = []
    for part in parts:
        if part.strip() == "":  # whitespace
            corrected_parts.append(part)
            continue
        # For tokens, try corrections while preserving punctuation
        # separate leading/trailing punctuation
        m = re.match(r'^([^A-Za-z0-9]*)([A-Za-z0-9\'-]+)([^A-Za-z0-9]*)$', part)
        if not m:
            # fallback: no alpha token inside (e.g., punctuation-only), keep as is
            corrected_parts.append(part)
            continue
        lead, core, trail = m.groups()
        lw = core.lower()
        # skip safe words
        if is_safe_word(lw):
            corrected_core = core
        elif lw in correction_dict:
            corrected_core = correction_dict[lw]
        elif lw in trained_corrections:
            corrected_core = trained_corrections[lw]
        else:
            # symspell suggestions
            suggestions = sym_spell.lookup(lw, Verbosity.CLOSEST, max_edit_distance=2)
            if suggestions:
                best = suggestions[0].term
                # ngram rerank using previous corrected token if available
                # attempt to find previous alpha token
                prev_alpha = None
                for cp in reversed(corrected_parts):
                    if cp.strip() and re.search(r'[A-Za-z0-9]', cp):
                        # extract core of previous
                        mm = re.match(r'^([^A-Za-z0-9]*)([A-Za-z0-9\'-]+)([^A-Za-z0-9]*)$', cp)
                        if mm:
                            prev_alpha = mm.group(2)
                            break
                if prev_alpha:
                    ranked = sorted(suggestions, key=lambda s: -ngram_score(prev_alpha, s.term))
                    if ranked and ngram_score(prev_alpha, ranked[0].term) > 0:
                        best = ranked[0].term
                corrected_core = best
            else:
                # TextBlob fallback
                try:
                    blob_word = TextBlob(lw).correct()
                    corrected_core = str(blob_word)
                except Exception:
                    corrected_core = core
        # preserve capitalization: if original core was title-case or upper-case
        if core.isupper():
            corrected_core = corrected_core.upper()
        elif core[0].isupper():
            corrected_core = corrected_core.capitalize()
        corrected_parts.append(f"{lead}{corrected_core}{trail}")

    # Rebuild a corrected string (word-level corrections applied), whitespace preserved
    corrected_joined = "".join(corrected_parts)

    # Now apply LanguageTool corrections but on the original-like corrected_joined while preserving newlines.
    # Use tool.check on corrected_joined so offsets match this string.
    try:
        matches = tool.check(corrected_joined)
    except Exception:
        # If tool fails, return corrected_joined
        return corrected_joined

    fixed = corrected_joined
    # Apply replacements in reverse order to keep offsets valid
    for m in reversed(matches):
        # Some matches may not have replacements (e.g., style suggestions); skip if none
        if not m.replacements:
            continue
        replacement = m.replacements[0]
        start = m.offset
        end = m.offset + m.errorLength
        fixed = fixed[:start] + replacement + fixed[end:]

    return fixed


# ---------------------------
# Optional: summarizer loader (if you have model)
# ---------------------------
@st.cache_resource
def load_summarizer(model_path="pegasus-large"):
    if not os.path.exists(model_path):
        # Not fatal — return None
        return None
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    return pipeline("summarization", model=model, tokenizer=tokenizer)

summarizer = load_summarizer()
print("SUMMARIZER LOADED =", summarizer is not None)



def smart_clean(text):
    # Clean paragraphs but DO NOT remove breaks
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    return paragraphs


def chunk_text(text, max_tokens=900):
    """
    Splits long text into proper chunks based on tokenizer.
    Pegasus tokenizer is strict, so this must be perfect.
    """
    tokenizer = summarizer.tokenizer
    paragraphs = smart_clean(text)

    chunks = []
    current = ""

    for para in paragraphs:
        test = (current + " " + para).strip()
        tok_len = len(tokenizer.encode(test))

        if tok_len > max_tokens:
            if current:
                chunks.append(current.strip())
            current = para
        else:
            current = test

    if current:
        chunks.append(current.strip())

    return chunks


def summarize_chunk(chunk):
    tokenizer = summarizer.tokenizer
    tokens = tokenizer.encode(chunk)
    length = len(tokens)

    # ---- PERFECT LONG SUMMARY SETTINGS ----
    min_len = max(150, int(length * 0.35))   # minimum 35%
    max_len = min(1024, int(length * 0.70))  # maximum 70%

    out = summarizer(
        chunk,
        max_length=max_len,
        min_length=min_len,
        no_repeat_ngram_size=3,
        early_stopping=False,
        do_sample=False
    )
    return out[0]["summary_text"]


def final_summary(text):
    chunks = chunk_text(text)

    # First summarize each chunk
    partial_summaries = []
    for ch in chunks:
        partial_summaries.append(summarize_chunk(ch))

    merged = " ".join(partial_summaries)

    # Final summary of summaries
    final = summarize_chunk(merged)
    return final


# ---------------------------
# CSS + UI
# ---------------------------
st.markdown("""
    <style>
    
    .title-text {
        font-size: 28px;
        font-weight: bold;
        text-align: center;
        color: #2c3e50;
    }
    .sub-head {
        text-align: center;
        font-size: 16px;
        color: #555;
    }
    textarea {
        border-radius: 10px !important;
        font-size: 16px !important;
        width: 100% !important;
        min-height: 250px !important;
    }
    .output-box {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #dcdcdc;
        font-size: 16px;
        height: auto !important;
        min-height: 120px;
        max-height: none !important;
        overflow: visible !important;
    }
    .highlight {
        text-decoration: underline wavy green;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Tools & Modes")
# mode = st.sidebar.selectbox("Choose Mode", ["Standard", "Formal", "Simple", "Creative"])
dark_mode = st.sidebar.checkbox("🌙 Dark Mode")
if dark_mode:
    st.markdown("""
    <style>

    /* GLOBAL BACKGROUND */
    html, body, .stApp {
        background-color: #0d0d0d !important;
        color: #ffffff !important;
    }

    /* MAIN CONTAINER BACKGROUND */
    .main-container {
        background-color: #1a1a1a !important;
        color: white !important;
        border: 1px solid #333 !important;
    }

    /* SIDEBAR */
    section[data-testid="stSidebar"] {
        background-color: #000000 !important;
        color: white !important;
    }
    section[data-testid="stSidebar"] * {
        color: white !important;
    }

    /* TITLES AND TEXT */
    h1, h2, h3, h4, h5, h6, label, p, span {
        color: #ffffff !important;
    }

    /* FILE UPLOADER AREA */
    

    .upload-small > button {
        width: 180px !important;        /* button width small */
        height: 38px !important;        /* height small */
        padding: 5px 10px !important;   /* small padding */
        font-size: 14px !important;     /* small text */
        margin-top: 50px !important;    /* move button downward */
        border-radius: 8px !important;  /* small rounded corners */
    }


    /* TEXTAREA */
    textarea, .stTextArea textarea {
        background-color: #1c1c1c !important;
        color: #fff !important;
        border: 1px solid #444 !important;
    }

    /* INPUT TEXT BOX (single line inputs) */
    input {
        background-color: #1c1c1c !important;
        color: #fff !important;
        border: 1px solid #444 !important;
    }

    /* OUTPUT BOX */
    .output-box {
        background-color: #1c1c1c !important;
        color: #ffffff !important;
        border: 1px solid #444 !important;
    }

    /* SUCCESS / INFO / WARNING BOXES */
    .element-container div[data-testid="stNotification"],
    .stAlert, div[data-testid="stInfo"], .stSuccess {
        background-color: #111 !important;
        color: #fff !important;
        border-left: 5px solid #2ecc71 !important;
    }

    /* BUTTONS */
    button, .stButton>button {
        background-color: #000 !important;
        color: #2ecc71 !important;
        border: 2px solid #2ecc71 !important;
        border-radius: 25px !important;
    }
    button:hover, .stButton>button:hover {
        background-color: #2ecc71 !important;
        color: #000000 !important;
    }
    /* TITLE (main heading) */
.title-text {
    color: #39ff14 !important;   /* neon green */
    font-weight: 800 !important;
    text-shadow: 0px 0px 6px #39ff14 !important;
}

/* SUBHEADING (small text under title) */
.sub-head {
    color: #eaeaea !important;
    font-weight: 500 !important;
}
textarea, .stTextArea textarea {
    caret-color: white !important;   /* bright green cursor */
}
                

[data-testid="stFileUploader"] > div:first-child {
    background-color: #1a1a1a !important;
    border: 1px solid #444 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] section {
    background-color: #1a1a1a !important;
    border: none !important;
}

[data-testid="stFileUploader"] section div {
    background-color: #1a1a1a !important;
    color: white !important;
}

[data-testid="stFileUploader"] label {
    color: white !important;
}


    </style>
    """, unsafe_allow_html=True)


tool_option = st.sidebar.radio("Choose Action", ["Correct Text", "Summarize"])
summary_length = None
# if tool_option == "Summarize":
#     summary_length = st.sidebar.selectbox("Summary Length", ["Short", "Medium", "Long"])
# MODE CHANGE RESET LOGIC
if "last_tool" not in st.session_state:
    st.session_state["last_tool"] = tool_option

# If user switches mode → clean everything
if st.session_state["last_tool"] != tool_option:
    st.session_state["corr_output"] = ""
    st.session_state["corr_file_text"] = ""
    st.session_state["corr_file_mode"] = False
    st.session_state["manual_input"] = ""
    st.session_state["last_tool"] = tool_option


# Title area
st.markdown('<div class="main-container">', unsafe_allow_html=True)
st.markdown('<div class="title-text">🧠 Auto-correct Tool</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-head">Spell Correction • Summarizing</div>', unsafe_allow_html=True)
st.markdown("""
<style>
/* Title block spacing */
.title-text {
    margin-bottom: 0px !important;   /* title ke just niche thoda space */
}

/* Subtitle ke neeche big gap */
.sub-head {
    margin-bottom: 40px !important;  /* yaha se large space मिलेगा */
}
</style>
""", unsafe_allow_html=True)


# Main layout: two columns
left, right = st.columns([1, 1])

# Session state for file mode / output
if "corr_file_mode" not in st.session_state:
    st.session_state["corr_file_mode"] = False
if "corr_file_text" not in st.session_state:
    st.session_state["corr_file_text"] = ""
if "corr_output" not in st.session_state:
    st.session_state["corr_output"] = ""

with left:
    # Upload or paste
    # SMALL UPLOAD BUTTON WRAPPER
    st.markdown('<div class="upload-small">', unsafe_allow_html=True)
    upload_btn = st.button("📂 Upload document", use_container_width=False)
    st.markdown('</div>', unsafe_allow_html=True)

    if upload_btn:
        st.session_state["corr_file_mode"] = True

    if st.session_state["corr_file_mode"]:

        # Upload box
        uploaded = st.file_uploader("Upload .txt file", type=["txt"])

        # REMOVE FILE → CLEAR EVERYTHING
        if uploaded is None:
            st.session_state["corr_file_text"] = ""
            st.session_state["corr_output"] = ""
            user_text = ""
        else:
            # FILE UPLOADED
            text = uploaded.read().decode("utf-8")
            st.session_state["corr_file_text"] = text
            st.success("File Uploaded Successfully!")
            user_text = st.session_state["corr_file_text"]
            #uploaded = st.file_uploader("Upload .txt file", type=["txt"])



        # TEXTAREA (always show current stored text)
        user_text = st.text_area(
            "Uploaded file content",
            value=st.session_state["corr_file_text"],
            height=250
        )

    else:
        user_text = st.text_area(
            "Paste or type text here…",
            height=250,
            key="manual_input"
        )

    # Run button
    run_correct = st.button("✨ Correct Text", use_container_width=True)
    if run_correct:
        if not user_text.strip():
            st.warning("Please enter some text!")
        else:
            with st.spinner("Correcting…"):
                if tool_option == "Correct Text":
                    corrected_result = full_correct(user_text)
                elif tool_option == "Summarize":

                    if summarizer is None:
                        st.error("Summarizer model not available.")
                        corrected_result = ""

                    else:
                    # ---- SUMMARIZE (Dynamic length) ----
                        words = user_text.split()
                        input_len = len(words)

                        if summary_length == "Short":
                            max_len = int(input_len * 0.12)
                            min_len = int(input_len * 0.06)
                        elif summary_length == "Medium":
                            max_len = int(input_len * 0.20)
                            min_len = int(input_len * 0.10)
                        else:  # Long
                            max_len = int(input_len * 0.35)
                            min_len = int(input_len * 0.18)

                        min_len = max(20, min_len)
                        max_len = min(400, max_len)

                        result = summarizer(
                            user_text,
                            max_length=max_len,
                            min_length=min_len,
                            do_sample=False
                        )
                    corrected_result = result[0]["summary_text"]

                st.session_state["corr_output"] = corrected_result




with right:
    st.markdown("### ✅ Corrected Output")
    if st.session_state.get("corr_output", ""):
        corrected_text = st.session_state["corr_output"]
        # Display preserving whitespace and newlines exactly
        st.markdown(
            f"""
            <div class="output-box">
                <pre style="white-space: pre-wrap; font-size:15px; margin:0;">{corrected_text}</pre>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### 📥 Download Options")

        # TXT download
        st.download_button(
            label="📄 Download as TXT",
            data=corrected_text,
            file_name="corrected_output.txt",
            mime="text/plain",
            use_container_width=True,
            key="txt_download"
        )

        # DOCX download
        def create_docx(text_to_save):
            doc = Document()
            for line in text_to_save.splitlines():
                doc.add_paragraph(line)
            file_path = "corrected_output.docx"
            doc.save(file_path)
            return file_path

        docx_path = create_docx(corrected_text)
        with open(docx_path, "rb") as f:
            st.download_button(
                label="📘 Download as DOCX",
                data=f,
                file_name="corrected_output.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
                key="docx_download"
            )

        # PDF download
        def create_pdf(text_to_save):
            pdf_path = "corrected_output.pdf"
            c = canvas.Canvas(pdf_path, pagesize=letter)
            textobj = c.beginText(40, 750)
            textobj.setFont("Helvetica", 12)
            lines = text_to_save.split("\n")
            # ensure we paginate if many lines
            y = 750
            for line in lines:
                if y < 40:
                    c.drawText(textobj)
                    c.showPage()
                    textobj = c.beginText(40, 750)
                    textobj.setFont("Helvetica", 12)
                    y = 750
                textobj.textLine(line)
                y -= 14
            c.drawText(textobj)
            c.save()
            return pdf_path

        pdf_path = create_pdf(corrected_text)
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="📕 Download as PDF",
                data=f,
                file_name="corrected_output.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="pdf_download"
            )

    else:
        st.markdown('<div class="output-box" style="color:#777; padding:15px;">Output will appear here…</div>', unsafe_allow_html=True)

# Footer / close main container div if you want
# st.markdown("</div>", unsafe_allow_html=True)


