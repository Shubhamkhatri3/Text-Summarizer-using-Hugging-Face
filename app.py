# ================================
# 📌 IMPORTS
# ================================

from fastapi import FastAPI, Request, UploadFile, File
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch
import re
import PyPDF2
import io

from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

# ================================
# 📌 APP INIT
# ================================

app = FastAPI(title="AI Summarizer Pro", version="7.0")

# ================================
# 📌 MODEL
# ================================

# 📌 Switched to your own fine-tuned T5-base checkpoint, trained on a
# 10,000-example dataset and hosted in a separate HF Model repo (not
# inside the Space itself — Spaces have a 1GB storage cap, Model repos
# don't). This replaces the pretrained Pegasus/BART checkpoints used
# earlier today for testing/comparison purposes.
MODEL_NAME = "shubhamsaini21/text-summarizer-t5"
# 📌 The uploaded files (config.json, model.safetensors, etc.) live in a
# "saved_summary_model" subfolder inside the repo, not at its root — the
# repo's file browser URL confirms this (.../tree/main/saved_summary_model).
# from_pretrained() looks at the repo ROOT by default, which is why it
# couldn't find config.json and threw "Unrecognized model". subfolder=
# tells it to look one level deeper instead.
MODEL_SUBFOLDER = "saved_summary_model"

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, subfolder=MODEL_SUBFOLDER)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, subfolder=MODEL_SUBFOLDER)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ================================
# 📌 TEMPLATE
# ================================

templates = Jinja2Templates(directory="templates")

# ================================
# 📌 REQUEST SCHEMA
# ================================

class DialogueInput(BaseModel):
    dialogue: str
    mode: str = "detailed"  # short / detailed / bullets

# ================================
# 📌 CLEAN
# ================================

def clean_data(text):
    return re.sub(r"\s+", " ", text).strip()

def clean_summary(text):
    """
    Safety net for a failure mode where the model, pushed to a longer
    min_length than the input really supports, invents a trailing
    URL-like fragment (e.g. '..org.uk/Some-Made-Up-Path.') that wasn't in
    the source text at all. Strips just that fragment, keeping the real
    word/sentence before it intact.

    Also handles Pegasus's `<n>` token: Pegasus was trained to emit `<n>`
    as an internal newline marker between summary sentences, and
    skip_special_tokens=True doesn't strip it because it isn't registered
    as a special token in this checkpoint's tokenizer config. Convert it
    to a real newline so it renders correctly instead of leaking into
    the output as literal text.
    """
    text = text.replace("<n>", "\n")
    text = re.sub(r"\.{1,2}(?:[\w-]*\.)?(?:com|org|net|gov|edu|co|uk|io)(?:\.\w+)?/[\w\-/]*\.?", ".", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([.,])", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()

# ================================
# 📌 MODE PROMPT
# ================================

def build_prompt(text, mode):
    # 📌 Checked the actual training CSVs (samsum-train/test/validation).
    # This is the SAMSum dataset — the `dialogue` column is fed to the
    # model directly with NO prefix at all (unlike the original repo's
    # T5 checkpoint, which did expect "summarize: "-style prefixes).
    # Adding a prefix here would put the model in a format it never saw
    # during training. Mode still isn't controlled via the prompt text —
    # see the length scaling in summarize_text() instead.
    return text

# ================================
# 📌 CORE SUMMARIZER
# ================================

def summarize_text(text, mode="detailed"):

    prompt = build_prompt(text, mode)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 📌 Mode now controls length directly via generation params, since this
    # model doesn't respond to text-prefix instructions like the old one did.
    input_len = inputs["input_ids"].shape[1]

    # 📌 Raising max_length alone didn't fix truncated summaries — the model
    # was stopping itself early via early_stopping once min_length was
    # satisfied and it found an end-of-sentence token, regardless of how
    # much max_length room was left. The real fix is scaling min_length
    # up with input size, so it's FORCED to keep generating past the
    # opening sentences and actually cover the back half of longer text.
    if mode == "short":
        dynamic_min = 10
        dynamic_max = max(40, int(input_len * 0.25))
    elif mode == "bullets":
        dynamic_min = max(20, int(input_len * 0.20))
        dynamic_max = max(100, int(input_len * 0.45))
    else:  # detailed
        # 📌 0.30 pushed min_length just past how much real content this
        # kind of paragraph actually has, causing an invented trailing
        # URL fragment. 0.24 is a slightly safer margin; clean_summary()
        # below is the backstop if it still overshoots occasionally.
        dynamic_min = max(30, int(input_len * 0.24))
        dynamic_max = max(130, int(input_len * 0.60))

    # Keep a sane ceiling so it never runs away on very large inputs/chunks
    dynamic_max = min(dynamic_max, 300)
    dynamic_min = min(dynamic_min, dynamic_max - 15)

    outputs = model.generate(
        inputs["input_ids"],
        max_length=dynamic_max,
        min_length=dynamic_min,
        # 📌 Reset to a plain beam-search baseline for the new fine-tuned
        # model. The sampling + encoder_repetition_penalty combo was
        # specifically tuned to fix Pegasus's tendency to copy source
        # sentences verbatim — that's a trait of THAT checkpoint's
        # pretraining, not a universal fix. Your own model was fine-tuned
        # on your own data and may not have the same behavior at all, so
        # starting from a clean, standard baseline avoids carrying over
        # settings tuned for a different model's specific quirks. Test
        # first, then we tune based on what THIS model actually does.
        num_beams=4,
        length_penalty=1.0,
        no_repeat_ngram_size=3,
        early_stopping=True,
    )

    return clean_summary(tokenizer.decode(outputs[0], skip_special_tokens=True))

# ================================
# 📌 Token Based CHUNKING
# ================================

def split_text(text, chunk_size=450, overlap=50):
    """
    Split long text into token-based chunks.

    chunk_size:
        Maximum number of tokens in each chunk.
        We use 450 instead of 512 to leave some room
        for special tokens.

    overlap:
        Number of tokens repeated between consecutive chunks.
        This helps preserve context when a sentence/topic
        crosses a chunk boundary.
    """

    # Tokenize the complete text WITHOUT truncating
    token_ids = tokenizer(
        text,
        truncation=False,
        add_special_tokens=False
    )["input_ids"]

    chunks = []

    start = 0

    while start < len(token_ids):

        # Take one chunk
        end = start + chunk_size
        chunk_ids = token_ids[start:end]

        # Convert tokens back to text
        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True
        )

        chunks.append(chunk_text)

        # Move forward, keeping some overlap
        start = end - overlap

    return chunks

# ================================
# 📌 LARGE TEXT SUMMARIZATION
# ================================

def summarize_large_text(text, mode):

    chunks = split_text(text)
    summaries = []

    for chunk in chunks:
        summaries.append(summarize_text(chunk, mode))

    # 📌 A single chunk needs no combining. A small number of chunks
    # (typical for a multi-paragraph article) are joined directly instead
    # of being re-summarized: this model was fine-tuned on SAMSum, where
    # target summaries are almost always ONE short, single-topic
    # sentence. Running the already-summarized chunks through the model
    # again was collapsing multiple distinct topics down to just the
    # most prominent one — undoing the coverage the chunking step had
    # just achieved. Joining avoids that extra lossy pass.
    # For genuinely large documents (many chunks, e.g. a 90-page report),
    # a flat join of dozens of chunk summaries wouldn't be a "summary"
    # anymore, so those still get one further compression pass.
    if len(summaries) == 1:
        return summaries[0]

    if len(summaries) <= 4:
        return clean_summary(" ".join(summaries))

    combined = " ".join(summaries)
    return summarize_text(combined, mode)

# ================================
# 📌 PDF EXTRACTION
# ================================

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""

    for page in pdf_reader.pages:
        text += page.extract_text() or ""

    return text

# ================================
# 📌 QUALITY CHECK (rejects resumes/tables/forms)
# ================================

def is_summarizable(text):
    """
    Structured documents like resumes, tables and forms extract as short,
    disconnected lines rather than continuous prose. Feeding that into the
    model is what caused it to hallucinate (e.g. inventing conferences,
    organizations, or job titles that were never actually stated).

    The word-count/sentence-count check alone isn't enough: resume bullet
    points are often full, well-punctuated sentences, so they pass a
    generic prose check while still being fundamentally a resume (a
    person's name, disconnected project/skill entries, no real narrative
    connecting them). So this also checks for resume-specific signals:
    section headers (SKILLS, EDUCATION, etc.) and contact-info patterns
    (email, phone). Either signal on its own is a strong enough indicator
    to reject, regardless of how "prose-like" individual lines look.
    """
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return False

    avg_words_per_line = sum(len(l.split()) for l in lines) / len(lines)
    sentence_count = len(re.findall(r'[.!?]', text))

    if avg_words_per_line < 6 or sentence_count < 3:
        return False

    resume_headers = [
        "skills", "education", "experience", "projects", "personal projects",
        "achievements", "certifications", "objective", "summary",
        "work experience", "technical skills", "contact"
    ]
    header_hits = sum(
        1 for l in lines
        if l.strip().lower().rstrip(":") in resume_headers
    )

    has_email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text) is not None
    has_phone = re.search(r"(\+?\d[\d\-\s]{8,}\d)", text) is not None

    if header_hits >= 2 or (header_hits >= 1 and (has_email or has_phone)):
        return False

    return True

# ================================
# 📌 TEXT API
# ================================

@app.post("/summarize/")
async def summarize(data: DialogueInput):
    # 📌 Now routes through summarize_large_text() instead of calling
    # summarize_text() directly. Previously only the PDF endpoint got
    # chunking/map-reduce treatment, so pasted text of the same length
    # as a PDF's content behaved differently (worse coverage) for no
    # good reason. Short input still hits the single-chunk shortcut in
    # summarize_large_text(), so this doesn't change dialogue behavior.
    return {
        "summary": summarize_large_text(data.dialogue, data.mode)
    }

# ================================
# 📌 PDF API
# ================================

@app.post("/summarize-pdf/")
async def summarize_pdf(file: UploadFile = File(...), mode: str = "detailed"):

    contents = await file.read()
    pdf_file = io.BytesIO(contents)

    text = extract_text_from_pdf(pdf_file)

    if not text.strip():
        return {"error": "No text found in PDF"}

    if not is_summarizable(text):
        return {"error": "This PDF looks like a resume, table, or form rather than continuous text, so a reliable summary can't be generated from it. Try a document with full paragraphs (e.g. an article or report)."}

    summary = summarize_large_text(text, mode)

    return {"summary": summary}

# ================================
# 📌 HOME
# ================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request}
    )

# ================================
# 📌 RUN
# ================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000)