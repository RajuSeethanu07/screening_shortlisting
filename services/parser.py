import pdfplumber
import fitz  # PyMuPDF
import io
import re
import json
from datetime import datetime
from services.llm_service import call_llm

# -----------------------------
# SAFE JSON PARSER
# -----------------------------
def safe_json_parse(text):
    try:
        clean_text = re.sub(r'```json\n?|```', '', text).strip()
        return json.loads(clean_text)
    except Exception as e:
        print(f"❌ JSON Parse Error: {e}")
        return {"error": "Invalid JSON", "raw": text}

# -----------------------------
# DATE CALCULATION LOGIC (Fixes the "0" years bug)
# -----------------------------
def parse_date_string(date_str):
    """Parses common resume date formats into datetime objects."""
    if not date_str:
        return None
    
    # Handle "Present" or "Current"
    if any(keyword in date_str.lower() for keyword in ["present", "current", "now"]):
        return datetime.now()

    # Clean the string (e.g., "Aug-2021" -> "Aug 2021")
    date_str = re.sub(r"[-/]", " ", date_str).strip()
    
    formats = ["%b %Y", "%B %Y", "%m %Y", "%Y"]
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None

def calculate_total_experience_years(experience_list):
    """Iterates through jobs and calculates total years."""
    if not experience_list or not isinstance(experience_list, list):
        return 0
    
    total_days = 0
    for job in experience_list:
        start = parse_date_string(job.get("start_date"))
        end = parse_date_string(job.get("end_date")) or datetime.now()
        
        if start and end:
            total_days += (end - start).days
    
    # Return rounded years (e.g., 6.7)
    return round(total_days / 365.25, 1)

# -----------------------------
# PDF EXTRACTION
# -----------------------------
async def extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    if not filename.lower().endswith(".pdf"):
        return ""

    text, extracted_pages, total_pages = extract_with_pdfplumber(file_bytes)

    if should_fallback(text, extracted_pages, total_pages):
        text2 = extract_with_pymupdf(file_bytes)
        if len(text2.strip()) > len(text.strip()):
            text = text2

    return normalize_text(text)

def extract_with_pdfplumber(file_bytes):
    text_parts, extracted_pages = [], 0
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            total_pages = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
                    extracted_pages += 1
        return "\n".join(text_parts), extracted_pages, total_pages
    except Exception:
        return "", 0, 0

def extract_with_pymupdf(file_bytes):
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        return "\n".join([page.get_text() for page in doc])
    except Exception:
        return ""

def normalize_text(text: str) -> str:
    if not text: return ""
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def should_fallback(text: str, extracted_pages: int, total_pages: int) -> bool:
    if not text.strip() or len(text.strip()) < 300: return True
    if total_pages > 0 and (extracted_pages / total_pages) < 0.5: return True
    return False

# -----------------------------
# ASYNC LLM WRAPPERS
# -----------------------------
async def parse_jd(text: str):
    from core.prompts import JD_PROMPT
    if not text: return {"error": "Empty text"}
    prompt = JD_PROMPT.replace("{text}", text)
    response = await call_llm(prompt)
    return safe_json_parse(response)

async def parse_resume(text: str):
    from core.prompts import RESUME_PROMPT
    if not text: return {"error": "Empty text"}
    
    prompt = RESUME_PROMPT.replace("{text}", text)
    response = await call_llm(prompt)
    data = safe_json_parse(response)

    # --- THE BUG FIX ---
    # Manually calculate total years if experience list exists
    if isinstance(data, dict) and "experience" in data:
        data["total_years_experience"] = calculate_total_experience_years(data["experience"])
    
    return data

async def extract_skills_from_text(raw_text: str):
    from core.prompts import SKILL_EXTRACTION_PROMPT
    if not raw_text: return []
    prompt = SKILL_EXTRACTION_PROMPT.replace("{text}", raw_text)
    response = await call_llm(prompt)
    data = safe_json_parse(response)
    if isinstance(data, list):
        return list(set([str(s).strip() for s in data if s]))
    return data.get("skills", []) if isinstance(data, dict) else []