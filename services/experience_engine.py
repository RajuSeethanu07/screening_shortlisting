import re
import asyncio
from datetime import datetime
from services.llm_service import classify_job_type

# -----------------------------
# SAFE FLOAT PARSER
# -----------------------------
def safe_float(value):
    """Converts strings like '5+ years' or '8.5' into float safely."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (ValueError, TypeError):
        match = re.search(r"\d+(\.\d+)?", str(value))
        return float(match.group()) if match else 0.0

# -----------------------------
# DATE PARSING
# -----------------------------
def parse_date(date_str):
    """Parses various date formats into datetime objects with fallback support."""
    if not date_str:
        return None

    date_str = str(date_str).strip().lower()

    if date_str in ["present", "current", "till now", "today", "ongoing", "now"]:
        return datetime.now()

    # Expanded format list to catch %y (short year) and various separators
    formats = [
        "%b %Y", "%B %Y", "%Y",
        "%m/%Y", "%d/%m/%Y", "%m-%Y",
        "%b-%Y", "%B-%Y", "%m/%d/%Y",
        "%b %y", "%m/%y", "%y"
    ]

    for fmt in formats:
        try:
            dt = datetime.strptime(date_str, fmt)
            if fmt in ["%Y", "%y"]:
                return dt.replace(month=1, day=1)
            return dt
        except (ValueError, TypeError):
            continue
    return None

# -----------------------------
# MERGE EXPERIENCE (NO OVERLAP)
# -----------------------------
def merge_durations(experience_list):
    """
    Standardize overlapping dates to avoid over-counting years.
    Ensures 'Present' roles are capped at current date.
    """
    ranges = []
    current_time = datetime.now()
    
    for exp in experience_list:
        start = parse_date(exp.get("start_date"))
        # Default missing end_date to current time
        end = parse_date(exp.get("end_date")) or current_time
        
        if start and end and end >= start:
            ranges.append([start, end])

    if not ranges:
        return 0.0

    # Interval Merging Algorithm
    ranges.sort(key=lambda x: x[0])
    merged = []
    for start, end in ranges:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    total_months = 0
    for start, end in merged:
        total_months += (end.year - start.year) * 12 + (end.month - start.month)

    return max(total_months / 12, 0.0)

# -----------------------------
# FINAL EXPERIENCE DECIDER
# -----------------------------
def get_final_experience(calculated, summary):
    """Fused logic: trust date math but respect summary statements if math is thin."""
    if calculated > 0 and summary > 0:
        if abs(calculated - summary) <= 1.5:
            return calculated
        return max(calculated, summary)
    return calculated if calculated > 0 else summary

# -----------------------------
# MAIN ASYNC FUNCTION
# -----------------------------
async def calculate_tech_experience(resume_data: dict):
    """
    Analyzes resume roles, classifies them via AI in parallel, 
    and calculates total technical years.
    """
    experience_list = resume_data.get("experience") or []
    summary_years = safe_float(resume_data.get("total_years_experience", 0))

    if not experience_list and summary_years == 0.0:
        return {
            "total_years": 0.0,
            "tech_experience_years": 0.0,
            "total_roles_analyzed": 0,
            "breakdown": [],
            "status": "empty"
        }

    # 1. Parallel AI Classification 
    # This significantly speeds up processing compared to a sequential for-loop
    tasks = []
    for exp in experience_list:
        role = exp.get("role") or "Unknown"
        desc = exp.get("description", "")
        tasks.append(classify_job_type(role, desc))
    
    # Run all AI classifications at once
    role_types = await asyncio.gather(*tasks, return_exceptions=True)

    tech_experience_ranges = []
    breakdown = []

    # 2. Process Results
    for i, exp in enumerate(experience_list):
        role_name = exp.get("role") or "Unknown"
        role_type = role_types[i] if not isinstance(role_types[i], Exception) else "OTHER"
        
        start = parse_date(exp.get("start_date"))
        end = parse_date(exp.get("end_date")) or datetime.now()

        duration_years = 0.0
        if start and end:
            duration_years = max(((end.year - start.year) * 12 + (end.month - start.month)) / 12, 0.0)

        if role_type == "TECH" and start and end:
            tech_experience_ranges.append({
                "start_date": exp.get("start_date"),
                "end_date": exp.get("end_date")
            })

        breakdown.append({
            "role": role_name,
            "company": exp.get("company", "Unknown"),
            "type": role_type,
            "duration_years": round(duration_years, 2)
        })

    # 3. Final Assembly
    calculated_years = merge_durations(tech_experience_ranges)
    final_years = round(get_final_experience(calculated_years, summary_years), 1)

    return {
        # ✅ SYNC FIX: Providing both keys ensures Scoring Engine & Orchestrator always succeed
        "total_years": final_years, 
        "tech_experience_years": final_years,
        "total_roles_analyzed": len(experience_list),
        "breakdown": breakdown,
        "calculation_source": "date_math" if calculated_years >= summary_years else "summary"
    }