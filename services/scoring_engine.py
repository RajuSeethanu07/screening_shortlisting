import re

# -----------------------------
# NORMALIZE (STRICT FIX)
# -----------------------------
def normalize(text):
    """
    Standardized normalization to ensure dictionary keys align 
    across all services.
    """
    text = str(text or "").lower().strip()
    # Keep #, +, . (for C#, C++, .NET)
    text = re.sub(r'[^a-z0-9\s#+.]', ' ', text)
    return " ".join(text.split())

# -----------------------------
# CALCULATE WEIGHTED MATCH SCORE 
# -----------------------------
def calculate_weighted_score(requirements, matched_list, debug_map, total_weight):
    """
    Calculates weighted score based on binary match ratio.
    """
    if not requirements:
        return 0.0

    matched_count = 0
    # Normalize for consistent lookup
    norm_matched_list = [normalize(m) for m in matched_list]

    for skill in requirements:
        key = normalize(skill)
        
        # Binary check: If confirmed by Matcher or present in the debug map
        if key in norm_matched_list or key in debug_map:
            matched_count += 1

    # Ratio calculation (e.g., 5/10 = 0.5)
    match_ratio = matched_count / (len(requirements) + 1e-6)
    
    # Scale to the weight (e.g., 0.5 * 55 = 27.5)
    return round(match_ratio * total_weight, 1)

# -----------------------------
# MAIN BUILD FUNCTION
# -----------------------------
def build_output(jd: dict, resume: dict, skills_result: dict, exp_result: dict):
    """
    Assembles the final structured JSON response for the API.
    """
    # 1. DATA EXTRACTION
    p_req = jd.get("primary_skills") or []
    g_req = jd.get("good_to_have") or []

    primary_data = skills_result.get("primarySkillsMatch", {})
    good_data = skills_result.get("goodToHave", {})

    p_matched = primary_data.get("matchedSkills", []) or []
    g_matched = good_data.get("matchedSkills", []) or []

    p_missing = primary_data.get("missingSkills", []) or []
    g_missing = good_data.get("missingSkills", []) or []

    p_debug = primary_data.get("debug", {}) or {}
    g_debug = good_data.get("debug", {}) or {}

    # 2. SCORING LOGIC
    # Primary Skills: 55 Points
    primary_score = calculate_weighted_score(p_req, p_matched, p_debug, 55)
    
    # Good to Have: 20 Points
    good_score = calculate_weighted_score(g_req, g_matched, g_debug, 20)

    # Experience: 20 Points
    req_min = jd.get("experience_min_years") or 0
    
    # ✅ FIX: Handle multiple possible key names from the orchestrator
    cand_exp = exp_result.get("total_years") or exp_result.get("tech_experience_years") or 0.0
    
    # Binary Match: Meets min req = full 20 pts
    exp_score = 20.0 if cand_exp >= req_min else 0.0

    # Location: 5 Points
    loc_jd = normalize(jd.get("location", ""))
    loc_res = normalize(resume.get("location", ""))
    
    loc_matched = False
    if loc_jd and loc_res:
        # Check for partial match 
        loc_matched = loc_res in loc_jd or loc_jd in loc_res
    
    location_score = 5.0 if loc_matched else 0.0

    # 3. TOTAL SCORE
    overall_score = round(primary_score + good_score + exp_score + location_score, 1)

    # 4. FORMATTING EXPERIENCE STRINGS
    req_exp_str = f"{req_min}+ years"
    c_years = int(cand_exp)
    c_months = int(round((cand_exp - c_years) * 12))
    
    y_s = "year" if c_years == 1 else "years"
    m_s = "month" if c_months == 1 else "months"
    
    # Clean string construction
    if c_years == 0 and c_months == 0:
        cand_exp_str = "0 months"
    else:
        parts = []
        if c_years > 0: parts.append(f"{c_years} {y_s}")
        if c_months > 0: parts.append(f"{c_months} {m_s}")
        cand_exp_str = " ".join(parts)

    # 5. ASSEMBLE JSON
    return {
        "message": "Resume processed successfully",
        "data": {
            "finalScores": {
                "snsScoringResult": {
                    "resumeMatch": {
                        "OverallScore": overall_score,
                        "scoreOutOf": 100
                    },
                    "scoreBreakdown": {
                        "primarySkillsMatch": {
                            "score": primary_score,
                            "weight": 55,
                            "matchedSkills": p_matched,
                            "missingSkills": p_missing,
                            "explanation": f"Matched {len(p_matched)}/{len(p_req)} primary skills.",
                            "requirements": p_req
                        },
                        "goodToHave": {
                            "score": good_score,
                            "weight": 20,
                            "matchedSkills": g_matched,
                            "missingSkills": g_missing,
                            "explanation": f"Matched {len(g_matched)}/{len(g_req)} good-to-have skills.",
                            "requirements": g_req
                        },
                        "experienceMatch": {
                            "score": exp_score,
                            "weight": 20,
                            "requiredExperience": req_exp_str,
                            "candidateExperience": cand_exp_str,
                            "explanation": f"Candidate has {cand_exp_str} ({'Meets' if exp_score > 0 else 'Does not meet'} {req_min}yr req)."
                        },
                        "locationMatch": {
                            "score": location_score,
                            "weight": 5,
                            "jobLocationRequirement": jd.get("location") or "Any",
                            "candidateLocation": resume.get("location") or "Not specified",
                            "matched": loc_matched
                        }
                    }
                }
            }
        }
    }