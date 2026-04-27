import asyncio
import logging
from typing import Dict, Any

# Internal Service Imports
from services.llm_service import parse_jd, parse_resume
from services.experience_engine import calculate_tech_experience
from services.skill_matcher import match_skills
from services.scoring_engine import build_output
from services.embedding_engine import get_embedding
from core.database import get_cached_jd, get_cached_resume

# Set up structured logging
logger = logging.getLogger("orchestrator")

class RecruitmentOrchestrator:
    """
    The Central Brain: Coordinates parsing, matching, and scoring logic.
    Optimized with a Caching Layer and Experience Synchronization.
    """

    @staticmethod
    async def process_candidate(jd_text: str, resume_text: str) -> Dict[str, Any]:
        """
        Executes the recruitment analysis pipeline with Cache-First logic.
        Ensures Metadata integrity by syncing calculated experience values.
        """
        if not jd_text or not resume_text:
            return {"error": "Missing input: Both JD and Resume text are required."}

        try:
            # --- STAGE 0: CACHE LOOKUP ---
            # Parallel check for existing Job Descriptions and Resume profiles
            jd_cache_task = get_cached_jd(jd_text)
            resume_cache_task = get_cached_resume(resume_text)
            
            jd_cache, resume_cache = await asyncio.gather(jd_cache_task, resume_cache_task)

            # --- STAGE 1: PARSING & EMBEDDING ---
            
            # 1.1 Handle Job Description
            if jd_cache:
                logger.info("♻️ JD Cache Hit: Reusing stored metadata.")
                jd_json = jd_cache["parsed_data"]
                jd_vector = jd_cache.get("embedding")
            else:
                logger.info("🧠 JD Cache Miss: Generating new Parsing and Embeddings...")
                jd_res = await asyncio.gather(parse_jd(jd_text), get_embedding(jd_text))
                jd_json, jd_vector = jd_res

            # 1.2 Handle Resume
            if resume_cache:
                logger.info("♻️ Resume Cache Hit: Reusing stored profile.")
                # Fallback check for different naming conventions in legacy cache
                resume_json = resume_cache.get("metadata", resume_cache.get("parsed_data"))
                resume_vector = resume_cache.get("embedding")
            else:
                logger.info("🧠 Resume Cache Miss: Processing new candidate...")
                resume_res = await asyncio.gather(parse_resume(resume_text), get_embedding(resume_text))
                resume_json, resume_vector = resume_res

            # Strict Validation
            if not jd_json or isinstance(jd_json, Exception):
                return {"error": "Failed to extract structured data from Job Description."}
            if not resume_json or isinstance(resume_json, Exception):
                return {"error": "Failed to extract structured data from Resume."}

            # --- STAGE 2: ANALYSIS ENGINES ---
            logger.info(f"Analyzing Candidate: {resume_json.get('email', 'Unknown')}")
            
            # Run matching engines in parallel for performance
            skills_task = match_skills(jd_json, resume_json)
            exp_task = calculate_tech_experience(resume_json)

            skills_result, exp_result = await asyncio.gather(
                skills_task, 
                exp_task, 
                return_exceptions=True
            )

            # --- STAGE 3: DATA SYNC & ASSEMBLY ---
            # ✅ PRODUCTION FIX: Synchronize the metadata with the calculated experience
            # This prevents the LLM's "0 years" from showing up in the final report
            if isinstance(exp_result, dict):
                calculated_years = exp_result.get("total_years", 0)
                resume_json["total_years_experience"] = calculated_years
                logger.info(f"📊 Metadata Synced: Set total_years to {calculated_years}")

            final_report = build_output(
                jd=jd_json,
                resume=resume_json,
                skills_result=skills_result,
                exp_result=exp_result
            )

            # --- STAGE 4: PERSISTENCE PREPARATION ---
            # Attach vectors and metadata for the final DB save in main.py
            final_report["jd_metadata"] = jd_json
            final_report["resume_metadata"] = resume_json
            final_report["jd_vector"] = jd_vector
            final_report["resume_vector"] = resume_vector

            # Extraction of overall score for logging
            res_match = final_report.get('data', {}).get('finalScores', {}).get('snsScoringResult', {}).get('resumeMatch', {})
            score = res_match.get('OverallScore', 0)
            
            logger.info(f"✅ Orchestration Complete. Final Score: {score}")
            
            return final_report

        except Exception as e:
            logger.error(f"🔥 Critical Orchestration Failure: {str(e)}", exc_info=True)
            return {"error": f"An internal system error occurred: {str(e)}"}