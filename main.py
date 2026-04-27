import uvicorn
import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Internal Imports
from core.database import MongoDB, save_jd_data, save_resume_profile, save_match_result
from services.orchestrator import RecruitmentOrchestrator
from services.parser import extract_text_from_bytes 

# -----------------------------
# LOGGING SETUP
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("MAIN")

# -----------------------------
# LIFECYCLE MANAGEMENT
# -----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown of database connections safely."""
    try:
        await MongoDB.connect()
        logger.info("✅ Database connection successful.")
    except Exception as e:
        logger.error(f"❌ Database connection failed during startup: {e}")
    
    yield 
    
    await MongoDB.close()
    logger.info("🔌 Database connection closed.")

# -----------------------------
# APP INITIALIZATION
# -----------------------------
app = FastAPI(
    title="AI Recruitment ATS", 
    description="Production API for AI-driven Candidate Matching with Vector Caching",
    version="3.5",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# MAIN API ENDPOINT
# -----------------------------
@app.post("/analyze")
async def analyze_candidate(
    jd_file: UploadFile = File(...),   
    resume_file: UploadFile = File(...) 
):
    """
    Pipeline:
    1. Extract text from PDFs.
    2. Check Cache / Generate New Analysis (Orchestrator).
    3. Persist Vectors and Metadata to MongoDB.
    """
    # 1. VALIDATION
    for f in [jd_file, resume_file]:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400, 
                detail=f"File '{f.filename}' is not a PDF."
            )

    try:
        # 2. PDF EXTRACTION
        logger.info(f"Processing Uploads: JD({jd_file.filename}) | Resume({resume_file.filename})")
        
        # Parallel Read for faster I/O
        jd_bytes, resume_bytes = await asyncio.gather(jd_file.read(), resume_file.read())
        
        # Parallel Extraction
        jd_text, resume_text = await asyncio.gather(
            extract_text_from_bytes(jd_bytes, jd_file.filename),
            extract_text_from_bytes(resume_bytes, resume_file.filename)
        )
        
        if not jd_text or not resume_text:
            raise HTTPException(status_code=400, detail="Could not read text from provided PDFs.")

        # 3. AI ORCHESTRATION (The Brain)
        # This now handles the "Cache Lookup" internally
        report = await RecruitmentOrchestrator.process_candidate(jd_text, resume_text)

        if "error" in report:
            logger.error(f"Logic Error: {report['error']}")
            raise HTTPException(status_code=500, detail=report["error"])

        # 4. DATABASE PERSISTENCE (Saving Vectors & Text)
        try:
            # We pass jd_text, resume_text, and the embeddings retrieved by the orchestrator
            # This populates your MongoDB so future runs hit the cache!
            jd_id = await save_jd_data(
                jd_json=report.get("jd_metadata", {}), 
                text_content=jd_text, 
                jd_vector=report.get("jd_vector")
            )
            
            email = await save_resume_profile(
                resume_json=report.get("resume_metadata", {}), 
                text_content=resume_text, 
                resume_vector=report.get("resume_vector")
            )
            
            if jd_id and email:
                await save_match_result(jd_id, email, report)
                logger.info(f"💾 Results persisted for {email} against {jd_id}")
            
        except Exception as db_err:
            logger.warning(f"Database write failed (Non-critical): {db_err}")

        # Clean up internal keys before returning to frontend
        report.pop("jd_vector", None)
        report.pop("resume_vector", None)

        return report

    except HTTPException as http_err:
        raise http_err
    except Exception as e:
        logger.error(f"Critical System Failure: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal Server Error.")

# -----------------------------
# HEALTH CHECK
# -----------------------------
@app.get("/health")
async def health_check():
    return {
        "status": "online",
        "database": "connected" if MongoDB.client else "offline",
        "cache_strategy": "SHA256 Content Hashing"
    }

if __name__ == "__main__":
    import asyncio # Needed for parallel read
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)