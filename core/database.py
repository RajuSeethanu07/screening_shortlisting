import os
import logging
import hashlib
import re
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime, timezone
from dotenv import load_dotenv
from pymongo.errors import DuplicateKeyError

load_dotenv()

# -----------------------------
# CONFIG
# -----------------------------
MONGO_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "rag-test")

JD_COL = os.getenv("JD_COLLECTION", "jd_embeddings")
RESUME_COL = os.getenv("RESUME_COLLECTION", "resume_embeddings")
MATCH_COL = os.getenv("MATCH_COLLECTION", "match_results")

logger = logging.getLogger("database")

class MongoDB:
    client: AsyncIOMotorClient = None
    db = None

    @classmethod
    async def connect(cls):
        """Establish connection and ensure high-performance, safe indexes."""
        if cls.client is None:
            try:
                cls.client = AsyncIOMotorClient(
                    MONGO_URI,
                    maxPoolSize=50,
                    minPoolSize=10,
                    retryWrites=True,
                    serverSelectionTimeoutMS=5000
                )
                cls.db = cls.client[DB_NAME]
                
                # --- INDEXES FOR UNIQUENESS & PERFORMANCE ---
                # background=True ensures index creation doesn't block the event loop
                await cls.db[JD_COL].create_index("content_hash", unique=True, background=True)
                await cls.db[RESUME_COL].create_index("content_hash", unique=True, background=True)
                
                try:
                    # Keep email unique per content_hash, but allow multiple if unique=False 
                    # to handle re-parsing of updated resumes safely.
                    await cls.db[RESUME_COL].create_index("email", background=True)
                except Exception:
                    logger.debug("Email index setup skipped.")
                
                # Compound index for fast match history lookups (Job + Candidate pair)
                await cls.db[MATCH_COL].create_index([("jd_id", 1), ("resume_id", 1)], background=True)
                
                logger.info(f"✅ DB Connected & Indexed: {DB_NAME}")
            except Exception as e:
                logger.error(f"❌ MongoDB Connection Error: {e}")
                raise

    @classmethod
    async def close(cls):
        if cls.client:
            cls.client.close()
            logger.info("🔌 MongoDB connection closed.")

# -----------------------------
# UTILS: HASHING
# -----------------------------
def get_text_hash(text: str) -> str:
    """Generates a stable SHA-256 fingerprint for text content."""
    if not text: return "empty_content"
    # Normalize whitespace to ensure identical text always produces the same hash
    clean_text = "".join(text.split()).lower()
    return hashlib.sha256(clean_text.encode('utf-8')).hexdigest()

# -----------------------------
# 1. CACHE RETRIEVAL
# -----------------------------
async def get_cached_jd(text_content: str):
    if MongoDB.db is None: 
        await MongoDB.connect()
    
    content_hash = get_text_hash(text_content)
    return await MongoDB.db[JD_COL].find_one({"content_hash": content_hash})

async def get_cached_resume(text_content: str):
    if MongoDB.db is None: 
        await MongoDB.connect()
        
    content_hash = get_text_hash(text_content)
    return await MongoDB.db[RESUME_COL].find_one({"content_hash": content_hash})

# -----------------------------
# 2. SAVE FUNCTIONS
# -----------------------------
async def save_jd_data(jd_json: dict, text_content: str, jd_vector: list = None):
    """Upserts JD data using content_hash as the primary key."""
    if MongoDB.db is None: await MongoDB.connect()
    db = MongoDB.db
    
    content_hash = get_text_hash(text_content)
    # Production fix: Remove all special characters for a clean URL-safe jd_id
    raw_title = jd_json.get("title", "Unknown_Role")
    jd_id = re.sub(r'[^a-zA-Z0-9]', '_', raw_title).lower()
    
    record = {
        "jd_id": jd_id,
        "content_hash": content_hash,
        "raw_text": text_content,
        "parsed_data": jd_json,
        "schema_version": "1.1", # Useful for future data migrations
        "updated_at": datetime.now(timezone.utc)
    }
    if jd_vector: record["embedding"] = jd_vector

    try:
        await db[JD_COL].update_one(
            {"content_hash": content_hash},
            {"$set": record, "$setOnInsert": {"created_at": datetime.now(timezone.utc)}},
            upsert=True
        )
    except DuplicateKeyError:
        pass # Handle race conditions gracefully
        
    return jd_id

async def save_resume_profile(resume_json: dict, text_content: str, resume_vector: list = None):
    """Upserts Candidate data. Metadata contains updated experience math."""
    if MongoDB.db is None: await MongoDB.connect()
    db = MongoDB.db
    
    content_hash = get_text_hash(text_content)
    email = resume_json.get("email")
    
    # --- NO EMAIL FALLBACK ---
    if not email:
        email = f"no_email_{content_hash[:12]}@internal.ats"
        logger.warning(f"⚠️ Missing email for resume. Generated ID: {email}")

    record = {
        "email": email,
        "content_hash": content_hash,
        "raw_text": text_content,
        "metadata": resume_json, # Includes fixed 6.7 years of experience
        "schema_version": "1.1",
        "last_updated": datetime.now(timezone.utc)
    }
    if resume_vector: record["embedding"] = resume_vector

    try:
        await db[RESUME_COL].update_one(
            {"content_hash": content_hash},
            {"$set": record, "$setOnInsert": {"created_at": datetime.now(timezone.utc)}},
            upsert=True
        )
    except DuplicateKeyError:
        pass
        
    return email

# -----------------------------
# 3. SAVE MATCH RESULTS
# -----------------------------
async def save_match_result(jd_id: str, resume_email: str, final_output: dict):
    """Saves analysis scores. Upserts to update scores for existing candidate-job pairs."""
    if MongoDB.db is None: await MongoDB.connect()
    db = MongoDB.db
    
    try:
        res_data = final_output.get("data", {}).get("finalScores", {}).get("snsScoringResult", {})
        overall_score = res_data.get("resumeMatch", {}).get("OverallScore", 0)
    except (AttributeError, TypeError):
        overall_score = 0

    match_record = {
        "jd_id": jd_id,
        "resume_id": resume_email,
        "overall_score": overall_score,
        "full_analysis": final_output,
        "matched_at": datetime.now(timezone.utc)
    }

    await db[MATCH_COL].update_one(
        {"jd_id": jd_id, "resume_id": resume_email},
        {"$set": match_record},
        upsert=True
    )
    return True