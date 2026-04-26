from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import MongoClient
import logging

logger = logging.getLogger(__name__)

# Global references
async_client = None
async_db = None

# In-memory fallback when MongoDB is unavailable
_memory_store = {"patients": [], "predictions": []}
_use_memory = False


async def connect_to_mongo(mongodb_url: str, db_name: str):
    global async_client, async_db, _use_memory
    try:
        async_client = AsyncIOMotorClient(mongodb_url, serverSelectionTimeoutMS=3000)
        await async_client.admin.command("ping")
        async_db = async_client[db_name]
        await async_db.patients.create_index("patient_id", unique=True)
        await async_db.predictions.create_index("patient_id")
        _use_memory = False
        logger.info("✅ Connected to MongoDB")
    except Exception as e:
        logger.warning(f"⚠️  MongoDB unavailable ({e}). Using in-memory store.")
        _use_memory = True


async def close_mongo_connection():
    global async_client
    if async_client:
        async_client.close()
    logger.info("💤 Disconnected from MongoDB")


def get_database():
    return async_db


def get_memory_store():
    return _memory_store


def is_using_memory():
    return _use_memory
