from fastapi import APIRouter
from typing import List, Dict

router = APIRouter()

# Simple in-memory store for demo (replace with DB queries)
_history: List[Dict] = []


@router.get("/history", summary="Get recent predictions history")
async def get_history(limit: int = 20):
    return {"predictions": _history[-limit:], "total": len(_history)}


def save_to_history(record: Dict):
    _history.append(record)
    if len(_history) > 500:
        _history.pop(0)
