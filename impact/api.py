"""REST API. Run with: uvicorn impact.api:app --port 8000   (docs at /docs)"""
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agents import ImpactAssistant, to_dict

app = FastAPI(title="Requirement change-impact assistant")


@lru_cache(maxsize=1)
def assistant() -> ImpactAssistant:
    return ImpactAssistant()


class ChangeRequest(BaseModel):
    request: str = Field(min_length=3, max_length=1000, examples=["We need room for twice as many actionpoints"])
    requirement: str | None = Field(None, description="Set this to confirm a match from 'candidates'",
                                    examples=["LC3000"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/impact")
def impact(body: ChangeRequest) -> dict:
    try:
        return to_dict(assistant().analyse(body.request, body.requirement))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/gaps")
def gaps() -> dict:
    return assistant().gaps()
