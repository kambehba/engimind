from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.code_intel import analyze_code
from app.ingestion import IngestionError, build_inventory, open_repository

app = FastAPI(title="EngiMind API")


class RepoRequest(BaseModel):
    source: str = Field(
        ...,
        description="Local folder path or git URL (https://, ssh://, git@)",
        examples=["https://github.com/pallets/click.git"],
    )


@app.get("/")
def root():
    return {"message": "Welcome to EngiMind"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/repos/inventory")
def repo_inventory(request: RepoRequest):
    try:
        with open_repository(request.source) as repo:
            return {"source": request.source, "inventory": build_inventory(repo)}
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/repos/analyze")
def repo_analyze(request: RepoRequest):
    try:
        with open_repository(request.source) as repo:
            return {
                "source": request.source,
                "inventory": build_inventory(repo),
                "code_intelligence": analyze_code(repo),
            }
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
