from fastapi import FastAPI

app = FastAPI(title="EngiMind API")


@app.get("/")
def root():
    return {"message": "Welcome to EngiMind"}


@app.get("/health")
def health():
    return {"status": "ok"}
