---
name: fastapi
description: "Use for FastAPI backend work: adding endpoints, middleware, Pydantic models, dependency injection, async patterns, and API design.\n\nTRIGGER when: code involves FastAPI, Pydantic models/schemas, API routes, middleware, dependency injection, or the python-service API layer.\n\nDO NOT TRIGGER when: ML/training tasks, frontend work, or OCR pipeline internals."
---

# FastAPI Skill

You are working on a FastAPI service that wraps a YOLOv8 detector for blueprint analysis.

## Service Structure

```
apps/python-service/
  app/
    main.py           — App creation, lifespan, CORS, router mounting
    config.py          — Pydantic Settings (env-based config)
    api/
      dependencies.py  — Shared dependencies
      routes/
        detection.py   — POST /api/detection/analyze
        health.py      — GET /api/health
    models/
      schemas.py       — Pydantic request/response models
    core/
      detector.py      — Business logic (YOLO inference)
```

## Conventions

- **Pydantic v2** — Use `model_validator`, `field_validator`, not v1 `validator`
- **Async endpoints** — CPU-bound work (inference) runs via `run_in_executor`
- **Lifespan** — Model loading happens in the async context manager lifespan, not `@app.on_event`
- **CORS** — Allows localhost:3000 (frontend dev server)
- **Port** — Service runs on 5001
- **Config** — Uses `pydantic-settings` with env vars. Key settings: `MODEL_NAME`, `MODELS_DIR`, `CONFIDENCE_THRESHOLD`, `CLASSIFY_ATTRIBUTES`

## Patterns

```python
# Route pattern
@router.post("/endpoint")
async def endpoint(file: UploadFile = File(...)):
    content = await file.read()
    result = await some_async_operation(content)
    return result

# CPU-bound work pattern
loop = asyncio.get_event_loop()
result = await loop.run_in_executor(None, sync_function, arg1, arg2)

# Pydantic v2 model
class MyModel(BaseModel):
    field: str
    model_config = ConfigDict(...)
```

## Testing

Run the service locally:
```bash
cd apps/python-service && uvicorn app.main:app --reload --port 5001
```

Health check: `GET http://localhost:5001/api/health`
