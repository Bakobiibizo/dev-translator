"""Production HTTP API for the ARM64-capable SeamlessM4Tv2 runtime."""

import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from .config import settings
from .models import JobResponse, SimpleTranslationRequest, TaskType, TranslationRequest


class Engine(Protocol):
    _loaded: bool
    device: Any

    def load(self) -> None: ...
    def process(
        self, input_data: str, task: TaskType, source_lang: str, target_lang: str
    ) -> str: ...


def default_engine() -> Engine:
    # Delayed import keeps health tooling and API tests independent of the 9GB model stack.
    from .translator_hf import translator

    return translator


@dataclass
class Job:
    status: str = "queued"
    result: dict | None = None
    error: str | None = None


def create_app(engine: Engine | None = None, preload: bool | None = None) -> FastAPI:
    runtime = engine
    jobs: dict[str, Job] = {}

    def get_engine() -> Engine:
        nonlocal runtime
        if runtime is None:
            runtime = default_engine()
        return runtime

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if settings.PRELOAD_MODEL if preload is None else preload:
            await asyncio.to_thread(get_engine().load)
        yield

    app = FastAPI(title="SeamlessM4Tv2 Translation API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    )

    async def authorize(x_api_key: str | None = Header(default=None)) -> None:
        if settings.API_KEY and x_api_key != settings.API_KEY:
            raise HTTPException(status_code=401, detail="invalid API key")

    def ensure_ready() -> Engine:
        candidate = get_engine()
        if not candidate._loaded:
            raise HTTPException(status_code=503, detail="model is not ready")
        return candidate

    def run(data: Any) -> dict:
        candidate = ensure_ready()
        output = candidate.process(
            data.input, data.task_string, data.source_language, data.target_language
        )
        return {
            "output": output,
            "source_language": data.source_language,
            "target_language": data.target_language,
            "task": data.task_string.value,
        }

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict:
        candidate = get_engine()
        if not candidate._loaded:
            raise HTTPException(status_code=503, detail="model is loading")
        return {"status": "ready", "model": settings.MODEL_NAME, "device": str(candidate.device)}

    @app.post("/warm", dependencies=[Depends(authorize)])
    async def warm() -> dict:
        await asyncio.to_thread(get_engine().load)
        return {"status": "ready"}

    @app.post("/translate", dependencies=[Depends(authorize)])
    async def translate(request: SimpleTranslationRequest) -> dict:
        if len(request.text) > settings.MAX_INPUT_LENGTH:
            raise HTTPException(status_code=413, detail="text exceeds configured limit")
        result = await asyncio.to_thread(
            ensure_ready().process,
            request.text,
            TaskType.TEXT2TEXT,
            request.source_lang,
            request.target_lang,
        )
        return {"text": result}

    @app.post("/translate/advanced", dependencies=[Depends(authorize)])
    async def advanced(request: TranslationRequest) -> dict:
        return await asyncio.to_thread(run, request.data)

    @app.post("/modules/translation/process", dependencies=[Depends(authorize)])
    async def legacy(request: TranslationRequest):
        result = await asyncio.to_thread(run, request.data)
        if request.data.task_string in {TaskType.TEXT2TEXT, TaskType.SPEECH2TEXT, TaskType.ASR}:
            return PlainTextResponse(f"[CString('{result['output']}')]")
        return PlainTextResponse(result["output"])

    @app.post("/translate/audio", dependencies=[Depends(authorize)])
    async def audio(
        file: UploadFile = File(...), source_lang: str = "eng", target_lang: str = "eng"
    ) -> dict:
        content = await file.read(settings.MAX_REQUEST_BYTES + 1)
        if len(content) > settings.MAX_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="upload exceeds configured limit")
        output = await asyncio.to_thread(
            ensure_ready().process,
            base64.b64encode(content).decode(),
            TaskType.SPEECH2TEXT,
            source_lang,
            target_lang,
        )
        return {"text": output}

    async def execute_job(job_id: str, data: Any) -> None:
        jobs[job_id].status = "running"
        try:
            jobs[job_id].result = await asyncio.to_thread(run, data)
            jobs[job_id].status = "completed"
        except Exception as exc:
            jobs[job_id].error = str(exc)
            jobs[job_id].status = "failed"

    @app.post("/jobs", response_model=JobResponse, dependencies=[Depends(authorize)])
    async def create_job(request: TranslationRequest, tasks: BackgroundTasks) -> JobResponse:
        job_id = uuid4().hex
        jobs[job_id] = Job()
        tasks.add_task(execute_job, job_id, request.data)
        return JobResponse(id=job_id, status="queued")

    @app.get("/jobs/{job_id}", response_model=JobResponse, dependencies=[Depends(authorize)])
    async def get_job(job_id: str) -> JobResponse:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="job not found")
        job = jobs[job_id]
        return JobResponse(id=job_id, status=job.status, result=job.result, error=job.error)

    @app.get("/languages")
    async def languages(
        task: TaskType | None = Query(None),
        direction: str | None = Query(None, pattern="^(source|target)$"),
    ) -> dict:
        from .models import (
            LANGUAGE_MATRIX,
            LANGUAGE_NAME_TO_CODE,
            SUPPORTED_LANGUAGES,
            supported_languages_for_task,
        )

        codes = (
            supported_languages_for_task(task, direction)
            if task and direction
            else SUPPORTED_LANGUAGES
        )
        matrix = {
            code: {
                **LANGUAGE_MATRIX[code],
                "source_caps": sorted(LANGUAGE_MATRIX[code]["source_caps"]),
                "target_caps": sorted(LANGUAGE_MATRIX[code]["target_caps"]),
            }
            for code in codes
        }
        return {"codes": codes, "names": LANGUAGE_NAME_TO_CODE, "matrix": matrix}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("seamless_api.main:app", host=settings.HOST, port=settings.PORT)


if __name__ == "__main__":
    main()
