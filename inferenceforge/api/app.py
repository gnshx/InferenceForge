from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from inferenceforge.api.schemas import (
    ChatCompletionRequest,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    SchedulerStatus,
    UsageStats,
)
from inferenceforge.backends.base import InferenceBackend
from inferenceforge.backends.continuous import MockStepwiseBackend, StepwiseBackend
from inferenceforge.backends.mock import MockBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.continuous_engine import ContinuousBatchingEngine
from inferenceforge.scheduler.engine import SchedulerEngine


def _build_engine(settings: Settings, backend: InferenceBackend | StepwiseBackend | None = None):
    if settings.engine_mode == "continuous":
        if backend is not None and isinstance(backend, StepwiseBackend):
            be: StepwiseBackend = backend
        elif settings.backend == "transformers":
            from inferenceforge.backends.continuous import TransformersStepwiseBackend

            be = TransformersStepwiseBackend(
                model_id=settings.model_id,
                adapter_path=settings.adapter_path,
                load_in_4bit=settings.load_in_4bit,
                trust_remote_code=settings.trust_remote_code,
            )
        else:
            be = MockStepwiseBackend(model_id=settings.model_id)
        return be, ContinuousBatchingEngine(be, settings)

    if backend is not None and isinstance(backend, InferenceBackend):
        s_be: InferenceBackend = backend
    elif settings.backend == "transformers":
        from inferenceforge.backends.transformers import TransformersBackend

        s_be = TransformersBackend(
            model_id=settings.model_id,
            adapter_path=settings.adapter_path,
            load_in_4bit=settings.load_in_4bit,
            trust_remote_code=settings.trust_remote_code,
        )
    else:
        s_be = MockBackend(model_id=settings.model_id)
    return s_be, SchedulerEngine(s_be, settings)


def create_app(
    settings: Settings | None = None,
    backend: InferenceBackend | StepwiseBackend | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    be, engine = _build_engine(cfg, backend)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine.start()
        try:
            yield
        finally:
            await engine.stop()

    async def _require_api_key(request: Request) -> None:
        if not cfg.api_key:
            return
        auth = request.headers.get("Authorization", "")
        if auth != f"Bearer {cfg.api_key}":
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    app = FastAPI(title="InferenceForge", version="0.2.0", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        return {
            "ready": True,
            "engine_mode": cfg.engine_mode,
            "model": be.model_id,
            "is_mock": be.is_mock,
        }

    @app.get("/v1/models", dependencies=[Depends(_require_api_key)])
    async def list_models():
        return {"object": "list", "data": [{"id": be.model_id, "object": "model", "is_mock": be.is_mock}]}

    @app.get("/v1/scheduler/status", response_model=SchedulerStatus, dependencies=[Depends(_require_api_key)])
    async def scheduler_status():
        return SchedulerStatus(
            engine_mode=cfg.engine_mode,
            policy=cfg.scheduler_policy,
            pending_requests=engine.pending_count,
            running_requests=engine.running_count,
            active_backend_requests=engine.active_backend_count,
            max_pending_requests=cfg.max_pending_requests,
            max_batch_size=cfg.max_batch_size,
            active_kv_bytes=engine.admission.active_kv_bytes,
            peak_kv_bytes=engine.admission.peak_kv_bytes,
            kv_budget_bytes=cfg.kv_budget_bytes,
            total_completed=engine.total_completed,
            total_rejected=engine.total_rejected,
            total_cancelled=engine.total_cancelled,
            total_timed_out=engine.total_timed_out,
            total_failed=engine.total_failed,
            backend=cfg.backend,
            is_mock=be.is_mock,
        )

    @app.post("/v1/requests/{request_id}/cancel", dependencies=[Depends(_require_api_key)])
    async def cancel_request(request_id: str):
        ok = await engine.cancel(request_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Request not found or already completed")
        return {"request_id": request_id, "cancelled": True}

    async def _stream_sse(
        sched_req,
        http_request: Request,
        *,
        is_chat: bool,
    ):
        assert sched_req.stream_queue is not None
        try:
            while True:
                if await http_request.is_disconnected():
                    await engine.cancel(sched_req.request_id)
                    break
                try:
                    kind, payload = await asyncio.wait_for(sched_req.stream_queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                if kind == "token":
                    chunk, ttft_ms = payload
                    if is_chat:
                        data = {
                            "id": sched_req.request_id,
                            "object": "chat.completion.chunk",
                            "model": be.model_id,
                            "is_mock": be.is_mock,
                            "ttft_ms": ttft_ms,
                            "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                        }
                    else:
                        data = {
                            "id": sched_req.request_id,
                            "object": "text_completion",
                            "model": be.model_id,
                            "is_mock": be.is_mock,
                            "ttft_ms": ttft_ms,
                            "choices": [{"text": chunk, "index": 0, "finish_reason": None}],
                        }
                    yield f"data: {json.dumps(data)}\n\n"
                elif kind == "done":
                    yield "data: [DONE]\n\n"
                    break
                elif kind == "cancelled":
                    yield f"data: {json.dumps({'error': {'message': 'Request cancelled', 'code': 499}})}\n\n"
                    break
                elif kind == "error":
                    code = 504 if isinstance(payload, TimeoutError) else 500
                    yield f"data: {json.dumps({'error': {'message': str(payload), 'code': code}})}\n\n"
                    break
        except asyncio.CancelledError:
            await engine.cancel(sched_req.request_id)
            raise

    @app.post("/v1/completions", dependencies=[Depends(_require_api_key)])
    async def completions(req: CompletionRequest, http_request: Request):
        t_submit = time.monotonic()
        sched_req, code, reason = await engine.submit(
            prompt=req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            priority=req.priority,
            timeout_sec=req.timeout_sec,
            stream=req.stream,
            slo_ms=req.slo_ms,
        )
        if code != 200 or sched_req is None:
            raise HTTPException(status_code=code, detail=reason)

        if req.stream:
            return StreamingResponse(
                _stream_sse(sched_req, http_request, is_chat=False),
                media_type="text/event-stream",
            )

        assert sched_req.future is not None
        try:
            res = await sched_req.future
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except asyncio.CancelledError as exc:
            raise HTTPException(status_code=499, detail="Request cancelled") from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        e2e_ms = (time.monotonic() - t_submit) * 1000.0
        queue_ms = max(0.0, e2e_ms - res.latency_ms)
        return CompletionResponse(
            id=res.request_id,
            model=be.model_id,
            choices=[CompletionChoice(text=res.text, finish_reason=res.finish_reason)],  # type: ignore[arg-type]
            usage=UsageStats(
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                total_tokens=res.prompt_tokens + res.completion_tokens,
            ),
            is_mock=be.is_mock,
            queue_time_ms=round(queue_ms, 2),
            execution_time_ms=round(res.latency_ms, 2),
            e2e_time_ms=round(e2e_ms, 2),
            ttft_ms=res.ttft_ms,
            tpot_ms=res.tpot_ms,
        )

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_api_key)])
    async def chat_completions(req: ChatCompletionRequest, http_request: Request):
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        prompt = be.format_chat_prompt(messages)
        if req.stream:
            sched_req, code, reason = await engine.submit(
                prompt=prompt,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                priority=req.priority,
                timeout_sec=req.timeout_sec,
                stream=True,
                slo_ms=req.slo_ms,
            )
            if code != 200 or sched_req is None:
                raise HTTPException(status_code=code, detail=reason)
            return StreamingResponse(
                _stream_sse(sched_req, http_request, is_chat=True),
                media_type="text/event-stream",
            )

        comp = await completions(
            CompletionRequest(
                model=req.model,
                prompt=prompt,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                priority=req.priority,
                timeout_sec=req.timeout_sec,
                slo_ms=req.slo_ms,
            ),
            http_request,
        )
        return {
            "id": comp.id,
            "object": "chat.completion",
            "model": comp.model,
            "is_mock": comp.is_mock,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": comp.choices[0].text},
                    "finish_reason": comp.choices[0].finish_reason,
                }
            ],
            "usage": comp.usage.model_dump(),
            "ttft_ms": comp.ttft_ms,
            "tpot_ms": comp.tpot_ms,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return engine.metrics.render().decode("utf-8")

    return app


app = create_app()
