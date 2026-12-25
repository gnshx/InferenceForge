from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from inferenceforge.api.schemas import (
    ChatCompletionRequest,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    SchedulerStatus,
    UsageStats,
)
from inferenceforge.backends.base import GenerationRequest, InferenceBackend
from inferenceforge.backends.mock import MockBackend
from inferenceforge.config.settings import Settings
from inferenceforge.scheduler.engine import SchedulerEngine


def _build_backend(settings: Settings) -> InferenceBackend:
    if settings.backend == "transformers":
        from inferenceforge.backends.transformers import TransformersBackend

        return TransformersBackend(
            model_id=settings.model_id,
            adapter_path=settings.adapter_path,
        )
    return MockBackend(model_id=settings.model_id)


def create_app(settings: Settings | None = None, backend: InferenceBackend | None = None) -> FastAPI:
    cfg = settings or Settings()
    be = backend or _build_backend(cfg)
    engine = SchedulerEngine(be, cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="InferenceForge", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        return {"ready": True, "model": be.model_id, "is_mock": be.is_mock}

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": be.model_id, "object": "model", "is_mock": be.is_mock}]}

    @app.get("/v1/scheduler/status", response_model=SchedulerStatus)
    async def scheduler_status():
        return SchedulerStatus(
            policy=cfg.scheduler_policy,
            pending_requests=engine.pending_count,
            max_pending_requests=cfg.max_pending_requests,
            max_batch_size=cfg.max_batch_size,
            active_kv_bytes=engine.admission.active_kv_bytes,
            kv_budget_bytes=cfg.kv_budget_bytes,
            total_completed=engine.total_completed,
            total_rejected=engine.total_rejected,
            total_cancelled=engine.total_cancelled,
            total_timed_out=engine.total_timed_out,
            total_failed=engine.total_failed,
            backend=cfg.backend,
            is_mock=be.is_mock,
        )

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_request(request_id: str):
        ok = await engine.cancel(request_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Request not found or already completed")
        return {"request_id": request_id, "cancelled": True}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, http_request: Request):
        t_submit = time.monotonic()
        if req.stream:
            if not be.supports_streaming:
                raise HTTPException(status_code=501, detail="Configured backend does not support streaming")

            async def event_stream():
                req_id = f"stream-{int(t_submit * 1000)}"
                gen_req = GenerationRequest(
                    request_id=req_id,
                    prompt=req.prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    input_tokens=be.count_tokens(req.prompt),
                )
                first_token_ms: float | None = None
                try:
                    for chunk in be.generate_stream(gen_req):
                        if await http_request.is_disconnected():
                            break
                        if first_token_ms is None:
                            first_token_ms = round((time.monotonic() - t_submit) * 1000.0, 2)
                        payload = {
                            "id": req_id,
                            "object": "text_completion",
                            "model": be.model_id,
                            "is_mock": be.is_mock,
                            "ttft_ms": first_token_ms,
                            "choices": [{"text": chunk, "index": 0, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                        await asyncio.sleep(0)
                    yield "data: [DONE]\n\n"
                except Exception as exc:
                    err_payload = {"error": {"message": str(exc)}}
                    yield f"data: {json.dumps(err_payload)}\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        sched_req, code, reason = await engine.submit(
            prompt=req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            priority=req.priority,
            timeout_sec=req.timeout_sec,
        )
        if code != 200 or sched_req is None:
            raise HTTPException(status_code=code, detail=reason)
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
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, http_request: Request):
        prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages) + "\nassistant:"
        if req.stream:
            if not be.supports_streaming:
                raise HTTPException(status_code=501, detail="Configured backend does not support streaming")

            async def chat_event_stream():
                t_submit = time.monotonic()
                req_id = f"chatstream-{int(t_submit * 1000)}"
                gen_req = GenerationRequest(
                    request_id=req_id,
                    prompt=prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    input_tokens=be.count_tokens(prompt),
                )
                first_token_ms: float | None = None
                try:
                    for chunk in be.generate_stream(gen_req):
                        if await http_request.is_disconnected():
                            break
                        if first_token_ms is None:
                            first_token_ms = round((time.monotonic() - t_submit) * 1000.0, 2)
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "model": be.model_id,
                            "is_mock": be.is_mock,
                            "ttft_ms": first_token_ms,
                            "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                        await asyncio.sleep(0)
                    yield "data: [DONE]\n\n"
                except Exception as exc:
                    yield f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n"

            return StreamingResponse(chat_event_stream(), media_type="text/event-stream")

        comp = await completions(
            CompletionRequest(
                model=req.model,
                prompt=prompt,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                priority=req.priority,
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
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        return "\n".join([
            f"inferenceforge_pending_requests {engine.pending_count}",
            f"inferenceforge_active_kv_bytes {engine.admission.active_kv_bytes}",
            f"inferenceforge_requests_completed_total {engine.total_completed}",
            f"inferenceforge_requests_rejected_total {engine.total_rejected}",
            f"inferenceforge_requests_cancelled_total {engine.total_cancelled}",
            f"inferenceforge_requests_timed_out_total {engine.total_timed_out}",
            f"inferenceforge_requests_failed_total {engine.total_failed}",
            "",
        ])

    return app


app = create_app()
