#!/usr/bin/env bash
set -euo pipefail

# Runnable local demo for InferenceForge (defaults to deterministic MOCK backend).
PORT="${PORT:-8089}"
export IF_BACKEND="${IF_BACKEND:-mock}"
export IF_ENGINE_MODE="${IF_ENGINE_MODE:-continuous}"
export IF_SCHEDULER_POLICY="${IF_SCHEDULER_POLICY:-slo_aware}"

python3 -m uvicorn --ws none inferenceforge.api.app:app --host 127.0.0.1 --port "$PORT" &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  kill -0 "$PID"
  if curl -sf "http://127.0.0.1:${PORT}/healthz" >/dev/null; then
    break
  fi
  sleep 0.2
done
kill -0 "$PID"

echo "=== /readyz ==="
curl -fsS "http://127.0.0.1:${PORT}/readyz"; echo

echo "=== Non-streaming /v1/completions ==="
curl -fsS -X POST "http://127.0.0.1:${PORT}/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-small-model","prompt":"Explain continuous batching.","max_tokens":8,"priority":10}'; echo

echo "=== Streaming SSE /v1/chat/completions ==="
curl -fsSN -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-small-model","messages":[{"role":"user","content":"Hello InferenceForge"}],"max_tokens":6,"stream":true}'

echo "=== /v1/scheduler/status ==="
curl -fsS "http://127.0.0.1:${PORT}/v1/scheduler/status"; echo

echo "=== Prometheus /metrics (subset) ==="
curl -fsS "http://127.0.0.1:${PORT}/metrics" | grep -E "inferenceforge_(requests_|active_kv_bytes|ttft_seconds_count|tpot_seconds_count)" | head -n 20
