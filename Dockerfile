FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY inferenceforge ./inferenceforge
RUN pip install --no-cache-dir -e .

ENV IF_BACKEND=mock \
    IF_ENGINE_MODE=continuous \
    IF_SCHEDULER_POLICY=slo_aware \
    IF_MODEL_ID=mock-continuous-model

EXPOSE 8080
CMD ["uvicorn", "inferenceforge.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
