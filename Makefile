.PHONY: test lint bench serve

test:
	pytest -q

serve:
	uvicorn inferenceforge.api.app:app --host 0.0.0.0 --port 8080

bench:
	python3 -m benchmarks.runner
