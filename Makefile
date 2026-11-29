.PHONY: install test demo export-onnx serve load-test

install:
	python -m pip install -r backend/requirements.txt -r app/requirements.txt httpx

test:
	python -m pytest -q

demo:
	python -m demo.index_video --download
	python -m demo.search_video "a giant rabbit standing in a green meadow" "a big fluffy bunny on the grass" --sheet demo/.cache/result.png

export-onnx:
	python -m serving.export_onnx --out serving/.cache/clip_text.onnx

serve:
	python -m uvicorn serving.app:app --host 0.0.0.0 --port 8000

load-test:
	python -m serving.load_test --index demo/.cache/big_buck_bunny --onnx serving/.cache/clip_text.onnx
