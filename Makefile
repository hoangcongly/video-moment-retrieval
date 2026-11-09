.PHONY: install test demo

install:
	python -m pip install -r backend/requirements.txt -r app/requirements.txt httpx

test:
	python -m pytest -q

demo:
	python -m demo.index_video --download
	python -m demo.search_video "a giant rabbit standing in a green meadow" "a big fluffy bunny on the grass" --sheet demo/.cache/result.png
