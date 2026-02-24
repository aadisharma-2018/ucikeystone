
PY ?= python3

.PHONY: setup run smoke clean

setup:
	$(PY) -m venv .venv
	. .venv/bin/activate && python -m pip install --upgrade pip && pip install -r requirements.txt

run:
	. .venv/bin/activate && python synthesize.py --rows 5000 --out data/synthetic.csv --model gaussian_copula

smoke:
	. .venv/bin/activate && python smoke_test.py

clean:
	rm -rf .venv
	rm -f data/synthetic*.csv data/real_sample*.csv