.PHONY: setup install test run clean

# Setup environment
setup:
	python -m venv venv
	. venv/bin/activate && pip install --upgrade pip
	. venv/bin/activate && pip install -r requirements.txt
	. venv/bin/activate && pip install -e .

# Install in development mode
install:
	pip install -e .

# Run tests
test:
	python -m pytest tests/ -v

# Run simulation
run:
	python -m abm_market.cli simulate --config configs/baseline.yaml --out out/run1

# Validate against real data
validate:
	python -m abm_market.cli validate --sim out/run1/sim.csv --real data/daily_ohlcv_crsp.csv --symbol SPY

# Generate plots
plot:
	python -m abm_market.cli plot --sim out/run1/sim.csv --out out/plots/

# Clean output
clean:
	rm -rf out/
	rm -rf __pycache__/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
