# ABM Market Simulator

A hybrid agent-based market simulator with order book and payoff-based strategy switching, validated against real market data.

## Features

- **Discrete Event Order Book**: Price-time priority matching engine
- **Behavioral Agents**: Chartist and fundamentalist strategies with switching
- **Payoff-based Switching**: Agents switch strategies based on performance
- **Real Data Validation**: Compare simulated stylized facts with SPY data
- **Comprehensive Testing**: Full test suite with pytest

## Quick Start

```bash
# Setup
make setup

# Run simulation
make run

# Validate against real data
python -m abm_market.cli validate --sim out/run1/sim.csv --real data/daily_ohlcv_crsp.csv --symbol SPY

# Generate plots
python -m abm_market.cli plot --sim out/run1/sim.csv --out out/plots/
```

## Project Structure

```
abm-market/
├── src/abm_market/          # Core simulation code
├── notebooks/              # Jupyter notebooks
├── tests/                  # Test suite
├── configs/               # Configuration files
└── out/                   # Output directory
```

## Configuration

See `configs/baseline.yaml` for simulation parameters including:
- Agent behavior (chartist/fundamentalist)
- Switching parameters
- Order book settings
- Fundamental value model
