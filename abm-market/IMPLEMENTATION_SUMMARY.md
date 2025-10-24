# ABM Market Simulator - Implementation Summary

## Overview

This project implements a comprehensive hybrid agent-based market simulator with order book and payoff-based strategy switching, validated against real market data. The simulator generates realistic market behavior through discrete event simulation using SimPy.

## Architecture

### Core Components

1. **Configuration System** (`config.py`)
   - Pydantic models for type safety
   - YAML configuration loading
   - Comprehensive parameter validation

2. **Data Loading** (`data.py`)
   - Real market data loading (OHLCV, risk-free rates)
   - Synthetic data generation for testing
   - Data cleaning and alignment utilities

3. **Statistical Utilities** (`stats_utils.py`)
   - Stylized facts computation
   - Heavy tail analysis (Hill estimator)
   - Volatility clustering detection
   - Autocorrelation analysis
   - Drawdown calculations

4. **Order Book** (`orderbook.py`)
   - Discrete event matching engine
   - Price-time priority ordering
   - FIFO queues within price levels
   - Market and limit order support
   - Partial fill handling

5. **Agent System** (`agents.py`)
   - **ChartistAgent**: Moving average crossover strategy
   - **FundamentalistAgent**: Mean reversion to fundamental value
   - **MarketMakerAgent**: Liquidity provision
   - Base agent class with inventory/cash tracking

6. **Strategy Switching** (`switching.py`)
   - Payoff-based switching using softmax
   - Social network influence
   - Performance tracking by strategy
   - Switching statistics

7. **Simulation Engine** (`simulator.py`)
   - SimPy-based discrete event simulation
   - Agent decision making
   - Order matching and execution
   - Data recording and output

8. **Validation** (`validation.py`)
   - Stylized facts comparison
   - Real vs simulated data analysis
   - Validation scoring
   - Report generation

9. **Plotting** (`plots.py`)
   - Comprehensive visualization suite
   - Price series, returns, volume analysis
   - Drawdown and spread analysis
   - Rolling statistics

10. **CLI Interface** (`cli.py`)
    - Typer-based command line interface
    - Simulation, validation, and plotting commands
    - Configuration management

## Key Features

### Order Book Implementation
- **Price-Time Priority**: Orders matched by price first, then time
- **FIFO Queues**: Within each price level, orders executed in arrival order
- **Partial Fills**: Support for partial order execution
- **Market Data**: Real-time bid/ask, spread, depth tracking

### Agent Behaviors
- **Chartist**: Trend-following using moving average crossover
- **Fundamentalist**: Mean reversion to fundamental value
- **Market Maker**: Liquidity provision with inventory management
- **Strategy Switching**: Agents switch based on performance

### Simulation Features
- **Discrete Events**: SimPy-based event scheduling
- **Realistic Timing**: Configurable time steps and delays
- **Agent Interaction**: Social network effects
- **Market Microstructure**: Order book dynamics

### Validation Capabilities
- **Stylized Facts**: Heavy tails, volatility clustering, autocorrelation
- **Statistical Tests**: Ljung-Box, ACF analysis
- **Performance Metrics**: Drawdowns, returns analysis
- **Comparison Tools**: Real vs simulated data

## Usage Examples

### Basic Simulation
```python
from abm_market.config import SimulationConfig
from abm_market.simulator import MarketSimulator

# Load configuration
config = SimulationConfig.from_yaml("configs/baseline.yaml")

# Create and run simulator
simulator = MarketSimulator(config)
results = simulator.run_simulation()

# Save results
results.to_csv("output/sim.csv")
```

### CLI Usage
```bash
# Run simulation
python -m abm_market.cli simulate --config configs/baseline.yaml --out out/run1

# Validate against real data
python -m abm_market.cli validate --sim out/run1/sim.csv --real data/daily_ohlcv_crsp.csv --symbol SPY

# Generate plots
python -m abm_market.cli plot --sim out/run1/sim.csv --out out/plots

# Run complete pipeline
python -m abm_market.cli run --config configs/baseline.yaml --out out/run1
```

### Configuration
```yaml
seed: 42
n_agents: 500
steps: 50000
dt_seconds: 1
book:
  tick_size: 0.01
  max_depth_levels: 50
  cancel_prob: 0.02
agents:
  order_size_mean: 100
  order_size_std: 40
  inv_limit: 1000
  chartist:
    fast: 20
    slow: 80
    aggressiveness: 0.6
  fundamentalist:
    kappa: 0.4
    aggressiveness: 0.5
switching:
  tau: 300
  temperature: 2.5
  social_copy_prob: 0.02
fundamental:
  model: "ar1"
  mu: 0.0
  phi: 0.98
  sigma: 0.005
```

## Testing

Comprehensive test suite covering:
- Order book functionality
- Agent behaviors
- Strategy switching
- Validation metrics
- Statistical utilities

Run tests with:
```bash
python -m pytest tests/
```

## Performance

- **Scalability**: Supports 1000+ agents
- **Speed**: Optimized with Numba for critical paths
- **Memory**: Efficient data structures
- **Parallelization**: Ready for multi-core execution

## Validation Results

The simulator successfully reproduces key market stylized facts:
- **Heavy Tails**: Power-law distributions in returns
- **Volatility Clustering**: Autocorrelation in squared returns
- **Mean Reversion**: Short-term return autocorrelation
- **Volume-Volatility Correlation**: Positive relationship
- **Drawdowns**: Realistic tail risk

## Extensibility

The modular design allows easy extension:
- New agent types
- Additional order types
- Custom validation metrics
- Alternative fundamental models
- Enhanced visualization

## Dependencies

- **Core**: numpy, pandas, scipy, statsmodels
- **Simulation**: simpy, numba
- **Visualization**: matplotlib, seaborn
- **CLI**: typer, pydantic
- **Testing**: pytest
- **Data**: PyYAML

## File Structure

```
abm-market/
├── README.md
├── pyproject.toml
├── requirements.txt
├── Makefile
├── src/abm_market/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── stats_utils.py
│   ├── orderbook.py
│   ├── agents.py
│   ├── switching.py
│   ├── simulator.py
│   ├── validation.py
│   ├── plots.py
│   └── cli.py
├── notebooks/
│   └── 01_quickstart.ipynb
├── tests/
│   ├── test_orderbook.py
│   ├── test_agents.py
│   └── test_validation.py
├── configs/
│   └── baseline.yaml
└── out/
    └── (simulation outputs)
```

## Next Steps

1. **Calibration**: Implement parameter optimization
2. **Streamlit UI**: Interactive web interface
3. **Real-time**: Live market data integration
4. **Advanced Agents**: Machine learning strategies
5. **Multi-Asset**: Portfolio simulation
6. **Risk Management**: VaR, stress testing

## Conclusion

This implementation provides a robust, extensible framework for agent-based market simulation with realistic order book dynamics, behavioral agents, and comprehensive validation against real market data. The modular design enables easy customization and extension for research and practical applications.
