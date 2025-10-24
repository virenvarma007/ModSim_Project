#!/usr/bin/env python3
"""
Demo script for the ABM market simulator.
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from abm_market.config import SimulationConfig
from abm_market.simulator import MarketSimulator
from abm_market.plots import MarketPlotter

def run_demo():
    """Run a simple demonstration of the simulator."""
    print("ABM Market Simulator - Demo")
    print("==========================")
    
    # Create configuration
    config = SimulationConfig()
    config.n_agents = 100
    config.steps = 1000
    config.seed = 42
    
    # Fix agent configs
    config.agents.chartist = {
        'fast_window': 20,
        'slow_window': 80,
        'aggressiveness': 0.6
    }
    config.agents.fundamentalist = {
        'kappa': 0.4,
        'aggressiveness': 0.5
    }
    
    print(f"Configuration:")
    print(f"  Agents: {config.n_agents}")
    print(f"  Steps: {config.steps}")
    print(f"  Seed: {config.seed}")
    print()
    
    # Create simulator
    print("Creating simulator...")
    simulator = MarketSimulator(config)
    
    # Run simulation
    print("Running simulation...")
    results = simulator.run_simulation()
    
    print(f"Simulation completed!")
    print(f"  Generated {len(results)} data points")
    print(f"  Columns: {list(results.columns)}")
    print()
    
    # Show basic statistics
    print("Basic Statistics:")
    print(f"  Mean midprice: {results['midprice'].mean():.2f}")
    print(f"  Mean spread: {results['spread'].mean():.4f}")
    print(f"  Mean volume: {results['volume'].mean():.0f}")
    print(f"  Mean returns: {results['returns'].mean():.6f}")
    print(f"  Returns std: {results['returns'].std():.6f}")
    print()
    
    # Show agent statistics
    agent_stats = simulator.get_agent_statistics()
    print("Agent Statistics:")
    print(f"  Strategy distribution: {agent_stats['strategy_distribution']}")
    print(f"  Total switches: {agent_stats['switching']['total_switches']}")
    print(f"  Average P&L: {agent_stats['agent_pnl']['mean']:.2f}")
    print()
    
    # Create output directory
    output_dir = Path("out/demo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save results
    results.to_csv(output_dir / "sim.csv", index=False)
    print(f"Results saved to {output_dir / 'sim.csv'}")
    
    # Create plots
    print("Creating plots...")
    plotter = MarketPlotter()
    plotter.set_output_directory(str(output_dir / "plots"))
    plotter.create_summary_plots(results, str(output_dir / "plots"))
    print(f"Plots saved to {output_dir / 'plots'}")
    
    print("\nDemo completed successfully!")
    print(f"Check the output directory: {output_dir}")

if __name__ == "__main__":
    run_demo()
