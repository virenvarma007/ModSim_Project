#!/usr/bin/env python3
"""
Test script to verify the ABM market simulator setup.
"""

import sys
import os
sys.path.append('src')

def test_imports():
    """Test that all modules can be imported."""
    try:
        from abm_market.config import SimulationConfig
        from abm_market.data import load_daily, load_rf
        from abm_market.stats_utils import compute_stylized_facts
        from abm_market.orderbook import OrderBook, Order
        from abm_market.agents import ChartistAgent, FundamentalistAgent, MarketMakerAgent
        from abm_market.switching import StrategySwitcher
        from abm_market.simulator import MarketSimulator
        from abm_market.validation import MarketValidator
        from abm_market.plots import MarketPlotter
        from abm_market.cli import app
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config():
    """Test configuration loading."""
    try:
        from abm_market.config import SimulationConfig
        config = SimulationConfig()
        print(f"✓ Configuration created: {config.n_agents} agents, {config.steps} steps")
        return True
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False

def test_orderbook():
    """Test order book functionality."""
    try:
        from abm_market.orderbook import OrderBook, Order
        
        book = OrderBook()
        order = Order(side='buy', price=100.0, qty=100, tif='DAY', agent_id=1, ts=0)
        order_id = book.submit_limit(order)
        
        assert order_id == 1
        assert book.best_bid() == 100.0
        print("✓ Order book functionality works")
        return True
    except Exception as e:
        print(f"✗ Order book error: {e}")
        return False

def test_agents():
    """Test agent creation."""
    try:
        from abm_market.agents import ChartistAgent, FundamentalistAgent, MarketMakerAgent
        
        chartist = ChartistAgent(agent_id=1)
        fundamentalist = FundamentalistAgent(agent_id=2)
        market_maker = MarketMakerAgent(agent_id=3)
        
        assert chartist.agent_id == 1
        assert fundamentalist.agent_id == 2
        assert market_maker.agent_id == 3
        print("✓ Agent creation works")
        return True
    except Exception as e:
        print(f"✗ Agent error: {e}")
        return False

def test_simulation():
    """Test basic simulation."""
    try:
        from abm_market.config import SimulationConfig
        from abm_market.simulator import MarketSimulator
        
        # Create minimal config
        config = SimulationConfig()
        config.n_agents = 10
        config.steps = 100
        
        simulator = MarketSimulator(config)
        print("✓ Simulation setup works")
        return True
    except Exception as e:
        print(f"✗ Simulation error: {e}")
        return False

def main():
    """Run all tests."""
    print("ABM Market Simulator - Setup Test")
    print("=================================")
    
    tests = [
        test_imports,
        test_config,
        test_orderbook,
        test_agents,
        test_simulation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! The simulator is ready to use.")
        return 0
    else:
        print("✗ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
