"""
Tests for the agents module.
"""

import pytest
import numpy as np
from abm_market.agents import (
    BaseAgent, ChartistAgent, FundamentalistAgent, MarketMakerAgent, AgentFactory
)


class TestBaseAgent:
    """Test cases for BaseAgent class."""
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        agent = BaseAgent(agent_id=1, initial_cash=100000.0, inventory_limit=1000)
        
        assert agent.agent_id == 1
        assert agent.state.cash == 100000.0
        assert agent.state.inventory == 0
        assert agent.state.pnl == 100000.0
        assert agent.inventory_limit == 1000
        assert agent.transaction_cost == 0.001
    
    def test_update_pnl_buy(self):
        """Test P&L update for buy trades."""
        agent = BaseAgent(agent_id=1)
        initial_cash = agent.state.cash
        initial_inventory = agent.state.inventory
        
        agent.update_pnl(trade_price=100.0, trade_qty=10, side='buy')
        
        expected_cash = initial_cash - 100.0 * 10 * 1.001  # With transaction cost
        expected_inventory = initial_inventory + 10
        
        assert agent.state.cash == expected_cash
        assert agent.state.inventory == expected_inventory
    
    def test_update_pnl_sell(self):
        """Test P&L update for sell trades."""
        agent = BaseAgent(agent_id=1)
        initial_cash = agent.state.cash
        initial_inventory = agent.state.inventory
        
        agent.update_pnl(trade_price=100.0, trade_qty=10, side='sell')
        
        expected_cash = initial_cash + 100.0 * 10 * 0.999  # With transaction cost
        expected_inventory = initial_inventory - 10
        
        assert agent.state.cash == expected_cash
        assert agent.state.inventory == expected_inventory
    
    def test_can_trade_buy(self):
        """Test buy trade limits."""
        agent = BaseAgent(agent_id=1, inventory_limit=100)
        
        # Should be able to buy within limit
        assert agent.can_trade('buy', 50) is True
        assert agent.can_trade('buy', 100) is True
        
        # Should not be able to buy beyond limit
        assert agent.can_trade('buy', 101) is False
        assert agent.can_trade('buy', 150) is False
    
    def test_can_trade_sell(self):
        """Test sell trade limits."""
        agent = BaseAgent(agent_id=1, inventory_limit=100)
        
        # Should be able to sell within limit
        assert agent.can_trade('sell', 50) is True
        assert agent.can_trade('sell', 100) is True
        
        # Should not be able to sell beyond limit
        assert agent.can_trade('sell', 101) is False
        assert agent.can_trade('sell', 150) is False
    
    def test_get_order_size(self):
        """Test order size generation."""
        agent = BaseAgent(agent_id=1)
        
        # Test multiple calls
        sizes = [agent.get_order_size(100, 20) for _ in range(100)]
        
        # All sizes should be positive
        assert all(size > 0 for size in sizes)
        
        # Mean should be close to base size
        mean_size = np.mean(sizes)
        assert abs(mean_size - 100) < 10  # Within reasonable range


class TestChartistAgent:
    """Test cases for ChartistAgent class."""
    
    def test_chartist_initialization(self):
        """Test chartist agent initialization."""
        agent = ChartistAgent(
            agent_id=1,
            fast_window=20,
            slow_window=80,
            aggressiveness=0.6
        )
        
        assert agent.fast_window == 20
        assert agent.slow_window == 80
        assert agent.aggressiveness == 0.6
        assert agent.state.strategy == 'ChartistAgent'
    
    def test_generate_signal_no_data(self):
        """Test signal generation with no price data."""
        agent = ChartistAgent(agent_id=1)
        market_data = {'midprice': None}
        
        signal = agent.generate_signal(market_data)
        assert signal == 0.0
    
    def test_generate_signal_insufficient_data(self):
        """Test signal generation with insufficient data."""
        agent = ChartistAgent(agent_id=1, fast_window=20, slow_window=80)
        market_data = {'midprice': 100.0}
        
        # Add some prices but not enough for slow window
        for i in range(50):
            agent.price_history.append(100.0 + i * 0.1)
        
        signal = agent.generate_signal(market_data)
        assert signal == 0.0
    
    def test_generate_signal_sufficient_data(self):
        """Test signal generation with sufficient data."""
        agent = ChartistAgent(agent_id=1, fast_window=5, slow_window=10)
        market_data = {'midprice': 100.0}
        
        # Add enough prices for both windows
        for i in range(20):
            agent.price_history.append(100.0 + i * 0.1)
        
        signal = agent.generate_signal(market_data)
        
        # Signal should be non-zero
        assert signal != 0.0
        assert isinstance(signal, float)
    
    def test_decide_no_signal(self):
        """Test decision making with no signal."""
        agent = ChartistAgent(agent_id=1)
        market_data = {'midprice': 100.0}
        
        # Mock generate_signal to return 0
        agent.generate_signal = lambda x: 0.0
        
        orders = agent.decide(market_data, timestamp=0)
        assert len(orders) == 0
    
    def test_decide_with_signal(self):
        """Test decision making with signal."""
        agent = ChartistAgent(agent_id=1, aggressiveness=1.0)  # Always market orders
        market_data = {'midprice': 100.0}
        
        # Mock generate_signal to return positive signal
        agent.generate_signal = lambda x: 0.1
        
        orders = agent.decide(market_data, timestamp=0)
        
        assert len(orders) == 1
        assert orders[0].side == 'buy'  # Positive signal = buy
        assert orders[0].price is None  # Market order
        assert orders[0].qty > 0


class TestFundamentalistAgent:
    """Test cases for FundamentalistAgent class."""
    
    def test_fundamentalist_initialization(self):
        """Test fundamentalist agent initialization."""
        agent = FundamentalistAgent(
            agent_id=1,
            kappa=0.4,
            aggressiveness=0.5
        )
        
        assert agent.kappa == 0.4
        assert agent.aggressiveness == 0.5
        assert agent.state.strategy == 'FundamentalistAgent'
    
    def test_generate_signal_no_data(self):
        """Test signal generation with no data."""
        agent = FundamentalistAgent(agent_id=1)
        market_data = {'midprice': None, 'fundamental_value': None}
        
        signal = agent.generate_signal(market_data)
        assert signal == 0.0
    
    def test_generate_signal_with_data(self):
        """Test signal generation with data."""
        agent = FundamentalistAgent(agent_id=1, kappa=0.4)
        market_data = {'midprice': 100.0, 'fundamental_value': 110.0}
        
        signal = agent.generate_signal(market_data)
        
        # Signal should be positive (price below fundamental)
        assert signal > 0.0
        assert isinstance(signal, float)
    
    def test_generate_signal_above_fundamental(self):
        """Test signal generation when price is above fundamental."""
        agent = FundamentalistAgent(agent_id=1, kappa=0.4)
        market_data = {'midprice': 110.0, 'fundamental_value': 100.0}
        
        signal = agent.generate_signal(market_data)
        
        # Signal should be negative (price above fundamental)
        assert signal < 0.0


class TestMarketMakerAgent:
    """Test cases for MarketMakerAgent class."""
    
    def test_market_maker_initialization(self):
        """Test market maker agent initialization."""
        agent = MarketMakerAgent(
            agent_id=1,
            base_spread=0.02,
            inventory_target=0
        )
        
        assert agent.base_spread == 0.02
        assert agent.inventory_target == 0
        assert agent.state.strategy == 'MarketMakerAgent'
    
    def test_generate_signal(self):
        """Test signal generation (should always return 0)."""
        agent = MarketMakerAgent(agent_id=1)
        market_data = {'midprice': 100.0}
        
        signal = agent.generate_signal(market_data)
        assert signal == 0.0
    
    def test_decide_market_making(self):
        """Test market making decision."""
        agent = MarketMakerAgent(agent_id=1, base_spread=0.02)
        market_data = {'midprice': 100.0}
        
        orders = agent.decide(market_data, timestamp=0)
        
        # Should generate both bid and ask orders
        assert len(orders) == 2
        
        # Check that we have one buy and one sell order
        sides = [order.side for order in orders]
        assert 'buy' in sides
        assert 'sell' in sides
        
        # Check that bid < ask
        bid_price = next(order.price for order in orders if order.side == 'buy')
        ask_price = next(order.price for order in orders if order.side == 'sell')
        assert bid_price < ask_price


class TestAgentFactory:
    """Test cases for AgentFactory class."""
    
    def test_create_chartist_agent(self):
        """Test creating chartist agent."""
        config = {'fast_window': 20, 'slow_window': 80, 'aggressiveness': 0.6}
        agent = AgentFactory.create_agent('chartist', 1, config)
        
        assert isinstance(agent, ChartistAgent)
        assert agent.agent_id == 1
        assert agent.fast_window == 20
        assert agent.slow_window == 80
        assert agent.aggressiveness == 0.6
    
    def test_create_fundamentalist_agent(self):
        """Test creating fundamentalist agent."""
        config = {'kappa': 0.4, 'aggressiveness': 0.5}
        agent = AgentFactory.create_agent('fundamentalist', 1, config)
        
        assert isinstance(agent, FundamentalistAgent)
        assert agent.agent_id == 1
        assert agent.kappa == 0.4
        assert agent.aggressiveness == 0.5
    
    def test_create_market_maker_agent(self):
        """Test creating market maker agent."""
        config = {'base_spread': 0.02, 'inventory_target': 0}
        agent = AgentFactory.create_agent('market_maker', 1, config)
        
        assert isinstance(agent, MarketMakerAgent)
        assert agent.agent_id == 1
        assert agent.base_spread == 0.02
        assert agent.inventory_target == 0
    
    def test_create_agents_population(self):
        """Test creating agent population."""
        agent_config = {
            'chartist': {'fast_window': 20, 'slow_window': 80, 'aggressiveness': 0.6},
            'fundamentalist': {'kappa': 0.4, 'aggressiveness': 0.5},
            'market_maker': {'base_spread': 0.02, 'inventory_target': 0}
        }
        
        agents = AgentFactory.create_agents(100, agent_config)
        
        assert len(agents) == 100
        
        # Check distribution (should be roughly 40% chartist, 40% fundamentalist, 20% market maker)
        chartist_count = sum(1 for agent in agents if isinstance(agent, ChartistAgent))
        fundamentalist_count = sum(1 for agent in agents if isinstance(agent, FundamentalistAgent))
        market_maker_count = sum(1 for agent in agents if isinstance(agent, MarketMakerAgent))
        
        assert chartist_count > 0
        assert fundamentalist_count > 0
        assert market_maker_count > 0
        assert chartist_count + fundamentalist_count + market_maker_count == 100
    
    def test_unknown_agent_type(self):
        """Test creating unknown agent type."""
        with pytest.raises(ValueError):
            AgentFactory.create_agent('unknown', 1, {})
