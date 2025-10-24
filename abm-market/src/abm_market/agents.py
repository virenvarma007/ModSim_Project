"""
Agent classes for the ABM market simulator.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging

from .orderbook import Order

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    """Agent state tracking."""
    cash: float
    inventory: int
    pnl: float
    strategy: str
    last_signal: float = 0.0
    signal_history: List[float] = None
    
    def __post_init__(self):
        if self.signal_history is None:
            self.signal_history = []


class BaseAgent(ABC):
    """Base agent class."""
    
    def __init__(self, agent_id: int, initial_cash: float = 100000.0, 
                 inventory_limit: int = 1000, transaction_cost: float = 0.001):
        """
        Initialize base agent.
        
        Args:
            agent_id: Unique agent identifier
            initial_cash: Starting cash amount
            inventory_limit: Maximum inventory position
            transaction_cost: Transaction cost per trade
        """
        self.agent_id = agent_id
        self.state = AgentState(
            cash=initial_cash,
            inventory=0,
            pnl=0.0,
            strategy=self.__class__.__name__
        )
        self.inventory_limit = inventory_limit
        self.transaction_cost = transaction_cost
        
        # Performance tracking
        self.pnl_history = []
        self.trade_history = []
    
    @abstractmethod
    def generate_signal(self, market_data: Dict[str, Any]) -> float:
        """Generate trading signal based on market data."""
        pass
    
    @abstractmethod
    def decide(self, market_data: Dict[str, Any], timestamp: int) -> List[Order]:
        """Generate orders based on current market state."""
        pass
    
    def update_pnl(self, trade_price: float, trade_qty: int, side: str):
        """Update P&L after a trade."""
        if side == 'buy':
            self.state.inventory += trade_qty
            self.state.cash -= trade_price * trade_qty * (1 + self.transaction_cost)
        else:  # sell
            self.state.inventory -= trade_qty
            self.state.cash += trade_price * trade_qty * (1 - self.transaction_cost)
        
        # Update P&L (mark-to-market)
        if self.state.inventory != 0:
            self.state.pnl = self.state.cash + self.state.inventory * trade_price
        else:
            self.state.pnl = self.state.cash
        
        self.pnl_history.append(self.state.pnl)
    
    def can_trade(self, side: str, qty: int) -> bool:
        """Check if agent can place order without exceeding limits."""
        if side == 'buy':
            return self.state.inventory + qty <= self.inventory_limit
        else:  # sell
            return self.state.inventory - qty >= -self.inventory_limit
    
    def get_order_size(self, base_size: int, size_std: int) -> int:
        """Generate random order size."""
        size = int(np.random.normal(base_size, size_std))
        return max(1, size)  # Ensure positive size


class ChartistAgent(BaseAgent):
    """Chartist agent using moving average crossover strategy."""
    
    def __init__(self, agent_id: int, fast_window: int = 20, slow_window: int = 80,
                 aggressiveness: float = 0.6, **kwargs):
        """
        Initialize chartist agent.
        
        Args:
            agent_id: Unique agent identifier
            fast_window: Fast moving average window
            slow_window: Slow moving average window
            aggressiveness: Order aggressiveness (0-1)
        """
        super().__init__(agent_id, **kwargs)
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.aggressiveness = aggressiveness
        
        # Price history for moving averages
        self.price_history = []
    
    def generate_signal(self, market_data: Dict[str, Any]) -> float:
        """Generate signal based on moving average crossover."""
        current_price = market_data.get('midprice')
        if current_price is None:
            return 0.0
        
        # Update price history
        self.price_history.append(current_price)
        
        # Keep only recent history
        max_history = max(self.slow_window, 100)
        if len(self.price_history) > max_history:
            self.price_history = self.price_history[-max_history:]
        
        # Need enough data for moving averages
        if len(self.price_history) < self.slow_window:
            return 0.0
        
        # Compute moving averages
        fast_ma = np.mean(self.price_history[-self.fast_window:])
        slow_ma = np.mean(self.price_history[-self.slow_window:])
        
        # Signal is normalized difference
        signal = (fast_ma - slow_ma) / slow_ma if slow_ma > 0 else 0.0
        
        self.state.last_signal = signal
        self.state.signal_history.append(signal)
        
        return signal
    
    def decide(self, market_data: Dict[str, Any], timestamp: int) -> List[Order]:
        """Generate orders based on chartist signal."""
        signal = self.generate_signal(market_data)
        orders = []
        
        if abs(signal) < 0.001:  # No signal
            return orders
        
        midprice = market_data.get('midprice')
        if midprice is None:
            return orders
        
        # Determine order side and size
        if signal > 0:  # Buy signal
            side = 'buy'
            qty = self.get_order_size(100, 40)
        else:  # Sell signal
            side = 'sell'
            qty = self.get_order_size(100, 40)
        
        # Check inventory limits
        if not self.can_trade(side, qty):
            return orders
        
        # Determine order type and price
        if np.random.random() < self.aggressiveness:
            # Market order
            order = Order(
                side=side,
                price=None,  # Market order
                qty=qty,
                tif='IOC',
                agent_id=self.agent_id,
                ts=timestamp
            )
        else:
            # Limit order
            price_offset = signal * midprice * 0.01  # 1% of midprice per signal unit
            if side == 'buy':
                price = midprice - abs(price_offset)
            else:
                price = midprice + abs(price_offset)
            
            order = Order(
                side=side,
                price=price,
                qty=qty,
                tif='DAY',
                agent_id=self.agent_id,
                ts=timestamp
            )
        
        orders.append(order)
        return orders


class FundamentalistAgent(BaseAgent):
    """Fundamentalist agent using mean reversion to fundamental value."""
    
    def __init__(self, agent_id: int, kappa: float = 0.4, aggressiveness: float = 0.5, **kwargs):
        """
        Initialize fundamentalist agent.
        
        Args:
            agent_id: Unique agent identifier
            kappa: Mean reversion strength
            aggressiveness: Order aggressiveness (0-1)
        """
        super().__init__(agent_id, **kwargs)
        self.kappa = kappa
        self.aggressiveness = aggressiveness
    
    def generate_signal(self, market_data: Dict[str, Any]) -> float:
        """Generate signal based on deviation from fundamental value."""
        current_price = market_data.get('midprice')
        fundamental_value = market_data.get('fundamental_value')
        
        if current_price is None or fundamental_value is None:
            return 0.0
        
        # Signal is proportional to mispricing
        signal = self.kappa * (fundamental_value - current_price) / current_price
        
        self.state.last_signal = signal
        self.state.signal_history.append(signal)
        
        return signal
    
    def decide(self, market_data: Dict[str, Any], timestamp: int) -> List[Order]:
        """Generate orders based on fundamentalist signal."""
        signal = self.generate_signal(market_data)
        orders = []
        
        if abs(signal) < 0.001:  # No signal
            return orders
        
        midprice = market_data.get('midprice')
        if midprice is None:
            return orders
        
        # Determine order side and size
        if signal > 0:  # Buy signal (price below fundamental)
            side = 'buy'
            qty = self.get_order_size(100, 40)
        else:  # Sell signal (price above fundamental)
            side = 'sell'
            qty = self.get_order_size(100, 40)
        
        # Check inventory limits
        if not self.can_trade(side, qty):
            return orders
        
        # Determine order type and price
        if np.random.random() < self.aggressiveness:
            # Market order
            order = Order(
                side=side,
                price=None,  # Market order
                qty=qty,
                tif='IOC',
                agent_id=self.agent_id,
                ts=timestamp
            )
        else:
            # Limit order
            price_offset = signal * midprice * 0.01
            if side == 'buy':
                price = midprice - abs(price_offset)
            else:
                price = midprice + abs(price_offset)
            
            order = Order(
                side=side,
                price=price,
                qty=qty,
                tif='DAY',
                agent_id=self.agent_id,
                ts=timestamp
            )
        
        orders.append(order)
        return orders


class MarketMakerAgent(BaseAgent):
    """Market maker agent providing liquidity."""
    
    def __init__(self, agent_id: int, base_spread: float = 0.02, 
                 inventory_target: int = 0, **kwargs):
        """
        Initialize market maker agent.
        
        Args:
            agent_id: Unique agent identifier
            base_spread: Base bid-ask spread
            inventory_target: Target inventory level
        """
        super().__init__(agent_id, **kwargs)
        self.base_spread = base_spread
        self.inventory_target = inventory_target
    
    def generate_signal(self, market_data: Dict[str, Any]) -> float:
        """Market makers don't use signals in the traditional sense."""
        return 0.0
    
    def decide(self, market_data: Dict[str, Any], timestamp: int) -> List[Order]:
        """Generate market making orders."""
        orders = []
        
        midprice = market_data.get('midprice')
        if midprice is None:
            return orders
        
        # Adjust spread based on inventory
        inventory_penalty = abs(self.state.inventory) * 0.001
        spread = self.base_spread + inventory_penalty
        
        # Generate bid and ask orders
        bid_price = midprice - spread / 2
        ask_price = midprice + spread / 2
        
        # Order sizes
        bid_qty = self.get_order_size(50, 20)
        ask_qty = self.get_order_size(50, 20)
        
        # Check inventory limits
        if self.can_trade('buy', bid_qty):
            bid_order = Order(
                side='buy',
                price=bid_price,
                qty=bid_qty,
                tif='DAY',
                agent_id=self.agent_id,
                ts=timestamp
            )
            orders.append(bid_order)
        
        if self.can_trade('sell', ask_qty):
            ask_order = Order(
                side='sell',
                price=ask_price,
                qty=ask_qty,
                tif='DAY',
                agent_id=self.agent_id,
                ts=timestamp
            )
            orders.append(ask_order)
        
        return orders


class AgentFactory:
    """Factory for creating agents."""
    
    @staticmethod
    def create_agent(agent_type: str, agent_id: int, config: Dict[str, Any]) -> BaseAgent:
        """
        Create an agent of specified type.
        
        Args:
            agent_type: Type of agent ('chartist', 'fundamentalist', 'market_maker')
            agent_id: Unique agent identifier
            config: Agent configuration
            
        Returns:
            Agent instance
        """
        if agent_type == 'chartist' or agent_type == 'ChartistAgent':
            return ChartistAgent(agent_id, **config)
        elif agent_type == 'fundamentalist' or agent_type == 'FundamentalistAgent':
            return FundamentalistAgent(agent_id, **config)
        elif agent_type == 'market_maker' or agent_type == 'MarketMakerAgent':
            return MarketMakerAgent(agent_id, **config)
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
    
    @staticmethod
    def create_agents(n_agents: int, agent_config: Dict[str, Any]) -> List[BaseAgent]:
        """
        Create a population of agents.
        
        Args:
            n_agents: Number of agents to create
            agent_config: Agent configuration
            
        Returns:
            List of agent instances
        """
        agents = []
        
        # Distribute agents across types
        n_chartists = int(n_agents * 0.4)
        n_fundamentalists = int(n_agents * 0.4)
        n_market_makers = n_agents - n_chartists - n_fundamentalists
        
        # Create chartists
        for i in range(n_chartists):
            chartist_config = agent_config.get('chartist', {})
            agent = ChartistAgent(i, **chartist_config)
            agents.append(agent)
        
        # Create fundamentalists
        for i in range(n_chartists, n_chartists + n_fundamentalists):
            fundamentalist_config = agent_config.get('fundamentalist', {})
            agent = FundamentalistAgent(i, **fundamentalist_config)
            agents.append(agent)
        
        # Create market makers
        for i in range(n_chartists + n_fundamentalists, n_agents):
            market_maker_config = agent_config.get('market_maker', {})
            agent = MarketMakerAgent(i, **market_maker_config)
            agents.append(agent)
        
        return agents
