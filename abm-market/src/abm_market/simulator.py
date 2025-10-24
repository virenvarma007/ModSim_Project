"""
Main simulation loop using SimPy for discrete event simulation.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import simpy
import logging
from tqdm import tqdm

from .config import SimulationConfig
from .orderbook import OrderBook, Order, Trade
from .agents import AgentFactory
from .switching import StrategySwitcher

logger = logging.getLogger(__name__)


class MarketSimulator:
    """
    Main market simulator using SimPy for discrete event simulation.
    """
    
    def __init__(self, config: SimulationConfig):
        """
        Initialize market simulator.
        
        Args:
            config: Simulation configuration
        """
        self.config = config
        self.env = simpy.Environment()
        
        # Initialize components
        self.orderbook = OrderBook(
            tick_size=config.book.tick_size,
            max_depth=config.book.max_depth_levels
        )
        
        # Create agents
        agent_config = {
            'chartist': config.agents.chartist,
            'fundamentalist': config.agents.fundamentalist,
            'market_maker': {}
        }
        self.agents = AgentFactory.create_agents(
            config.n_agents, 
            agent_config
        )
        
        # Initialize strategy switcher
        self.switcher = StrategySwitcher(
            tau=config.switching.tau,
            temperature=config.switching.temperature,
            social_copy_prob=config.switching.social_copy_prob
        )
        self.switcher.initialize_social_network(self.agents)
        
        # Fundamental value process
        self.fundamental_value = 100.0  # Starting value
        self.fundamental_history = [self.fundamental_value]
        
        # Simulation state
        self.current_step = 0
        self.simulation_data = []
        
        # Set random seed
        np.random.seed(config.seed)
    
    def _update_fundamental_value(self):
        """Update fundamental value according to specified model."""
        if self.config.fundamental.model == "ar1":
            # AR(1) process: x_t = mu + phi * x_{t-1} + epsilon_t
            drift = self.config.fundamental.mu
            phi = self.config.fundamental.phi
            sigma = self.config.fundamental.sigma
            
            innovation = np.random.normal(0, sigma)
            self.fundamental_value = drift + phi * self.fundamental_value + innovation
        else:  # random walk
            drift = self.config.fundamental.mu
            sigma = self.config.fundamental.sigma
            
            innovation = np.random.normal(0, sigma)
            self.fundamental_value += drift + innovation
        
        self.fundamental_history.append(self.fundamental_value)
    
    def _get_market_data(self) -> Dict[str, Any]:
        """Get current market data for agents."""
        return {
            'midprice': self.orderbook.midprice(),
            'best_bid': self.orderbook.best_bid(),
            'best_ask': self.orderbook.best_ask(),
            'spread': self.orderbook.spread(),
            'fundamental_value': self.fundamental_value,
            'step': self.current_step
        }
    
    def _process_agent_orders(self) -> List[Trade]:
        """Process all agent orders and return executed trades."""
        all_trades = []
        
        # Get market data
        market_data = self._get_market_data()
        
        # Process each agent
        for agent in self.agents:
            try:
                # Generate orders
                orders = agent.decide(market_data, self.current_step)
                
                # Submit orders to book
                for order in orders:
                    if order.price is None:  # Market order
                        trades = self.orderbook.submit_market(order)
                        all_trades.extend(trades)
                    else:  # Limit order
                        order_id = self.orderbook.submit_limit(order)
                        # Check for immediate matches
                        trades = self.orderbook._match_orders()
                        all_trades.extend(trades)
                
                # Update agent P&L for executed trades
                for trade in all_trades:
                    if trade.taker_agent == agent.agent_id:
                        agent.update_pnl(trade.price, trade.qty, trade.taker_side)
                    elif trade.maker_agent == agent.agent_id:
                        agent.update_pnl(trade.price, trade.qty, trade.maker_side)
            
            except Exception as e:
                logger.warning(f"Error processing agent {agent.agent_id}: {e}")
                continue
        
        return all_trades
    
    def _handle_strategy_switching(self):
        """Handle strategy switching for agents."""
        # Update strategy performance
        self.switcher.update_strategy_performance(self.agents)
        
        # Check for switching
        new_agents = []
        for agent in self.agents:
            if self.switcher.should_switch(agent, self.current_step):
                # Determine new strategy
                switch_probs = self.switcher.compute_switch_probabilities()
                current_strategy = agent.state.strategy
                
                # Get other strategies
                other_strategies = [s for s in switch_probs.keys() if s != current_strategy]
                if other_strategies:
                    # Normalize probabilities for other strategies
                    other_probs = [switch_probs[s] for s in other_strategies]
                    other_probs = np.array(other_probs)
                    other_probs = other_probs / other_probs.sum()
                    
                    # Choose new strategy based on probabilities
                    new_strategy = np.random.choice(other_strategies, p=other_probs)
                    
                    # Switch agent
                    agent_config = {
                        'chartist': self.config.agents.chartist,
                        'fundamentalist': self.config.agents.fundamentalist,
                        'market_maker': {}
                    }
                    new_agent = self.switcher.switch_agent_strategy(
                        agent, new_strategy, agent_config
                    )
                    new_agents.append(new_agent)
                else:
                    new_agents.append(agent)
            else:
                new_agents.append(agent)
        
        self.agents = new_agents
    
    def _handle_order_cancellations(self):
        """Handle random order cancellations."""
        if self.config.book.cancel_prob > 0:
            # Randomly cancel some orders
            for order_id in list(self.orderbook.orders.keys()):
                if np.random.random() < self.config.book.cancel_prob:
                    self.orderbook.cancel(order_id)
    
    def _record_simulation_data(self, trades: List[Trade]):
        """Record current simulation state."""
        market_data = self._get_market_data()
        
        # Aggregate trade data
        total_volume = sum(trade.qty for trade in trades)
        avg_trade_price = np.mean([trade.price for trade in trades]) if trades else None
        
        # Record data
        data_point = {
            'step': self.current_step,
            'midprice': market_data['midprice'],
            'best_bid': market_data['best_bid'],
            'best_ask': market_data['best_ask'],
            'spread': market_data['spread'],
            'fundamental_value': self.fundamental_value,
            'trade_price': avg_trade_price,
            'volume': total_volume,
            'n_trades': len(trades),
            'bid_depth': self.orderbook.depth('buy'),
            'ask_depth': self.orderbook.depth('sell')
        }
        
        self.simulation_data.append(data_point)
    
    def run_simulation(self) -> pd.DataFrame:
        """
        Run the complete simulation.
        
        Returns:
            DataFrame with simulation results
        """
        logger.info(f"Starting simulation with {self.config.n_agents} agents for {self.config.steps} steps")
        
        # Progress bar
        pbar = tqdm(total=self.config.steps, desc="Simulating")
        
        try:
            for step in range(self.config.steps):
                self.current_step = step
                
                # Update fundamental value
                self._update_fundamental_value()
                
                # Process agent orders
                trades = self._process_agent_orders()
                
                # Handle strategy switching
                if step % self.config.switching.tau == 0:
                    self._handle_strategy_switching()
                
                # Handle order cancellations
                self._handle_order_cancellations()
                
                # Record data
                if step % self.config.output.save_every == 0:
                    self._record_simulation_data(trades)
                
                pbar.update(1)
        
        except KeyboardInterrupt:
            logger.info("Simulation interrupted by user")
        finally:
            pbar.close()
        
        # Convert to DataFrame
        df = pd.DataFrame(self.simulation_data)
        
        # Add returns
        if len(df) > 1:
            # Calculate returns using pandas log
            df['returns'] = df['midprice'].pct_change().fillna(0)
            df['fundamental_returns'] = df['fundamental_value'].pct_change().fillna(0)
        
        logger.info(f"Simulation completed. Generated {len(df)} data points")
        return df
    
    def get_agent_statistics(self) -> Dict[str, Any]:
        """Get statistics about agent behavior."""
        stats = {}
        
        # Strategy distribution
        strategy_dist = self.switcher.get_strategy_distribution(self.agents)
        stats['strategy_distribution'] = strategy_dist
        
        # Switching statistics
        switch_stats = self.switcher.get_switch_statistics()
        stats['switching'] = switch_stats
        
        # Agent performance
        agent_pnls = [agent.state.pnl for agent in self.agents]
        stats['agent_pnl'] = {
            'mean': np.mean(agent_pnls),
            'std': np.std(agent_pnls),
            'min': np.min(agent_pnls),
            'max': np.max(agent_pnls)
        }
        
        return stats
    
    def save_results(self, output_path: str):
        """Save simulation results to file."""
        import os
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save main results
        df = pd.DataFrame(self.simulation_data)
        df.to_csv(output_path, index=False)
        
        # Save agent statistics
        stats = self.get_agent_statistics()
        stats_path = output_path.replace('.csv', '_stats.json')
        import json
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")


def run_simulation(config_path: str, output_path: str) -> pd.DataFrame:
    """
    Run a simulation with given configuration.
    
    Args:
        config_path: Path to configuration file
        output_path: Path to save results
        
    Returns:
        Simulation results DataFrame
    """
    # Load configuration
    config = SimulationConfig.from_yaml(config_path)
    
    # Create and run simulator
    simulator = MarketSimulator(config)
    results = simulator.run_simulation()
    
    # Save results
    simulator.save_results(output_path)
    
    return results
