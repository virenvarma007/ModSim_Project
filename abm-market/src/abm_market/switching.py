"""
Payoff-based strategy switching mechanism.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

from .agents import BaseAgent, ChartistAgent, FundamentalistAgent

logger = logging.getLogger(__name__)


@dataclass
class StrategyPerformance:
    """Track performance of different strategies."""
    strategy: str
    total_pnl: float
    recent_pnl: float  # P&L over recent period
    n_agents: int
    avg_pnl: float


class StrategySwitcher:
    """
    Manages payoff-based strategy switching between agents.
    
    Agents switch strategies based on:
    1. Payoff comparison (softmax with temperature)
    2. Social influence (copying neighbors)
    """
    
    def __init__(self, tau: int = 300, temperature: float = 2.5, 
                 social_copy_prob: float = 0.02):
        """
        Initialize strategy switcher.
        
        Args:
            tau: Switching evaluation period
            temperature: Softmax temperature (lower = more deterministic)
            social_copy_prob: Probability of social copying
        """
        self.tau = tau
        self.temperature = temperature
        self.social_copy_prob = social_copy_prob
        
        # Track strategy performance
        self.strategy_performance: Dict[str, StrategyPerformance] = {}
        self.switch_history = []
        
        # Social network (simple random connections)
        self.social_network: Dict[int, List[int]] = {}
    
    def initialize_social_network(self, agents: List[BaseAgent], 
                                 avg_connections: int = 5):
        """
        Initialize social network with random connections.
        
        Args:
            agents: List of all agents
            avg_connections: Average number of connections per agent
        """
        n_agents = len(agents)
        self.social_network = {i: [] for i in range(n_agents)}
        
        # Create random connections
        for agent_id in range(n_agents):
            n_connections = np.random.poisson(avg_connections)
            connections = np.random.choice(
                [i for i in range(n_agents) if i != agent_id],
                size=min(n_connections, n_agents - 1),
                replace=False
            )
            self.social_network[agent_id] = connections.tolist()
        
        logger.info(f"Initialized social network with {avg_connections} avg connections")
    
    def update_strategy_performance(self, agents: List[BaseAgent]):
        """
        Update performance metrics for each strategy.
        
        Args:
            agents: List of all agents
        """
        # Group agents by strategy
        strategy_groups = {}
        for agent in agents:
            strategy = agent.state.strategy
            if strategy not in strategy_groups:
                strategy_groups[strategy] = []
            strategy_groups[strategy].append(agent)
        
        # Calculate performance metrics
        for strategy, strategy_agents in strategy_groups.items():
            if not strategy_agents:
                continue
            
            # Total P&L
            total_pnl = sum(agent.state.pnl for agent in strategy_agents)
            
            # Recent P&L (last tau steps)
            recent_pnls = []
            for agent in strategy_agents:
                if len(agent.pnl_history) >= self.tau:
                    recent_pnl = agent.pnl_history[-1] - agent.pnl_history[-self.tau]
                    recent_pnls.append(recent_pnl)
                else:
                    recent_pnls.append(agent.state.pnl)
            
            recent_pnl = np.mean(recent_pnls) if recent_pnls else 0.0
            avg_pnl = total_pnl / len(strategy_agents) if strategy_agents else 0.0
            
            self.strategy_performance[strategy] = StrategyPerformance(
                strategy=strategy,
                total_pnl=total_pnl,
                recent_pnl=recent_pnl,
                n_agents=len(strategy_agents),
                avg_pnl=avg_pnl
            )
    
    def compute_switch_probabilities(self) -> Dict[str, float]:
        """
        Compute switching probabilities using softmax.
        
        Returns:
            Dictionary mapping strategy to switch probability
        """
        if len(self.strategy_performance) < 2:
            return {}
        
        # Get recent P&L for each strategy
        payoffs = {strategy: perf.recent_pnl for strategy, perf in self.strategy_performance.items()}
        
        # Compute softmax probabilities
        payoff_values = list(payoffs.values())
        max_payoff = max(payoff_values)
        
        # Normalize and apply softmax
        exp_payoffs = np.exp((np.array(payoff_values) - max_payoff) / self.temperature)
        probabilities = exp_payoffs / np.sum(exp_payoffs)
        
        # Create probability dictionary
        switch_probs = {}
        for i, strategy in enumerate(payoffs.keys()):
            switch_probs[strategy] = probabilities[i]
        
        return switch_probs
    
    def should_switch(self, agent: BaseAgent, step: int) -> bool:
        """
        Determine if an agent should switch strategies.
        
        Args:
            agent: Agent to evaluate
            step: Current simulation step
            
        Returns:
            True if agent should switch
        """
        # Only switch every tau steps
        if step % self.tau != 0:
            return False
        
        # Social copying
        if np.random.random() < self.social_copy_prob:
            return self._social_copy(agent)
        
        # Payoff-based switching
        return self._payoff_based_switch(agent)
    
    def _social_copy(self, agent: BaseAgent) -> bool:
        """
        Social copying mechanism.
        
        Args:
            agent: Agent to evaluate
            
        Returns:
            True if agent should switch due to social influence
        """
        if agent.agent_id not in self.social_network:
            return False
        
        # Get neighbors
        neighbors = self.social_network[agent.agent_id]
        if not neighbors:
            return False
        
        # Find neighbors with different strategies
        different_strategies = []
        for neighbor_id in neighbors:
            # This would need access to all agents - simplified for now
            # In practice, we'd need to pass the agents list
            pass
        
        return False  # Simplified for now
    
    def _payoff_based_switch(self, agent: BaseAgent) -> bool:
        """
        Payoff-based switching using softmax.
        
        Args:
            agent: Agent to evaluate
            
        Returns:
            True if agent should switch
        """
        switch_probs = self.compute_switch_probabilities()
        if not switch_probs:
            return False
        
        # Get probability of switching to other strategies
        current_strategy = agent.state.strategy
        other_strategies = [s for s in switch_probs.keys() if s != current_strategy]
        
        if not other_strategies:
            return False
        
        # Probability of switching to any other strategy
        switch_prob = sum(switch_probs[s] for s in other_strategies)
        
        return np.random.random() < switch_prob
    
    def switch_agent_strategy(self, agent: BaseAgent, new_strategy: str, 
                             config: Dict[str, any]) -> BaseAgent:
        """
        Switch an agent's strategy.
        
        Args:
            agent: Agent to switch
            new_strategy: New strategy type
            config: Configuration for new strategy
            
        Returns:
            New agent instance with switched strategy
        """
        from .agents import AgentFactory
        
        # Extract the correct config for the new strategy
        if new_strategy == 'chartist' or new_strategy == 'ChartistAgent':
            strategy_config = config.get('chartist', {})
        elif new_strategy == 'fundamentalist' or new_strategy == 'FundamentalistAgent':
            strategy_config = config.get('fundamentalist', {})
        elif new_strategy == 'market_maker' or new_strategy == 'MarketMakerAgent':
            strategy_config = config.get('market_maker', {})
        else:
            strategy_config = {}
        
        # Create new agent with same ID and state
        new_agent = AgentFactory.create_agent(new_strategy, agent.agent_id, strategy_config)
        
        # Preserve some state
        new_agent.state.cash = agent.state.cash
        new_agent.state.inventory = agent.state.inventory
        new_agent.state.pnl = agent.state.pnl
        
        # Record switch
        self.switch_history.append({
            'agent_id': agent.agent_id,
            'old_strategy': agent.state.strategy,
            'new_strategy': new_strategy,
            'step': len(agent.pnl_history)
        })
        
        logger.debug(f"Agent {agent.agent_id} switched from {agent.state.strategy} to {new_strategy}")
        
        return new_agent
    
    def get_switch_statistics(self) -> Dict[str, any]:
        """
        Get statistics about strategy switching.
        
        Returns:
            Dictionary with switching statistics
        """
        if not self.switch_history:
            return {}
        
        # Count switches by strategy
        switch_counts = {}
        for switch in self.switch_history:
            old_strategy = switch['old_strategy']
            new_strategy = switch['new_strategy']
            
            key = f"{old_strategy}_to_{new_strategy}"
            switch_counts[key] = switch_counts.get(key, 0) + 1
        
        return {
            'total_switches': len(self.switch_history),
            'switch_counts': switch_counts,
            'avg_switches_per_agent': len(self.switch_history) / len(self.social_network)
        }
    
    def get_strategy_distribution(self, agents: List[BaseAgent]) -> Dict[str, int]:
        """
        Get current distribution of strategies.
        
        Args:
            agents: List of all agents
            
        Returns:
            Dictionary mapping strategy to count
        """
        distribution = {}
        for agent in agents:
            strategy = agent.state.strategy
            distribution[strategy] = distribution.get(strategy, 0) + 1
        
        return distribution
