"""
Validation module for comparing simulated vs real market data stylized facts.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
import logging

from .data import load_daily, load_rf
from .stats_utils import compute_stylized_facts, compare_stylized_facts

logger = logging.getLogger(__name__)


class MarketValidator:
    """
    Validates simulated market data against real market stylized facts.
    """
    
    def __init__(self, real_data_path: str, rf_data_path: str):
        """
        Initialize validator.
        
        Args:
            real_data_path: Path to real market data CSV
            rf_data_path: Path to risk-free rate data CSV
        """
        self.real_data_path = real_data_path
        self.rf_data_path = rf_data_path
        
        # Load real data
        self.real_data = None
        self.rf_data = None
        self._load_real_data()
    
    def _load_real_data(self):
        """Load real market data."""
        try:
            # Load daily data for SPY
            self.real_data = load_daily(['SPY'], self.real_data_path)
            
            # Load risk-free rate
            self.rf_data = load_rf(self.rf_data_path)
            
            logger.info("Loaded real market data for validation")
            
        except Exception as e:
            logger.warning(f"Failed to load real data: {e}")
            self.real_data = None
            self.rf_data = None
    
    def validate_simulation(self, sim_data: pd.DataFrame, 
                           symbol: str = 'SPY') -> Dict[str, Any]:
        """
        Validate simulation results against real data.
        
        Args:
            sim_data: Simulated market data
            symbol: Symbol to validate against
            
        Returns:
            Validation results dictionary
        """
        if self.real_data is None:
            logger.warning("No real data available for validation")
            return self._create_synthetic_validation(sim_data)
        
        # Filter real data to symbol
        real_symbol_data = self.real_data[self.real_data['ticker'] == symbol].copy()
        
        if real_symbol_data.empty:
            logger.warning(f"No real data found for symbol {symbol}")
            return self._create_synthetic_validation(sim_data)
        
        # Align data lengths
        min_length = min(len(sim_data), len(real_symbol_data))
        sim_aligned = sim_data.iloc[:min_length].copy()
        real_aligned = real_symbol_data.iloc[:min_length].copy()
        
        # Compute stylized facts for both datasets
        real_facts = self._compute_real_stylized_facts(real_aligned)
        sim_facts = self._compute_sim_stylized_facts(sim_aligned)
        
        # Compare facts
        comparison = compare_stylized_facts(real_facts, sim_facts)
        
        # Compute validation metrics
        validation_results = {
            'real_facts': real_facts,
            'sim_facts': sim_facts,
            'comparison': comparison,
            'validation_score': self._compute_validation_score(comparison),
            'data_length': min_length
        }
        
        return validation_results
    
    def _compute_real_stylized_facts(self, real_data: pd.DataFrame) -> Dict[str, float]:
        """Compute stylized facts for real data."""
        # Use log returns from real data
        returns = real_data['log_returns'].dropna()
        volume = real_data['volume'] if 'volume' in real_data.columns else None
        
        return compute_stylized_facts(returns, volume)
    
    def _compute_sim_stylized_facts(self, sim_data: pd.DataFrame) -> Dict[str, float]:
        """Compute stylized facts for simulated data."""
        # Use returns from simulation
        if 'returns' in sim_data.columns:
            returns = sim_data['returns'].dropna()
        else:
            # Compute returns from midprice
            returns = np.log(sim_data['midprice'] / sim_data['midprice'].shift(1)).dropna()
        
        volume = sim_data['volume'] if 'volume' in sim_data.columns else None
        
        return compute_stylized_facts(returns, volume)
    
    def _compute_validation_score(self, comparison: pd.DataFrame) -> float:
        """
        Compute overall validation score.
        
        Args:
            comparison: DataFrame with real vs sim comparison
            
        Returns:
            Validation score (0-1, higher is better)
        """
        # Weight different metrics
        weights = {
            'hill_tail_index': 0.2,
            'vol_clustering': 0.2,
            'ljung_box_pvalue': 0.1,
            'ret_autocorr_lag1': 0.1,
            'acf_abs_lag1': 0.2,
            'vol_vol_corr': 0.1,
            'max_drawdown': 0.1
        }
        
        total_score = 0.0
        total_weight = 0.0
        
        for metric, weight in weights.items():
            if metric in comparison.index:
                # Compute relative error
                real_val = comparison.loc[metric, 'real']
                sim_val = comparison.loc[metric, 'sim']
                
                if not np.isnan(real_val) and not np.isnan(sim_val) and real_val != 0:
                    relative_error = abs(sim_val - real_val) / abs(real_val)
                    # Convert to score (0-1, higher is better)
                    score = max(0, 1 - relative_error)
                    total_score += weight * score
                    total_weight += weight
        
        return total_score / total_weight if total_weight > 0 else 0.0
    
    def _create_synthetic_validation(self, sim_data: pd.DataFrame) -> Dict[str, Any]:
        """Create synthetic validation when real data is unavailable."""
        logger.info("Creating synthetic validation (no real data available)")
        
        # Compute stylized facts for simulation
        sim_facts = self._compute_sim_stylized_facts(sim_data)
        
        # Create synthetic "real" facts (typical market values)
        real_facts = {
            'mean_return': 0.0005,
            'std_return': 0.02,
            'skewness': -0.1,
            'kurtosis': 5.0,
            'hill_tail_index': 3.0,
            'vol_clustering': 0.3,
            'ljung_box_stat': 15.0,
            'ljung_box_pvalue': 0.05,
            'ret_autocorr_lag1': 0.0,
            'acf_abs_lag1': 0.2,
            'max_drawdown': -0.2,
            'vol_vol_corr': 0.6
        }
        
        comparison = compare_stylized_facts(real_facts, sim_facts)
        
        return {
            'real_facts': real_facts,
            'sim_facts': sim_facts,
            'comparison': comparison,
            'validation_score': 0.5,  # Neutral score
            'data_length': len(sim_data),
            'synthetic': True
        }
    
    def generate_validation_report(self, validation_results: Dict[str, Any]) -> str:
        """
        Generate a markdown validation report.
        
        Args:
            validation_results: Results from validation
            
        Returns:
            Markdown report string
        """
        report = []
        report.append("# Market Simulation Validation Report")
        report.append("")
        
        # Basic info
        report.append(f"**Data Length:** {validation_results['data_length']} observations")
        report.append(f"**Validation Score:** {validation_results['validation_score']:.3f}")
        report.append("")
        
        # Comparison table
        if 'comparison' in validation_results:
            comparison = validation_results['comparison']
            report.append("## Stylized Facts Comparison")
            report.append("")
            report.append("| Metric | Real | Simulated | Difference | % Difference |")
            report.append("|--------|------|-----------|------------|--------------|")
            
            for metric in comparison.index:
                real_val = comparison.loc[metric, 'real']
                sim_val = comparison.loc[metric, 'sim']
                diff = comparison.loc[metric, 'diff']
                diff_pct = comparison.loc[metric, 'diff_pct']
                
                report.append(f"| {metric} | {real_val:.4f} | {sim_val:.4f} | {diff:.4f} | {diff_pct:.1f}% |")
        
        report.append("")
        report.append("## Interpretation")
        report.append("")
        report.append("- **Validation Score:** 0-1 scale, higher is better")
        report.append("- **Hill Tail Index:** Lower values indicate heavier tails")
        report.append("- **Volatility Clustering:** Higher values indicate more clustering")
        report.append("- **Ljung-Box p-value:** Lower values indicate more autocorrelation")
        report.append("- **Return Autocorr:** Should be close to 0 for efficient markets")
        
        return "\n".join(report)
    
    def save_validation_results(self, validation_results: Dict[str, Any], 
                               output_path: str):
        """
        Save validation results to files.
        
        Args:
            validation_results: Validation results
            output_path: Base path for output files
        """
        import os
        import json
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save comparison table
        if 'comparison' in validation_results:
            comparison_path = output_path.replace('.csv', '_comparison.csv')
            validation_results['comparison'].to_csv(comparison_path)
        
        # Save detailed results
        results_path = output_path.replace('.csv', '_validation.json')
        with open(results_path, 'w') as f:
            json.dump(validation_results, f, indent=2, default=str)
        
        # Save markdown report
        report_path = output_path.replace('.csv', '_report.md')
        report = self.generate_validation_report(validation_results)
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Validation results saved to {output_path}")


def validate_simulation(sim_data_path: str, real_data_path: str, 
                       output_path: str, symbol: str = 'SPY') -> Dict[str, Any]:
    """
    Validate a simulation against real data.
    
    Args:
        sim_data_path: Path to simulation results
        real_data_path: Path to real market data
        output_path: Path to save validation results
        symbol: Symbol to validate against
        
    Returns:
        Validation results
    """
    # Load simulation data
    sim_data = pd.read_csv(sim_data_path)
    
    # Create validator
    validator = MarketValidator(real_data_path, "data/riskfree_daily_ff.csv")
    
    # Run validation
    results = validator.validate_simulation(sim_data, symbol)
    
    # Save results
    validator.save_validation_results(results, output_path)
    
    return results
