"""
Plotting utilities for market simulation results.
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List
import seaborn as sns
from pathlib import Path
import logging

from .stats_utils import compute_rolling_statistics, acf_abs, drawdowns

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class MarketPlotter:
    """
    Plotting utilities for market simulation results.
    """
    
    def __init__(self, figsize: tuple = (12, 8)):
        """
        Initialize plotter.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        self.output_dir = None
    
    def set_output_directory(self, output_dir: str):
        """Set output directory for saving plots."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_price_series(self, data: pd.DataFrame, 
                          title: str = "Price Series", 
                          save_name: Optional[str] = None):
        """
        Plot price series and fundamental value.
        
        Args:
            data: Simulation data with midprice and fundamental_value columns
            title: Plot title
            save_name: Name for saving plot
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, sharex=True)
        
        # Price series
        ax1.plot(data.index, data['midprice'], label='Mid Price', alpha=0.8)
        if 'fundamental_value' in data.columns:
            ax1.plot(data.index, data['fundamental_value'], label='Fundamental Value', alpha=0.8)
        ax1.set_ylabel('Price')
        ax1.set_title(title)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Spread
        if 'spread' in data.columns:
            ax2.plot(data.index, data['spread'], label='Bid-Ask Spread', alpha=0.8)
            ax2.set_ylabel('Spread')
            ax2.set_xlabel('Step')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_returns_analysis(self, data: pd.DataFrame, 
                             title: str = "Returns Analysis",
                             save_name: Optional[str] = None):
        """
        Plot returns analysis including distribution and autocorrelation.
        
        Args:
            data: Simulation data with returns column
            title: Plot title
            save_name: Name for saving plot
        """
        if 'returns' not in data.columns:
            logger.warning("No returns column found in data")
            return
        
        returns = data['returns'].dropna()
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Returns time series
        ax1.plot(returns.index, returns, alpha=0.7)
        ax1.set_title('Returns Time Series')
        ax1.set_ylabel('Returns')
        ax1.grid(True, alpha=0.3)
        
        # Returns histogram
        ax2.hist(returns, bins=50, density=True, alpha=0.7, edgecolor='black')
        ax2.axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
        ax2.axvline(returns.std(), color='orange', linestyle='--', label=f'Std: {returns.std():.4f}')
        ax2.set_title('Returns Distribution')
        ax2.set_xlabel('Returns')
        ax2.set_ylabel('Density')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # ACF of returns
        from statsmodels.tsa.stattools import acf
        acf_vals = acf(returns, nlags=20)
        ax3.plot(range(len(acf_vals)), acf_vals, 'o-')
        ax3.axhline(0, color='black', linestyle='-', alpha=0.3)
        ax3.axhline(0.05, color='red', linestyle='--', alpha=0.5, label='95% CI')
        ax3.axhline(-0.05, color='red', linestyle='--', alpha=0.5)
        ax3.set_title('ACF of Returns')
        ax3.set_xlabel('Lag')
        ax3.set_ylabel('ACF')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # ACF of absolute returns
        abs_returns = np.abs(returns)
        acf_abs_vals = acf(abs_returns, nlags=20)
        ax4.plot(range(len(acf_abs_vals)), acf_abs_vals, 'o-', color='orange')
        ax4.axhline(0, color='black', linestyle='-', alpha=0.3)
        ax4.set_title('ACF of Absolute Returns')
        ax4.set_xlabel('Lag')
        ax4.set_ylabel('ACF')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_volume_analysis(self, data: pd.DataFrame,
                            title: str = "Volume Analysis",
                            save_name: Optional[str] = None):
        """
        Plot volume analysis.
        
        Args:
            data: Simulation data with volume column
            title: Plot title
            save_name: Name for saving plot
        """
        if 'volume' not in data.columns:
            logger.warning("No volume column found in data")
            return
        
        volume = data['volume'].dropna()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Volume time series
        ax1.plot(volume.index, volume, alpha=0.7)
        ax1.set_title('Volume Time Series')
        ax1.set_ylabel('Volume')
        ax1.set_xlabel('Step')
        ax1.grid(True, alpha=0.3)
        
        # Volume distribution
        ax2.hist(volume, bins=50, density=True, alpha=0.7, edgecolor='black')
        ax2.axvline(volume.mean(), color='red', linestyle='--', label=f'Mean: {volume.mean():.0f}')
        ax2.set_title('Volume Distribution')
        ax2.set_xlabel('Volume')
        ax2.set_ylabel('Density')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_drawdowns(self, data: pd.DataFrame,
                      title: str = "Drawdown Analysis",
                      save_name: Optional[str] = None):
        """
        Plot drawdown analysis.
        
        Args:
            data: Simulation data with midprice column
            title: Plot title
            save_name: Name for saving plot
        """
        if 'midprice' not in data.columns:
            logger.warning("No midprice column found in data")
            return
        
        # Compute cumulative returns and drawdowns
        cumulative_returns = (1 + data['midprice'].pct_change()).cumprod()
        dd = drawdowns(cumulative_returns)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
        
        # Cumulative returns
        ax1.plot(cumulative_returns.index, cumulative_returns, label='Cumulative Returns')
        ax1.set_title('Cumulative Returns')
        ax1.set_ylabel('Cumulative Returns')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Drawdowns
        ax2.fill_between(dd.index, dd, 0, alpha=0.7, color='red')
        ax2.plot(dd.index, dd, color='darkred', linewidth=1)
        ax2.set_title('Drawdowns')
        ax2.set_ylabel('Drawdown')
        ax2.set_xlabel('Step')
        ax2.grid(True, alpha=0.3)
        
        # Add max drawdown line
        max_dd = dd.min()
        ax2.axhline(max_dd, color='black', linestyle='--', 
                   label=f'Max Drawdown: {max_dd:.3f}')
        ax2.legend()
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_spread_analysis(self, data: pd.DataFrame,
                           title: str = "Spread Analysis",
                           save_name: Optional[str] = None):
        """
        Plot bid-ask spread analysis.
        
        Args:
            data: Simulation data with spread column
            title: Plot title
            save_name: Name for saving plot
        """
        if 'spread' not in data.columns:
            logger.warning("No spread column found in data")
            return
        
        spread = data['spread'].dropna()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Spread time series
        ax1.plot(spread.index, spread, alpha=0.7)
        ax1.set_title('Bid-Ask Spread Time Series')
        ax1.set_ylabel('Spread')
        ax1.set_xlabel('Step')
        ax1.grid(True, alpha=0.3)
        
        # Spread distribution
        ax2.hist(spread, bins=50, density=True, alpha=0.7, edgecolor='black')
        ax2.axvline(spread.mean(), color='red', linestyle='--', 
                   label=f'Mean: {spread.mean():.4f}')
        ax2.set_title('Spread Distribution')
        ax2.set_xlabel('Spread')
        ax2.set_ylabel('Density')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_rolling_statistics(self, data: pd.DataFrame,
                               window: int = 252,
                               title: str = "Rolling Statistics",
                               save_name: Optional[str] = None):
        """
        Plot rolling statistics.
        
        Args:
            data: Simulation data with returns column
            window: Rolling window size
            title: Plot title
            save_name: Name for saving plot
        """
        if 'returns' not in data.columns:
            logger.warning("No returns column found in data")
            return
        
        returns = data['returns'].dropna()
        rolling_stats = compute_rolling_statistics(returns, window)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Rolling volatility
        ax1.plot(rolling_stats.index, rolling_stats['volatility'], alpha=0.8)
        ax1.set_title(f'Rolling Volatility (window={window})')
        ax1.set_ylabel('Volatility')
        ax1.grid(True, alpha=0.3)
        
        # Rolling skewness
        ax2.plot(rolling_stats.index, rolling_stats['skewness'], alpha=0.8)
        ax2.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax2.set_title(f'Rolling Skewness (window={window})')
        ax2.set_ylabel('Skewness')
        ax2.grid(True, alpha=0.3)
        
        # Rolling kurtosis
        ax3.plot(rolling_stats.index, rolling_stats['kurtosis'], alpha=0.8)
        ax3.axhline(3, color='black', linestyle='--', alpha=0.5, label='Normal (3)')
        ax3.set_title(f'Rolling Kurtosis (window={window})')
        ax3.set_ylabel('Kurtosis')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Rolling drawdown
        ax4.plot(rolling_stats.index, rolling_stats['drawdown'], alpha=0.8, color='red')
        ax4.set_title(f'Rolling Drawdown (window={window})')
        ax4.set_ylabel('Drawdown')
        ax4.set_xlabel('Step')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_comparison(self, real_data: pd.DataFrame, sim_data: pd.DataFrame,
                       title: str = "Real vs Simulated Data Comparison",
                       save_name: Optional[str] = None):
        """
        Plot comparison between real and simulated data.
        
        Args:
            real_data: Real market data
            sim_data: Simulated data
            title: Plot title
            save_name: Name for saving plot
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Price comparison
        if 'close' in real_data.columns and 'midprice' in sim_data.columns:
            ax1.plot(real_data.index, real_data['close'], label='Real', alpha=0.8)
            ax1.plot(sim_data.index, sim_data['midprice'], label='Simulated', alpha=0.8)
            ax1.set_title('Price Comparison')
            ax1.set_ylabel('Price')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Returns comparison
        if 'log_returns' in real_data.columns and 'returns' in sim_data.columns:
            real_returns = real_data['log_returns'].dropna()
            sim_returns = sim_data['returns'].dropna()
            
            ax2.hist(real_returns, bins=50, alpha=0.5, label='Real', density=True)
            ax2.hist(sim_returns, bins=50, alpha=0.5, label='Simulated', density=True)
            ax2.set_title('Returns Distribution Comparison')
            ax2.set_xlabel('Returns')
            ax2.set_ylabel('Density')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Volatility comparison
        if 'realized_vol' in real_data.columns:
            ax3.plot(real_data.index, real_data['realized_vol'], label='Real', alpha=0.8)
            if 'returns' in sim_data.columns:
                sim_vol = sim_data['returns'].rolling(20).std() * np.sqrt(252)
                ax3.plot(sim_data.index, sim_vol, label='Simulated', alpha=0.8)
            ax3.set_title('Volatility Comparison')
            ax3.set_ylabel('Volatility')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Volume comparison
        if 'volume' in real_data.columns and 'volume' in sim_data.columns:
            ax4.plot(real_data.index, real_data['volume'], label='Real', alpha=0.8)
            ax4.plot(sim_data.index, sim_data['volume'], label='Simulated', alpha=0.8)
            ax4.set_title('Volume Comparison')
            ax4.set_ylabel('Volume')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.output_dir:
            plt.savefig(self.output_dir / f"{save_name}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_summary_plots(self, data: pd.DataFrame, output_dir: str):
        """
        Create a comprehensive set of summary plots.
        
        Args:
            data: Simulation data
            output_dir: Directory to save plots
        """
        self.set_output_directory(output_dir)
        
        # Create all plots
        self.plot_price_series(data, save_name="price_series")
        self.plot_returns_analysis(data, save_name="returns_analysis")
        self.plot_volume_analysis(data, save_name="volume_analysis")
        self.plot_drawdowns(data, save_name="drawdown_analysis")
        self.plot_spread_analysis(data, save_name="spread_analysis")
        self.plot_rolling_statistics(data, save_name="rolling_statistics")
        
        logger.info(f"Summary plots saved to {output_dir}")


def plot_simulation_results(data_path: str, output_dir: str):
    """
    Create plots for simulation results.
    
    Args:
        data_path: Path to simulation data CSV
        output_dir: Directory to save plots
    """
    # Load data
    data = pd.read_csv(data_path)
    
    # Create plotter
    plotter = MarketPlotter()
    
    # Create summary plots
    plotter.create_summary_plots(data, output_dir)
    
    logger.info(f"Plots created and saved to {output_dir}")
