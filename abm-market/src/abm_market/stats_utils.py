"""
Statistical utilities for computing stylized facts and market statistics.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
import logging

logger = logging.getLogger(__name__)


def log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns from price series.
    
    Args:
        prices: Price series
        
    Returns:
        Log returns series
    """
    return np.log(prices / prices.shift(1)).dropna()


def hill_tail_index(x: np.ndarray, quantile: float = 0.95) -> float:
    """
    Compute Hill tail index for heavy-tailed distributions.
    
    Args:
        x: Data array
        quantile: Quantile threshold for tail estimation
        
    Returns:
        Hill tail index (lower = heavier tails)
    """
    # Sort absolute values
    abs_x = np.abs(x)
    abs_x_sorted = np.sort(abs_x)[::-1]  # Descending order
    
    # Find threshold
    n = len(abs_x)
    k = int(n * (1 - quantile))
    k = max(1, k)  # Ensure at least 1 observation
    
    if k >= n:
        return np.nan
    
    # Hill estimator
    log_ratios = np.log(abs_x_sorted[:k] / abs_x_sorted[k])
    hill_index = 1.0 / np.mean(log_ratios) if len(log_ratios) > 0 else np.nan
    
    return hill_index


def acf_abs(returns: pd.Series, lags: int = 50) -> np.ndarray:
    """
    Compute autocorrelation function of absolute returns.
    
    Args:
        returns: Returns series
        lags: Number of lags to compute
        
    Returns:
        ACF values
    """
    abs_returns = np.abs(returns)
    return np.array([abs_returns.autocorr(lag=lag) for lag in range(1, lags + 1)])


def ljung_box(x: pd.Series, lags: int = 20) -> Tuple[float, float]:
    """
    Compute Ljung-Box test statistic and p-value.
    
    Args:
        x: Time series
        lags: Number of lags for the test
        
    Returns:
        Tuple of (statistic, p-value)
    """
    try:
        result = acorr_ljungbox(x, lags=lags, return_df=False)
        return result[0][-1], result[1][-1]  # Last lag values
    except Exception as e:
        logger.warning(f"Ljung-Box test failed: {e}")
        return np.nan, np.nan


def drawdowns(series: pd.Series) -> pd.Series:
    """
    Compute drawdowns from a price or cumulative return series.
    
    Args:
        series: Price or cumulative return series
        
    Returns:
        Drawdown series (negative values)
    """
    # Compute running maximum
    running_max = series.expanding().max()
    
    # Compute drawdowns
    drawdowns = series - running_max
    
    return drawdowns


def max_drawdown(series: pd.Series) -> float:
    """
    Compute maximum drawdown.
    
    Args:
        series: Price or cumulative return series
        
    Returns:
        Maximum drawdown (negative value)
    """
    dd = drawdowns(series)
    return dd.min()


def volatility_clustering(returns: pd.Series, lags: int = 20) -> float:
    """
    Measure volatility clustering using ACF of squared returns.
    
    Args:
        returns: Returns series
        lags: Number of lags for ACF
        
    Returns:
        Average ACF of squared returns
    """
    squared_returns = returns ** 2
    acf_values = acf_abs(squared_returns, lags=lags)
    return np.mean(acf_values)


def volume_volatility_correlation(volume: pd.Series, returns: pd.Series) -> float:
    """
    Compute correlation between volume and volatility.
    
    Args:
        volume: Volume series
        returns: Returns series
        
    Returns:
        Correlation coefficient
    """
    # Align series
    common_index = volume.index.intersection(returns.index)
    vol_aligned = volume.loc[common_index]
    ret_aligned = returns.loc[common_index]
    
    # Compute rolling volatility
    vol_vol = ret_aligned.rolling(window=20).std()
    
    # Compute correlation
    correlation = vol_aligned.corr(vol_vol)
    
    return correlation if not np.isnan(correlation) else 0.0


def compute_stylized_facts(returns: pd.Series, volume: Optional[pd.Series] = None) -> dict:
    """
    Compute comprehensive stylized facts for a returns series.
    
    Args:
        returns: Returns series
        volume: Optional volume series
        
    Returns:
        Dictionary of stylized facts
    """
    facts = {}
    
    # Basic statistics
    facts['mean_return'] = returns.mean()
    facts['std_return'] = returns.std()
    facts['skewness'] = returns.skew()
    facts['kurtosis'] = returns.kurtosis()
    
    # Heavy tails
    facts['hill_tail_index'] = hill_tail_index(returns.values)
    
    # Volatility clustering
    facts['vol_clustering'] = volatility_clustering(returns)
    
    # Ljung-Box test for autocorrelation
    lb_stat, lb_pvalue = ljung_box(returns, lags=20)
    facts['ljung_box_stat'] = lb_stat
    facts['ljung_box_pvalue'] = lb_pvalue
    
    # Return autocorrelation (should be close to 0)
    facts['ret_autocorr_lag1'] = returns.autocorr(lag=1)
    
    # ACF of absolute returns
    acf_abs_vals = acf_abs(returns, lags=20)
    facts['acf_abs_lag1'] = acf_abs_vals[0] if len(acf_abs_vals) > 0 else np.nan
    
    # Drawdowns
    cumulative_returns = (1 + returns).cumprod()
    facts['max_drawdown'] = max_drawdown(cumulative_returns)
    
    # Volume-volatility correlation
    if volume is not None:
        facts['vol_vol_corr'] = volume_volatility_correlation(volume, returns)
    else:
        facts['vol_vol_corr'] = np.nan
    
    return facts


def compare_stylized_facts(real_facts: dict, sim_facts: dict) -> pd.DataFrame:
    """
    Compare stylized facts between real and simulated data.
    
    Args:
        real_facts: Stylized facts from real data
        sim_facts: Stylized facts from simulated data
        
    Returns:
        DataFrame with comparison
    """
    # Create comparison DataFrame
    facts_names = list(real_facts.keys())
    comparison = pd.DataFrame({
        'real': [real_facts.get(name, np.nan) for name in facts_names],
        'sim': [sim_facts.get(name, np.nan) for name in facts_names]
    }, index=facts_names)
    
    # Compute differences
    comparison['diff'] = comparison['sim'] - comparison['real']
    comparison['diff_pct'] = (comparison['diff'] / comparison['real']) * 100
    
    return comparison


def compute_rolling_statistics(returns: pd.Series, window: int = 252) -> pd.DataFrame:
    """
    Compute rolling statistics for time-varying analysis.
    
    Args:
        returns: Returns series
        window: Rolling window size
        
    Returns:
        DataFrame with rolling statistics
    """
    rolling_stats = pd.DataFrame(index=returns.index)
    
    # Rolling volatility
    rolling_stats['volatility'] = returns.rolling(window=window).std() * np.sqrt(252)
    
    # Rolling skewness and kurtosis
    rolling_stats['skewness'] = returns.rolling(window=window).skew()
    rolling_stats['kurtosis'] = returns.rolling(window=window).kurt()
    
    # Rolling drawdowns
    cumulative = (1 + returns).cumprod()
    rolling_max = cumulative.rolling(window=window).max()
    rolling_stats['drawdown'] = (cumulative - rolling_max) / rolling_max
    
    return rolling_stats.dropna()
