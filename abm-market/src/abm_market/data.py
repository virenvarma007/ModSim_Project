"""
Data loading and cleaning utilities for market data.
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_daily(symbols: List[str], data_path: str = "data/daily_ohlcv_crsp.csv") -> pd.DataFrame:
    """
    Load daily OHLCV data for specified symbols.
    
    Args:
        symbols: List of ticker symbols to load
        data_path: Path to the daily OHLCV CSV file
        
    Returns:
        DataFrame with DatetimeIndex and computed returns/volatility
    """
    try:
        # Load the data
        df = pd.read_csv(data_path)
        
        # Filter to specified symbols
        df = df[df['ticker'].isin(symbols)].copy()
        
        # Convert date to datetime and set as index
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date').sort_index()
        
        # Compute log returns for both close and adj_close
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['adj_log_returns'] = np.log(df['adj_close'] / df['adj_close'].shift(1))
        
        # Compute realized volatility (rolling)
        df['realized_vol'] = df['log_returns'].rolling(window=20).std() * np.sqrt(252)
        
        # Add business day calendar alignment
        df['is_business_day'] = df.index.to_series().dt.dayofweek < 5
        
        logger.info(f"Loaded daily data for {len(symbols)} symbols: {symbols}")
        return df
        
    except FileNotFoundError:
        logger.warning(f"Daily data file not found at {data_path}, creating synthetic data")
        return _create_synthetic_daily_data(symbols)


def load_rf(data_path: str = "data/riskfree_daily_ff.csv") -> pd.Series:
    """
    Load risk-free rate data.
    
    Args:
        data_path: Path to the risk-free rate CSV file
        
    Returns:
        Series with DatetimeIndex containing risk-free rates (already in decimal form)
    """
    try:
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
        rf_series = df.set_index('date')['rf'].sort_index()
        
        logger.info("Loaded risk-free rate data")
        return rf_series
        
    except FileNotFoundError:
        logger.warning(f"Risk-free rate file not found at {data_path}, using synthetic data")
        return _create_synthetic_rf_data()


def load_intraday(symbols: List[str], start: str, end: str, 
                  data_path: str = "data/intraday_1min_taq_trades.csv") -> pd.DataFrame:
    """
    Load intraday data with graceful fallback to empty DataFrame.
    
    Args:
        symbols: List of ticker symbols
        start: Start date string
        end: End date string
        data_path: Path to intraday data file
        
    Returns:
        DataFrame with intraday data or empty DataFrame if file not found
    """
    try:
        df = pd.read_csv(data_path)
        
        # Filter by symbols and date range
        df = df[df['ticker'].isin(symbols)].copy()
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df[(df['datetime'] >= start) & (df['datetime'] <= end)]
        
        logger.info(f"Loaded intraday data for {len(symbols)} symbols")
        return df
        
    except FileNotFoundError:
        logger.warning(f"Intraday data file not found at {data_path}, returning empty DataFrame")
        return pd.DataFrame()


def _create_synthetic_daily_data(symbols: List[str]) -> pd.DataFrame:
    """Create synthetic daily data for testing."""
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    data = []
    
    for symbol in symbols:
        # Generate synthetic price series
        np.random.seed(hash(symbol) % 2**32)
        returns = np.random.normal(0.0005, 0.02, len(dates))  # ~1% daily return, 2% vol
        prices = 100 * np.exp(np.cumsum(returns))
        
        for i, date in enumerate(dates):
            data.append({
                'ticker': symbol,
                'open': prices[i] * (1 + np.random.normal(0, 0.001)),
                'high': prices[i] * (1 + abs(np.random.normal(0, 0.01))),
                'low': prices[i] * (1 - abs(np.random.normal(0, 0.01))),
                'close': prices[i],
                'adj_close': prices[i],
                'volume': np.random.randint(1000000, 10000000)
            })
    
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    
    # Add computed fields
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    df['adj_log_returns'] = df['log_returns']
    df['realized_vol'] = df['log_returns'].rolling(window=20).std() * np.sqrt(252)
    df['is_business_day'] = df.index.to_series().dt.dayofweek < 5
    
    return df


def _create_synthetic_rf_data() -> pd.Series:
    """Create synthetic risk-free rate data."""
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    rf_rates = np.random.normal(0.02, 0.005, len(dates))  # ~2% annual rate
    return pd.Series(rf_rates, index=dates, name='rf')


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean market data by removing outliers and handling missing values.
    
    Args:
        df: Input DataFrame with market data
        
    Returns:
        Cleaned DataFrame
    """
    # Remove extreme outliers (beyond 5 standard deviations)
    for col in ['log_returns', 'adj_log_returns']:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            df = df[abs(df[col] - mean_val) < 5 * std_val]
    
    # Forward fill missing values
    df = df.fillna(method='ffill')
    
    # Remove any remaining NaN values
    df = df.dropna()
    
    logger.info(f"Cleaned data: {len(df)} rows remaining")
    return df


def align_data_to_business_days(df: pd.DataFrame) -> pd.DataFrame:
    """
    Align data to business days only.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with only business days
    """
    if 'is_business_day' in df.columns:
        return df[df['is_business_day']].copy()
    else:
        # Filter to weekdays only
        return df[df.index.weekday < 5].copy()
