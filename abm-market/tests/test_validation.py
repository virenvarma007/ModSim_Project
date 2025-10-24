"""
Tests for the validation module.
"""

import pytest
import pandas as pd
import numpy as np
from abm_market.validation import MarketValidator
from abm_market.stats_utils import compute_stylized_facts, compare_stylized_facts


class TestMarketValidator:
    """Test cases for MarketValidator class."""
    
    def test_validator_initialization(self):
        """Test validator initialization."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        assert validator.real_data_path == "data/daily_ohlcv_crsp.csv"
        assert validator.rf_data_path == "data/riskfree_daily_ff.csv"
    
    def test_compute_real_stylized_facts(self):
        """Test computing stylized facts for real data."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        # Create mock real data
        real_data = pd.DataFrame({
            'log_returns': np.random.normal(0, 0.02, 1000),
            'volume': np.random.randint(1000000, 10000000, 1000)
        })
        
        facts = validator._compute_real_stylized_facts(real_data)
        
        assert isinstance(facts, dict)
        assert 'mean_return' in facts
        assert 'std_return' in facts
        assert 'skewness' in facts
        assert 'kurtosis' in facts
        assert 'hill_tail_index' in facts
        assert 'vol_clustering' in facts
        assert 'ljung_box_stat' in facts
        assert 'ljung_box_pvalue' in facts
        assert 'ret_autocorr_lag1' in facts
        assert 'acf_abs_lag1' in facts
        assert 'max_drawdown' in facts
        assert 'vol_vol_corr' in facts
    
    def test_compute_sim_stylized_facts(self):
        """Test computing stylized facts for simulated data."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        # Create mock simulation data
        sim_data = pd.DataFrame({
            'returns': np.random.normal(0, 0.02, 1000),
            'volume': np.random.randint(1000000, 10000000, 1000)
        })
        
        facts = validator._compute_sim_stylized_facts(sim_data)
        
        assert isinstance(facts, dict)
        assert 'mean_return' in facts
        assert 'std_return' in facts
        assert 'skewness' in facts
        assert 'kurtosis' in facts
        assert 'hill_tail_index' in facts
        assert 'vol_clustering' in facts
        assert 'ljung_box_stat' in facts
        assert 'ljung_box_pvalue' in facts
        assert 'ret_autocorr_lag1' in facts
        assert 'acf_abs_lag1' in facts
        assert 'max_drawdown' in facts
        assert 'vol_vol_corr' in facts
    
    def test_compute_validation_score(self):
        """Test validation score computation."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        # Create mock comparison data
        comparison = pd.DataFrame({
            'real': [0.0, 0.02, -0.1, 5.0, 3.0, 0.3, 15.0, 0.05, 0.0, 0.2, -0.2, 0.6],
            'sim': [0.0, 0.02, -0.1, 5.0, 3.0, 0.3, 15.0, 0.05, 0.0, 0.2, -0.2, 0.6]
        }, index=['mean_return', 'std_return', 'skewness', 'kurtosis', 'hill_tail_index',
                  'vol_clustering', 'ljung_box_stat', 'ljung_box_pvalue', 'ret_autocorr_lag1',
                  'acf_abs_lag1', 'max_drawdown', 'vol_vol_corr'])
        
        score = validator._compute_validation_score(comparison)
        
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        assert score == 1.0  # Perfect match should give score of 1.0
    
    def test_create_synthetic_validation(self):
        """Test synthetic validation creation."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        # Create mock simulation data
        sim_data = pd.DataFrame({
            'returns': np.random.normal(0, 0.02, 1000),
            'volume': np.random.randint(1000000, 10000000, 1000)
        })
        
        results = validator._create_synthetic_validation(sim_data)
        
        assert isinstance(results, dict)
        assert 'real_facts' in results
        assert 'sim_facts' in results
        assert 'comparison' in results
        assert 'validation_score' in results
        assert 'data_length' in results
        assert 'synthetic' in results
        assert results['synthetic'] is True
    
    def test_generate_validation_report(self):
        """Test validation report generation."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        # Create mock validation results
        validation_results = {
            'data_length': 1000,
            'validation_score': 0.8,
            'comparison': pd.DataFrame({
                'real': [0.0, 0.02, -0.1, 5.0],
                'sim': [0.0, 0.02, -0.1, 5.0],
                'diff': [0.0, 0.0, 0.0, 0.0],
                'diff_pct': [0.0, 0.0, 0.0, 0.0]
            }, index=['mean_return', 'std_return', 'skewness', 'kurtosis'])
        }
        
        report = validator.generate_validation_report(validation_results)
        
        assert isinstance(report, str)
        assert 'Market Simulation Validation Report' in report
        assert 'Data Length: 1000' in report
        assert 'Validation Score: 0.8' in report
        assert 'Stylized Facts Comparison' in report
        assert 'Interpretation' in report
    
    def test_save_validation_results(self, tmp_path):
        """Test saving validation results."""
        validator = MarketValidator("data/daily_ohlcv_crsp.csv", "data/riskfree_daily_ff.csv")
        
        # Create mock validation results
        validation_results = {
            'data_length': 1000,
            'validation_score': 0.8,
            'comparison': pd.DataFrame({
                'real': [0.0, 0.02, -0.1, 5.0],
                'sim': [0.0, 0.02, -0.1, 5.0],
                'diff': [0.0, 0.0, 0.0, 0.0],
                'diff_pct': [0.0, 0.0, 0.0, 0.0]
            }, index=['mean_return', 'std_return', 'skewness', 'kurtosis'])
        }
        
        output_path = str(tmp_path / "validation.csv")
        validator.save_validation_results(validation_results, output_path)
        
        # Check that files were created
        assert (tmp_path / "validation_comparison.csv").exists()
        assert (tmp_path / "validation_validation.json").exists()
        assert (tmp_path / "validation_report.md").exists()


class TestStatsUtils:
    """Test cases for statistical utilities."""
    
    def test_compute_stylized_facts(self):
        """Test stylized facts computation."""
        # Create mock returns data
        returns = pd.Series(np.random.normal(0, 0.02, 1000))
        volume = pd.Series(np.random.randint(1000000, 10000000, 1000))
        
        facts = compute_stylized_facts(returns, volume)
        
        assert isinstance(facts, dict)
        assert 'mean_return' in facts
        assert 'std_return' in facts
        assert 'skewness' in facts
        assert 'kurtosis' in facts
        assert 'hill_tail_index' in facts
        assert 'vol_clustering' in facts
        assert 'ljung_box_stat' in facts
        assert 'ljung_box_pvalue' in facts
        assert 'ret_autocorr_lag1' in facts
        assert 'acf_abs_lag1' in facts
        assert 'max_drawdown' in facts
        assert 'vol_vol_corr' in facts
    
    def test_compute_stylized_facts_no_volume(self):
        """Test stylized facts computation without volume."""
        # Create mock returns data
        returns = pd.Series(np.random.normal(0, 0.02, 1000))
        
        facts = compute_stylized_facts(returns, None)
        
        assert isinstance(facts, dict)
        assert 'vol_vol_corr' in facts
        assert np.isnan(facts['vol_vol_corr'])
    
    def test_compare_stylized_facts(self):
        """Test stylized facts comparison."""
        real_facts = {
            'mean_return': 0.0,
            'std_return': 0.02,
            'skewness': -0.1,
            'kurtosis': 5.0
        }
        
        sim_facts = {
            'mean_return': 0.0,
            'std_return': 0.02,
            'skewness': -0.1,
            'kurtosis': 5.0
        }
        
        comparison = compare_stylized_facts(real_facts, sim_facts)
        
        assert isinstance(comparison, pd.DataFrame)
        assert 'real' in comparison.columns
        assert 'sim' in comparison.columns
        assert 'diff' in comparison.columns
        assert 'diff_pct' in comparison.columns
        assert len(comparison) == 4
        
        # Perfect match should have zero differences
        assert (comparison['diff'] == 0.0).all()
        assert (comparison['diff_pct'] == 0.0).all()
    
    def test_compare_stylized_facts_different(self):
        """Test stylized facts comparison with different values."""
        real_facts = {
            'mean_return': 0.0,
            'std_return': 0.02,
            'skewness': -0.1,
            'kurtosis': 5.0
        }
        
        sim_facts = {
            'mean_return': 0.0,
            'std_return': 0.03,  # Different
            'skewness': -0.1,
            'kurtosis': 6.0  # Different
        }
        
        comparison = compare_stylized_facts(real_facts, sim_facts)
        
        assert isinstance(comparison, pd.DataFrame)
        assert 'real' in comparison.columns
        assert 'sim' in comparison.columns
        assert 'diff' in comparison.columns
        assert 'diff_pct' in comparison.columns
        assert len(comparison) == 4
        
        # Should have non-zero differences for different values
        assert comparison.loc['std_return', 'diff'] != 0.0
        assert comparison.loc['kurtosis', 'diff'] != 0.0
        assert comparison.loc['std_return', 'diff_pct'] != 0.0
        assert comparison.loc['kurtosis', 'diff_pct'] != 0.0
