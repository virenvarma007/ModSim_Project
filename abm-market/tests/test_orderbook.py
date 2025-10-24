"""
Tests for the order book module.
"""

import pytest
import numpy as np
from abm_market.orderbook import OrderBook, Order, Trade


class TestOrderBook:
    """Test cases for OrderBook class."""
    
    def test_orderbook_initialization(self):
        """Test order book initialization."""
        book = OrderBook(tick_size=0.01, max_depth=50)
        
        assert book.tick_size == 0.01
        assert book.max_depth == 50
        assert book.bids == {}
        assert book.asks == {}
        assert book.orders == {}
        assert book.next_order_id == 1
    
    def test_snap_to_tick(self):
        """Test price snapping to tick size."""
        book = OrderBook(tick_size=0.01)
        
        assert book._snap_to_tick(100.123) == 100.12
        assert book._snap_to_tick(100.127) == 100.13
        assert book._snap_to_tick(100.125) == 100.13
    
    def test_submit_limit_order(self):
        """Test submitting limit orders."""
        book = OrderBook()
        
        # Submit buy order
        order = Order(side='buy', price=100.0, qty=100, tif='DAY', agent_id=1, ts=0)
        order_id = book.submit_limit(order)
        
        assert order_id == 1
        assert order_id in book.orders
        assert 100.0 in book.bids
        assert len(book.bids[100.0]) == 1
    
    def test_submit_market_order(self):
        """Test submitting market orders."""
        book = OrderBook()
        
        # First add a limit order to match against
        limit_order = Order(side='sell', price=100.0, qty=50, tif='DAY', agent_id=1, ts=0)
        book.submit_limit(limit_order)
        
        # Submit market buy order
        market_order = Order(side='buy', price=None, qty=30, tif='IOC', agent_id=2, ts=1)
        trades = book.submit_market(market_order)
        
        assert len(trades) == 1
        assert trades[0].price == 100.0
        assert trades[0].qty == 30
        assert trades[0].taker_side == 'buy'
        assert trades[0].maker_side == 'sell'
    
    def test_order_matching(self):
        """Test order matching logic."""
        book = OrderBook()
        
        # Add buy order
        buy_order = Order(side='buy', price=100.0, qty=100, tif='DAY', agent_id=1, ts=0)
        book.submit_limit(buy_order)
        
        # Add sell order that crosses
        sell_order = Order(side='sell', price=99.0, qty=50, tif='DAY', agent_id=2, ts=1)
        trades = book.submit_limit(sell_order)
        
        assert len(trades) == 1
        assert trades[0].price == 99.0  # Maker price
        assert trades[0].qty == 50
        assert trades[0].taker_side == 'sell'
        assert trades[0].maker_side == 'buy'
    
    def test_partial_fills(self):
        """Test partial order fills."""
        book = OrderBook()
        
        # Add large buy order
        buy_order = Order(side='buy', price=100.0, qty=200, tif='DAY', agent_id=1, ts=0)
        book.submit_limit(buy_order)
        
        # Add smaller sell order
        sell_order = Order(side='sell', price=99.0, qty=50, tif='DAY', agent_id=2, ts=1)
        trades = book.submit_limit(sell_order)
        
        assert len(trades) == 1
        assert trades[0].qty == 50
        
        # Check remaining quantity
        remaining_buy = book.bids[100.0][0]
        assert remaining_buy.qty == 150
    
    def test_cancel_order(self):
        """Test order cancellation."""
        book = OrderBook()
        
        # Submit order
        order = Order(side='buy', price=100.0, qty=100, tif='DAY', agent_id=1, ts=0)
        order_id = book.submit_limit(order)
        
        # Cancel order
        success = book.cancel(order_id)
        
        assert success is True
        assert order_id not in book.orders
        assert 100.0 not in book.bids or len(book.bids[100.0]) == 0
    
    def test_best_bid_ask(self):
        """Test best bid and ask retrieval."""
        book = OrderBook()
        
        # Add orders at different prices
        book.submit_limit(Order(side='buy', price=99.0, qty=100, tif='DAY', agent_id=1, ts=0))
        book.submit_limit(Order(side='buy', price=100.0, qty=100, tif='DAY', agent_id=2, ts=1))
        book.submit_limit(Order(side='sell', price=101.0, qty=100, tif='DAY', agent_id=3, ts=2))
        book.submit_limit(Order(side='sell', price=102.0, qty=100, tif='DAY', agent_id=4, ts=3))
        
        assert book.best_bid() == 100.0
        assert book.best_ask() == 101.0
        assert book.midprice() == 100.5
        assert book.spread() == 1.0
    
    def test_empty_book(self):
        """Test behavior with empty book."""
        book = OrderBook()
        
        assert book.best_bid() is None
        assert book.best_ask() is None
        assert book.midprice() is None
        assert book.spread() is None
        assert book.depth('buy') == 0
        assert book.depth('sell') == 0
    
    def test_fifo_ordering(self):
        """Test FIFO ordering within price levels."""
        book = OrderBook()
        
        # Add multiple orders at same price
        book.submit_limit(Order(side='buy', price=100.0, qty=50, tif='DAY', agent_id=1, ts=0))
        book.submit_limit(Order(side='buy', price=100.0, qty=30, tif='DAY', agent_id=2, ts=1))
        book.submit_limit(Order(side='buy', price=100.0, qty=20, tif='DAY', agent_id=3, ts=2))
        
        # Add sell order that crosses
        sell_order = Order(side='sell', price=99.0, qty=60, tif='DAY', agent_id=4, ts=3)
        trades = book.submit_limit(sell_order)
        
        assert len(trades) == 2  # Two trades to fill 60 shares
        assert trades[0].qty == 50  # First order
        assert trades[1].qty == 10  # Partial second order
        assert trades[0].maker_agent == 1
        assert trades[1].maker_agent == 2
    
    def test_market_data_snapshot(self):
        """Test market data snapshot."""
        book = OrderBook()
        
        # Add some orders
        book.submit_limit(Order(side='buy', price=100.0, qty=100, tif='DAY', agent_id=1, ts=0))
        book.submit_limit(Order(side='sell', price=101.0, qty=50, tif='DAY', agent_id=2, ts=1))
        
        market_data = book.get_market_data()
        
        assert market_data['best_bid'] == 100.0
        assert market_data['best_ask'] == 101.0
        assert market_data['midprice'] == 100.5
        assert market_data['spread'] == 1.0
        assert market_data['bid_depth'] == 100
        assert market_data['ask_depth'] == 50


class TestOrder:
    """Test cases for Order class."""
    
    def test_order_creation(self):
        """Test order creation."""
        order = Order(
            side='buy',
            price=100.0,
            qty=100,
            tif='DAY',
            agent_id=1,
            ts=0
        )
        
        assert order.side == 'buy'
        assert order.price == 100.0
        assert order.qty == 100
        assert order.tif == 'DAY'
        assert order.agent_id == 1
        assert order.ts == 0
        assert order.order_id is None


class TestTrade:
    """Test cases for Trade class."""
    
    def test_trade_creation(self):
        """Test trade creation."""
        trade = Trade(
            price=100.0,
            qty=50,
            taker_side='buy',
            maker_side='sell',
            taker_agent=1,
            maker_agent=2,
            timestamp=0,
            taker_order_id=1,
            maker_order_id=2
        )
        
        assert trade.price == 100.0
        assert trade.qty == 50
        assert trade.taker_side == 'buy'
        assert trade.maker_side == 'sell'
        assert trade.taker_agent == 1
        assert trade.maker_agent == 2
        assert trade.timestamp == 0
        assert trade.taker_order_id == 1
        assert trade.maker_order_id == 2
