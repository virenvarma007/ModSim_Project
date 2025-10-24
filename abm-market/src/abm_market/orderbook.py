"""
Discrete event order book with price-time priority matching.
"""

from typing import Literal, Optional, List, Dict, Tuple, NamedTuple
from collections import deque
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Order:
    """Order representation."""
    side: Literal['buy', 'sell']
    price: Optional[float]  # None for market orders
    qty: int
    tif: Literal['IOC', 'DAY']  # Time in force
    agent_id: int
    ts: int  # Timestamp
    order_id: Optional[int] = None


@dataclass
class Trade:
    """Trade execution record."""
    price: float
    qty: int
    taker_side: Literal['buy', 'sell']
    maker_side: Literal['buy', 'sell']
    taker_agent: int
    maker_agent: int
    timestamp: int
    taker_order_id: int
    maker_order_id: int


class OrderBook:
    """
    Discrete event order book with price-time priority.
    
    Maintains separate bid/ask queues with FIFO ordering within price levels.
    """
    
    def __init__(self, tick_size: float = 0.01, max_depth: int = 50):
        """
        Initialize order book.
        
        Args:
            tick_size: Minimum price increment
            max_depth: Maximum price levels to maintain
        """
        self.tick_size = tick_size
        self.max_depth = max_depth
        self.next_order_id = 1
        
        # Price-sorted dictionaries for bids and asks
        # Each price level contains a deque of orders (FIFO)
        self.bids: Dict[float, deque] = {}  # price -> deque of orders
        self.asks: Dict[float, deque] = {}  # price -> deque of orders
        
        # Track order IDs for cancellation
        self.orders: Dict[int, Order] = {}
        
        # Market data
        self.last_trade_price: Optional[float] = None
        self.last_trade_time: int = 0
        
    def _snap_to_tick(self, price: float) -> float:
        """Snap price to valid tick."""
        return round(price / self.tick_size) * self.tick_size
    
    def _get_next_order_id(self) -> int:
        """Get next available order ID."""
        order_id = self.next_order_id
        self.next_order_id += 1
        return order_id
    
    def submit_limit(self, order: Order) -> int:
        """
        Submit a limit order to the book.
        
        Args:
            order: Order to submit
            
        Returns:
            Order ID
        """
        order_id = self._get_next_order_id()
        order.order_id = order_id
        order.price = self._snap_to_tick(order.price)
        
        # Store order
        self.orders[order_id] = order
        
        # Add to appropriate side
        if order.side == 'buy':
            if order.price not in self.bids:
                self.bids[order.price] = deque()
            self.bids[order.price].append(order)
        else:  # sell
            if order.price not in self.asks:
                self.asks[order.price] = deque()
            self.asks[order.price].append(order)
        
        # Try to match immediately
        trades = self._match_orders()
        
        logger.debug(f"Submitted limit order {order_id} at {order.price}")
        return order_id
    
    def submit_market(self, order: Order) -> List[Trade]:
        """
        Submit a market order and return immediate trades.
        
        Args:
            order: Market order to submit
            
        Returns:
            List of trades executed
        """
        order_id = self._get_next_order_id()
        order.order_id = order_id
        order.price = None  # Market orders have no price
        
        # Store order
        self.orders[order_id] = order
        
        # Execute against opposite side
        trades = self._match_market_order(order)
        
        logger.debug(f"Submitted market order {order_id}")
        return trades
    
    def cancel(self, order_id: int) -> bool:
        """
        Cancel an order.
        
        Args:
            order_id: ID of order to cancel
            
        Returns:
            True if order was found and cancelled
        """
        if order_id not in self.orders:
            return False
        
        order = self.orders[order_id]
        
        # Remove from book
        if order.side == 'buy' and order.price in self.bids:
            try:
                self.bids[order.price].remove(order)
                if not self.bids[order.price]:  # Empty deque
                    del self.bids[order.price]
            except ValueError:
                pass  # Order already removed
        elif order.side == 'sell' and order.price in self.asks:
            try:
                self.asks[order.price].remove(order)
                if not self.asks[order.price]:  # Empty deque
                    del self.asks[order.price]
            except ValueError:
                pass  # Order already removed
        
        # Remove from orders dict
        del self.orders[order_id]
        
        logger.debug(f"Cancelled order {order_id}")
        return True
    
    def _match_orders(self) -> List[Trade]:
        """Match orders after a new limit order submission."""
        trades = []
        
        while self.bids and self.asks:
            best_bid = max(self.bids.keys())
            best_ask = min(self.asks.keys())
            
            if best_bid < best_ask:
                break  # No crossing
            
            # Cross at maker price (first order in queue)
            if best_bid >= best_ask:
                # Get orders to cross
                bid_order = self.bids[best_bid][0]
                ask_order = self.asks[best_ask][0]
                
                # Determine trade price (maker price)
                trade_price = best_ask if bid_order.ts <= ask_order.ts else best_bid
                
                # Determine trade quantity
                trade_qty = min(bid_order.qty, ask_order.qty)
                
                # Create trade
                trade = Trade(
                    price=trade_price,
                    qty=trade_qty,
                    taker_side=bid_order.side,
                    maker_side=ask_order.side,
                    taker_agent=bid_order.agent_id,
                    maker_agent=ask_order.agent_id,
                    timestamp=max(bid_order.ts, ask_order.ts),
                    taker_order_id=bid_order.order_id,
                    maker_order_id=ask_order.order_id
                )
                trades.append(trade)
                
                # Update order quantities
                bid_order.qty -= trade_qty
                ask_order.qty -= trade_qty
                
                # Remove filled orders
                if bid_order.qty <= 0:
                    self.bids[best_bid].popleft()
                    if not self.bids[best_bid]:
                        del self.bids[best_bid]
                    del self.orders[bid_order.order_id]
                
                if ask_order.qty <= 0:
                    self.asks[best_ask].popleft()
                    if not self.asks[best_ask]:
                        del self.asks[best_ask]
                    del self.orders[ask_order.order_id]
                
                # Update market data
                self.last_trade_price = trade_price
                self.last_trade_time = trade.timestamp
        
        return trades
    
    def _match_market_order(self, market_order: Order) -> List[Trade]:
        """Match a market order against the book."""
        trades = []
        remaining_qty = market_order.qty
        
        if market_order.side == 'buy':
            # Buy market order - match against asks
            ask_prices = sorted(self.asks.keys())
            for price in ask_prices:
                if remaining_qty <= 0:
                    break
                
                while self.asks[price] and remaining_qty > 0:
                    ask_order = self.asks[price][0]
                    trade_qty = min(remaining_qty, ask_order.qty)
                    
                    trade = Trade(
                        price=price,
                        qty=trade_qty,
                        taker_side='buy',
                        maker_side='sell',
                        taker_agent=market_order.agent_id,
                        maker_agent=ask_order.agent_id,
                        timestamp=max(market_order.ts, ask_order.ts),
                        taker_order_id=market_order.order_id,
                        maker_order_id=ask_order.order_id
                    )
                    trades.append(trade)
                    
                    # Update quantities
                    remaining_qty -= trade_qty
                    ask_order.qty -= trade_qty
                    
                    if ask_order.qty <= 0:
                        self.asks[price].popleft()
                        del self.orders[ask_order.order_id]
                    
                    # Update market data
                    self.last_trade_price = price
                    self.last_trade_time = trade.timestamp
                
                # Clean up empty price levels
                if not self.asks[price]:
                    del self.asks[price]
        
        else:  # sell market order
            # Sell market order - match against bids
            bid_prices = sorted(self.bids.keys(), reverse=True)
            for price in bid_prices:
                if remaining_qty <= 0:
                    break
                
                while self.bids[price] and remaining_qty > 0:
                    bid_order = self.bids[price][0]
                    trade_qty = min(remaining_qty, bid_order.qty)
                    
                    trade = Trade(
                        price=price,
                        qty=trade_qty,
                        taker_side='sell',
                        maker_side='buy',
                        taker_agent=market_order.agent_id,
                        maker_agent=bid_order.agent_id,
                        timestamp=max(market_order.ts, bid_order.ts),
                        taker_order_id=market_order.order_id,
                        maker_order_id=bid_order.order_id
                    )
                    trades.append(trade)
                    
                    # Update quantities
                    remaining_qty -= trade_qty
                    bid_order.qty -= trade_qty
                    
                    if bid_order.qty <= 0:
                        self.bids[price].popleft()
                        del self.orders[bid_order.order_id]
                    
                    # Update market data
                    self.last_trade_price = price
                    self.last_trade_time = trade.timestamp
                
                # Clean up empty price levels
                if not self.bids[price]:
                    del self.bids[price]
        
        return trades
    
    def best_bid(self) -> Optional[float]:
        """Get best bid price."""
        return max(self.bids.keys()) if self.bids else None
    
    def best_ask(self) -> Optional[float]:
        """Get best ask price."""
        return min(self.asks.keys()) if self.asks else None
    
    def midprice(self) -> Optional[float]:
        """Get midprice (average of best bid and ask)."""
        best_bid = self.best_bid()
        best_ask = self.best_ask()
        
        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2
        elif best_bid is not None:
            return best_bid
        elif best_ask is not None:
            return best_ask
        else:
            return None
    
    def spread(self) -> Optional[float]:
        """Get bid-ask spread."""
        best_bid = self.best_bid()
        best_ask = self.best_ask()
        
        if best_bid is not None and best_ask is not None:
            return best_ask - best_bid
        else:
            return None
    
    def depth(self, side: Literal['buy', 'sell']) -> int:
        """Get total depth on specified side."""
        if side == 'buy':
            return sum(sum(order.qty for order in orders) for orders in self.bids.values())
        else:
            return sum(sum(order.qty for order in orders) for orders in self.asks.values())
    
    def get_market_data(self) -> Dict:
        """Get current market data snapshot."""
        return {
            'best_bid': self.best_bid(),
            'best_ask': self.best_ask(),
            'midprice': self.midprice(),
            'spread': self.spread(),
            'bid_depth': self.depth('buy'),
            'ask_depth': self.depth('sell'),
            'last_trade_price': self.last_trade_price,
            'last_trade_time': self.last_trade_time
        }
