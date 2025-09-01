import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time

# Load environment variables
load_dotenv()

class RSIBot:
    def __init__(self):
        # Load configuration from environment
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper_trading = os.getenv('PAPER_TRADING', 'true').lower() == 'true'
        
        # Trading parameters
        self.rsi_period = int(os.getenv('RSI_PERIOD', 14))
        self.rsi_oversold = float(os.getenv('RSI_OVERSOLD', 30))
        self.rsi_overbought = float(os.getenv('RSI_OVERBOUGHT', 70))
        self.max_position_size = int(os.getenv('MAX_POSITION_SIZE', 10))
        
        # Watchlist
        watchlist_str = os.getenv('WATCHLIST', 'AAPL,MSFT')
        self.watchlist = [symbol.strip() for symbol in watchlist_str.split(',')]
        
        # Initialize Alpaca clients
        self.trading_client = TradingClient(
            self.api_key, 
            self.secret_key, 
            paper=self.paper_trading
        )
        
        # FIXED: Use IEX data feed (free) instead of SIP (paid)
        self.data_client = StockHistoricalDataClient(
            self.api_key, 
            self.secret_key
        )
        
        print(f"🚀 RSI Bot initialized")
        print(f"📊 Paper Trading: {'Yes' if self.paper_trading else 'No'}")
        print(f"📈 RSI Settings: Period={self.rsi_period}, Oversold={self.rsi_oversold}, Overbought={self.rsi_overbought}")
        print(f"👀 Watching: {', '.join(self.watchlist)}")
        print(f"📡 Data Feed: IEX (Free)")
    
    def test_connection(self):
        """Test API connection"""
        try:
            account = self.trading_client.get_account()
            clock = self.trading_client.get_clock()
            
            print(f"\n✅ Connection successful!")
            print(f"📱 Account: {account.account_number}")
            print(f"💰 Buying Power: ${float(account.buying_power):,.2f}")
            print(f"📊 Portfolio Value: ${float(account.portfolio_value):,.2f}")
            print(f"🕐 Market Open: {'Yes' if clock.is_open else 'No'}")
            print(f"⏰ Next Open: {clock.next_open}")
            
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False
    
    def calculate_rsi(self, prices, period=None):
        """Calculate RSI indicator"""
        if period is None:
            period = self.rsi_period
            
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def get_stock_data(self, symbol, days=60):
        """Get historical stock data using IEX feed"""
        try:
            # FIXED: Use longer time period and adjust date range
            end_date = datetime.now().date()
            start_date = end_date - timedelta(days=days)
            
            request_params = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=TimeFrame.Day,
                start=start_date,
                end=end_date
            )
            
            bars = self.data_client.get_stock_bars(request_params)
            df = bars.df.reset_index()
            
            if len(df) < self.rsi_period + 5:
                print(f"⚠️ Not enough data for {symbol} (got {len(df)} bars)")
                return None
                
            print(f"📊 Got {len(df)} days of data for {symbol}")
            return df
            
        except Exception as e:
            print(f"❌ Failed to get data for {symbol}: {e}")
            return None
    
    def analyze_rsi_signal(self, symbol):
        """Analyze RSI for buy/sell signals"""
        df = self.get_stock_data(symbol)
        if df is None:
            return "ERROR", 0, 0
        
        # Calculate RSI
        df['rsi'] = self.calculate_rsi(df['close'])
        
        # Get current and previous RSI values
        current_rsi = df['rsi'].iloc[-1]
        prev_rsi = df['rsi'].iloc[-2]
        current_price = df['close'].iloc[-1]
        
        # Check if RSI values are valid (not NaN)
        if pd.isna(current_rsi) or pd.isna(prev_rsi):
            return "ERROR", 0, current_price
        
        # Your strategy: Buy when oversold AND rising, Sell when overbought AND falling
        if current_rsi < self.rsi_oversold and current_rsi > prev_rsi:
            return "BUY", current_rsi, current_price
        elif current_rsi > self.rsi_overbought and current_rsi < prev_rsi:
            return "SELL", current_rsi, current_price
        else:
            return "HOLD", current_rsi, current_price
    
    def get_current_position(self, symbol):
        """Get current position for a symbol"""
        try:
            positions = self.trading_client.get_all_positions()
            for position in positions:
                if position.symbol == symbol:
                    return int(position.qty)
            return 0
        except:
            return 0
    
    def place_order(self, symbol, side, qty):
        """Place a market order"""
        try:
            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY if side == "BUY" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )
            
            order = self.trading_client.submit_order(order_request)
            print(f"✅ {side} order placed: {qty} shares of {symbol}")
            print(f"📋 Order ID: {order.id}")
            return order
            
        except Exception as e:
            print(f"❌ Order failed for {symbol}: {e}")
            return None
    
    def scan_and_trade(self):
        """Scan watchlist and execute trades"""
        print(f"\n🔍 Scanning watchlist at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 50)
        
        for symbol in self.watchlist:
            try:
                # Analyze RSI signal
                signal, rsi, price = self.analyze_rsi_signal(symbol)
                current_position = self.get_current_position(symbol)
                
                print(f"{symbol:6} | RSI: {rsi:5.1f} | Price: ${price:7.2f} | Signal: {signal:4} | Position: {current_position:3}")
                
                # Execute trades based on signal (only during market hours)
                clock = self.trading_client.get_clock()
                if clock.is_open:
                    if signal == "BUY" and current_position == 0:
                        self.place_order(symbol, "BUY", self.max_position_size)
                    elif signal == "SELL" and current_position > 0:
                        self.place_order(symbol, "SELL", current_position)
                else:
                    if signal in ["BUY", "SELL"]:
                        print(f"   📝 Would {signal} {symbol} but market is closed")
                    
            except Exception as e:
                print(f"❌ Error processing {symbol}: {e}")
        
        print("-" * 50)
    
    def run_once(self):
        """Run one complete scan"""
        if not self.test_connection():
            return False
        
        self.scan_and_trade()
        return True
    
    def run_continuous(self, interval_minutes=60):
        """Run continuously with specified interval"""
        print(f"🔄 Starting continuous mode (checking every {interval_minutes} minutes)")
        
        while True:
            try:
                self.scan_and_trade()
                print(f"😴 Sleeping for {interval_minutes} minutes...")
                time.sleep(interval_minutes * 60)
            except KeyboardInterrupt:
                print("\n👋 Bot stopped by user")
                break
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                time.sleep(300)  # Wait 5 minutes before retrying

# Main execution
if __name__ == "__main__":
    bot = RSIBot()
    
    # Test connection first
    if bot.test_connection():
        print("\n" + "="*50)
        print("Choose an option:")
        print("1. Run once (single scan)")
        print("2. Run continuously")
        print("3. Just test RSI signals")
        print("="*50)
        
        choice = input("Enter choice (1-3): ").strip()
        
        if choice == "1":
            bot.run_once()
        elif choice == "2":
            interval = input("Enter interval in minutes (default 60): ").strip()
            interval = int(interval) if interval.isdigit() else 60
            bot.run_continuous(interval)
        elif choice == "3":
            bot.scan_and_trade()
        else:
            print("Invalid choice")
    else:
        print("❌ Cannot start bot - connection failed")