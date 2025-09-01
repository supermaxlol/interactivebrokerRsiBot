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
import json

# Load environment variables
load_dotenv()

class OptimizedRSIBot:
    def __init__(self):
        # Load configuration from environment
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        self.paper_trading = os.getenv('PAPER_TRADING', 'true').lower() == 'true'
        
        # Default trading parameters (fallback)
        self.max_position_size = int(os.getenv('MAX_POSITION_SIZE', 10))
        
        # OPTIMIZED PARAMETERS FROM YOUR RESEARCH - Stock-specific settings
        self.optimized_params = {
            'AAPL': {
                'rsi_period': 10,
                'oversold': 20,
                'overbought': 80,
                'expected_sharpe': 1.35,
                'expected_return': 0.0571
            },
            'MSFT': {
                'rsi_period': 16,
                'oversold': 30,
                'overbought': 75,
                'expected_sharpe': 1.62,
                'expected_return': 0.0848
            }
        }
        
        # Watchlist (only stocks we have optimized parameters for)
        self.watchlist = list(self.optimized_params.keys())
        
        # Initialize Alpaca clients
        self.trading_client = TradingClient(
            self.api_key, 
            self.secret_key, 
            paper=self.paper_trading
        )
        
        self.data_client = StockHistoricalDataClient(
            self.api_key, 
            self.secret_key
        )
        
        print(f"🚀 OPTIMIZED RSI Bot initialized")
        print(f"📊 Paper Trading: {'Yes' if self.paper_trading else 'No'}")
        print(f"🎯 Using statistically optimized parameters:")
        for symbol, params in self.optimized_params.items():
            print(f"   {symbol}: RSI({params['rsi_period']}, {params['oversold']}, {params['overbought']}) - Expected Sharpe: {params['expected_sharpe']:.2f}")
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
    
    def calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate RSI indicator with custom period"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def get_stock_data(self, symbol: str, days: int = 60) -> pd.DataFrame:
        """Get historical stock data using IEX feed"""
        try:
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
            
            # Get optimized RSI period for this stock
            rsi_period = self.optimized_params[symbol]['rsi_period']
            
            if len(df) < rsi_period + 5:
                print(f"⚠️ Not enough data for {symbol} (got {len(df)} bars, need {rsi_period + 5})")
                return None
                
            return df
            
        except Exception as e:
            print(f"❌ Failed to get data for {symbol}: {e}")
            return None
    
    def analyze_rsi_signal(self, symbol: str) -> tuple:
        """Analyze RSI for buy/sell signals using optimized parameters"""
        df = self.get_stock_data(symbol)
        if df is None:
            return "ERROR", 0, 0
        
        # Get optimized parameters for this stock
        params = self.optimized_params[symbol]
        rsi_period = params['rsi_period']
        oversold = params['oversold']
        overbought = params['overbought']
        
        # Calculate RSI with optimized period
        df['rsi'] = self.calculate_rsi(df['close'], rsi_period)
        
        # Get current and previous RSI values (last 3 for better momentum detection)
        current_rsi = df['rsi'].iloc[-1]
        prev_rsi = df['rsi'].iloc[-2]
        prev2_rsi = df['rsi'].iloc[-3] if len(df) > 2 else prev_rsi
        current_price = df['close'].iloc[-1]
        
        # Check if RSI values are valid (not NaN)
        if pd.isna(current_rsi) or pd.isna(prev_rsi):
            return "ERROR", 0, current_price
        
        # Calculate RSI momentum (rising/falling trend)
        rsi_momentum = current_rsi - prev_rsi
        rsi_trend = "RISING" if rsi_momentum > 0 else "FALLING" if rsi_momentum < 0 else "FLAT"
        
        # Debug info (will be shown in detailed view)
        debug_info = {
            'current_rsi': current_rsi,
            'prev_rsi': prev_rsi,
            'momentum': rsi_momentum,
            'trend': rsi_trend,
            'oversold_threshold': oversold,
            'overbought_threshold': overbought
        }
        
        # Your strategy with OPTIMIZED thresholds: Buy when oversold AND rising, Sell when overbought AND falling
        signal = "HOLD"
        
        # BUY condition: RSI is oversold AND rising
        if current_rsi < oversold and rsi_momentum > 0:
            signal = "BUY"
        
        # SELL condition: RSI is overbought AND falling  
        elif current_rsi > overbought and rsi_momentum < 0:
            signal = "SELL"
        
        # Enhanced conditions for better signals
        # Strong BUY: RSI very oversold and strong upward momentum
        elif current_rsi < (oversold - 5) and rsi_momentum > 1:
            signal = "STRONG_BUY"
            
        # Strong SELL: RSI very overbought and strong downward momentum
        elif current_rsi > (overbought + 5) and rsi_momentum < -1:
            signal = "STRONG_SELL"
        
        return signal, current_rsi, current_price, debug_info
    
    def get_current_position(self, symbol: str) -> int:
        """Get current position for a symbol"""
        try:
            positions = self.trading_client.get_all_positions()
            for position in positions:
                if position.symbol == symbol:
                    return int(position.qty)
            return 0
        except:
            return 0
    
    def place_order(self, symbol: str, side: str, qty: int) -> object:
        """Place a market order"""
        try:
            order_request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY if side == "BUY" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )
            
            order = self.trading_client.submit_order(order_request)
            
            # Get expected performance for this stock
            params = self.optimized_params[symbol]
            expected_return = params['expected_return']
            expected_sharpe = params['expected_sharpe']
            
            print(f"✅ {side} order placed: {qty} shares of {symbol}")
            print(f"📋 Order ID: {order.id}")
            print(f"🎯 Expected annual return: {expected_return:.1%} (Sharpe: {expected_sharpe:.2f})")
            return order
            
        except Exception as e:
            print(f"❌ Order failed for {symbol}: {e}")
            return None
    
    def debug_rsi_analysis(self, symbol: str):
        """Debug RSI calculation and show recent history"""
        print(f"\n🔍 DEBUG RSI ANALYSIS FOR {symbol}")
        print("=" * 50)

    def calculate_portfolio_performance(self) -> dict:
        """Calculate current portfolio performance metrics"""
        try:
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            buying_power = float(account.buying_power)
            
            # Calculate total invested
            total_invested = portfolio_value - buying_power
            
            return {
                'portfolio_value': portfolio_value,
                'buying_power': buying_power,
                'total_invested': total_invested,
                'cash_percentage': buying_power / portfolio_value * 100
            }
        except:
            return {}
        
        df = self.get_stock_data(symbol)
        if df is None:
            print("❌ No data available")
            return
        
        # Get optimized parameters
        params = self.optimized_params[symbol]
        rsi_period = params['rsi_period']
        oversold = params['oversold']
        overbought = params['overbought']
        
        # Calculate RSI
        df['rsi'] = self.calculate_rsi(df['close'], rsi_period)
        
        # Show last 10 days
        recent_data = df[['timestamp', 'close', 'rsi']].tail(10).copy()
        recent_data['rsi_change'] = recent_data['rsi'].diff()
        recent_data['signal_check'] = recent_data.apply(
            lambda row: "📈BUY" if row['rsi'] < oversold and row['rsi_change'] > 0 
            else "📉SELL" if row['rsi'] > overbought and row['rsi_change'] < 0 
            else "⚪HOLD", axis=1
        )
        
        print(f"RSI Period: {rsi_period} | Oversold: <{oversold} | Overbought: >{overbought}")
        print(f"{'Date':<12} | {'Price':<8} | {'RSI':<6} | {'Change':<7} | {'Signal'}")
        print("-" * 50)
        
        for _, row in recent_data.iterrows():
            date_str = row['timestamp'].strftime('%m-%d') if hasattr(row['timestamp'], 'strftime') else str(row['timestamp'])[:10]
            rsi_val = row['rsi'] if not pd.isna(row['rsi']) else 0
            change_val = row['rsi_change'] if not pd.isna(row['rsi_change']) else 0
            print(f"{date_str:<12} | ${row['close']:7.2f} | {rsi_val:5.1f} | {change_val:+6.1f} | {row['signal_check']}")
        
        # Current analysis
        current_rsi = recent_data['rsi'].iloc[-1]
        prev_rsi = recent_data['rsi'].iloc[-2] if len(recent_data) > 1 else current_rsi
        momentum = current_rsi - prev_rsi
        
        print("\n📊 CURRENT STATUS:")
        print(f"   Current RSI: {current_rsi:.2f}")
        print(f"   Previous RSI: {prev_rsi:.2f}")
        print(f"   Momentum: {momentum:+.2f} ({'RISING' if momentum > 0 else 'FALLING' if momentum < 0 else 'FLAT'})")
        
        # Trading conditions
        print(f"\n🎯 TRADING CONDITIONS:")
        print(f"   BUY: RSI < {oversold} AND rising → Currently: {current_rsi:.1f} < {oversold} = {current_rsi < oversold} AND rising = {momentum > 0}")
        print(f"   SELL: RSI > {overbought} AND falling → Currently: {current_rsi:.1f} > {overbought} = {current_rsi > overbought} AND falling = {momentum < 0}")
        
        # Proximity to signals
        oversold_distance = current_rsi - oversold
        overbought_distance = overbought - current_rsi
        
        print(f"\n📏 SIGNAL PROXIMITY:")
        if oversold_distance > 0:
            print(f"   {oversold_distance:.1f} points above oversold threshold (need to drop {oversold_distance:.1f} points)")
        else:
            print(f"   🚨 OVERSOLD! {abs(oversold_distance):.1f} points below threshold")
            
        if overbought_distance > 0:
            print(f"   {overbought_distance:.1f} points below overbought threshold (need to rise {overbought_distance:.1f} points)")
        else:
            print(f"   🚨 OVERBOUGHT! {abs(overbought_distance):.1f} points above threshold")
        
        print("=" * 50)
        """Calculate current portfolio performance metrics"""
        try:
            account = self.trading_client.get_account()
            portfolio_value = float(account.portfolio_value)
            buying_power = float(account.buying_power)
            
            # Calculate total invested
            total_invested = portfolio_value - buying_power
            
            return {
                'portfolio_value': portfolio_value,
                'buying_power': buying_power,
                'total_invested': total_invested,
                'cash_percentage': buying_power / portfolio_value * 100
            }
        except:
            return {}
    
    def scan_and_trade(self):
        """Scan watchlist and execute trades with optimized parameters"""
        print(f"\n🔍 OPTIMIZED SCAN at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 80)
        
        # Show current portfolio status
        performance = self.calculate_portfolio_performance()
        if performance:
            print(f"💼 Portfolio: ${performance['portfolio_value']:,.2f} | Cash: {performance['cash_percentage']:.1f}%")
        
        print(f"{'Stock':<6} | {'RSI':<5} | {'Trend':<7} | {'Price':<8} | {'Signal':<10} | {'Pos':<3} | {'Params':<15}")
        print("-" * 80)
        
        for symbol in self.watchlist:
            try:
                # Get optimized parameters for display
                params = self.optimized_params[symbol]
                param_str = f"({params['rsi_period']},{params['oversold']},{params['overbought']})"
                
                # Analyze RSI signal with debug info
                result = self.analyze_rsi_signal(symbol)
                
                # Handle different return formats (with or without debug info)
                if len(result) == 4:
                    signal, rsi, price, debug_info = result
                    momentum = debug_info['momentum']
                    trend = debug_info['trend']
                else:
                    signal, rsi, price = result
                    momentum = 0
                    trend = "UNKNOWN"
                
                current_position = self.get_current_position(symbol)
                
                # Color coding for signals
                signal_display = signal
                if signal in ["BUY", "STRONG_BUY"]:
                    signal_display = f"🟢{signal}"
                elif signal in ["SELL", "STRONG_SELL"]:
                    signal_display = f"🔴{signal}"
                else:
                    signal_display = f"🟡{signal}"
                
                trend_display = f"{trend}({momentum:+.1f})"
                
                print(f"{symbol:<6} | {rsi:5.1f} | {trend_display:<7} | ${price:7.2f} | {signal_display:<10} | {current_position:3} | {param_str:<15}")
                
                # Show detailed analysis
                if len(result) == 4:
                    debug = debug_info
                    print(f"       └─ RSI: {debug['current_rsi']:.1f} (prev: {debug['prev_rsi']:.1f}) | "
                          f"Oversold<{debug['oversold_threshold']} | Overbought>{debug['overbought_threshold']}")
                
                # Execute trades based on signal (only during market hours)
                clock = self.trading_client.get_clock()
                if clock.is_open:
                    if signal in ["BUY", "STRONG_BUY"] and current_position == 0:
                        qty = self.max_position_size * 2 if signal == "STRONG_BUY" else self.max_position_size
                        self.place_order(symbol, "BUY", qty)
                    elif signal in ["SELL", "STRONG_SELL"] and current_position > 0:
                        self.place_order(symbol, "SELL", current_position)
                else:
                    if signal in ["BUY", "SELL", "STRONG_BUY", "STRONG_SELL"]:
                        expected_return = params['expected_return']
                        print(f"       📝 Would {signal} {symbol} (Expected: {expected_return:.1%} annual return) but market is closed")
                    
            except Exception as e:
                print(f"❌ Error processing {symbol}: {e}")
        
        print("-" * 80)
    
    def run_once(self):
        """Run one complete scan"""
        if not self.test_connection():
            return False
        
        self.scan_and_trade()
        return True
    
    def run_continuous(self, interval_minutes: int = 60):
        """Run continuously with specified interval"""
        print(f"🔄 Starting OPTIMIZED continuous mode (checking every {interval_minutes} minutes)")
        print(f"🎯 Using parameters optimized for maximum Sharpe ratio performance")
        
        while True:
            try:
                self.scan_and_trade()
                print(f"😴 Sleeping for {interval_minutes} minutes...")
                time.sleep(interval_minutes * 60)
            except KeyboardInterrupt:
                print("\n👋 Optimized bot stopped by user")
                break
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
                time.sleep(300)  # Wait 5 minutes before retrying

# Main execution
if __name__ == "__main__":
    bot = OptimizedRSIBot()
    
    # Test connection first
    if bot.test_connection():
        print("\n" + "="*70)
        print("🎯 OPTIMIZED RSI BOT - Using Research-Based Parameters")
        print("="*70)
        print("Choose an option:")
        print("1. Run once (single optimized scan)")
        print("2. Run continuously (optimized monitoring)")
        print("3. Just test optimized RSI signals")
        print("4. Debug RSI analysis (detailed breakdown)")
        print("="*70)
        
        choice = input("Enter choice (1-4): ").strip()
        
        if choice == "1":
            bot.run_once()
        elif choice == "2":
            interval = input("Enter interval in minutes (default 60): ").strip()
            interval = int(interval) if interval.isdigit() else 60
            bot.run_continuous(interval)
        elif choice == "3":
            bot.scan_and_trade()
        elif choice == "4":
            for symbol in bot.watchlist:
                bot.debug_rsi_analysis(symbol)
            print("\n" + "="*70)
            print("Now running regular scan with detailed output...")
            bot.scan_and_trade()
        else:
            print("Invalid choice")
    else:
        print("❌ Cannot start optimized bot - connection failed")