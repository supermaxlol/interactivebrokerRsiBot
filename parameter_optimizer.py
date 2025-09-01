import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from dotenv import load_dotenv
import itertools
from dataclasses import dataclass
from typing import List, Tuple
import json

load_dotenv()

@dataclass
class OptimizationResult:
    rsi_period: int
    oversold_threshold: float
    overbought_threshold: float
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    profit_factor: float

class RSIParameterOptimizer:
    def __init__(self):
        self.api_key = os.getenv('ALPACA_API_KEY')
        self.secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        self.data_client = StockHistoricalDataClient(
            self.api_key, 
            self.secret_key
        )
        
        # Parameter ranges from your proposal
        self.rsi_periods = [10, 12, 14, 16, 18, 21]
        self.oversold_levels = [20, 25, 30, 35]
        self.overbought_levels = [65, 70, 75, 80]
        
        print(f"🔧 RSI Parameter Optimizer initialized")
        print(f"📊 Testing {len(self.rsi_periods)} periods × {len(self.oversold_levels)} oversold × {len(self.overbought_levels)} overbought")
        print(f"🎯 Total combinations: {len(self.rsi_periods) * len(self.oversold_levels) * len(self.overbought_levels)}")
    
    def get_historical_data(self, symbol: str, days: int = 365) -> pd.DataFrame:
        """Get historical data for backtesting"""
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
            
            print(f"📈 Got {len(df)} days of historical data for {symbol}")
            return df
            
        except Exception as e:
            print(f"❌ Failed to get historical data for {symbol}: {e}")
            return None
    
    def calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate RSI with given period"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def backtest_strategy(self, df: pd.DataFrame, rsi_period: int, 
                         oversold: float, overbought: float) -> dict:
        """Backtest RSI strategy with given parameters"""
        
        # Calculate RSI
        df['rsi'] = self.calculate_rsi(df['close'], rsi_period)
        df['rsi_prev'] = df['rsi'].shift(1)
        
        # Generate signals: Your strategy from proposal
        df['signal'] = 0
        
        # Buy when RSI oversold AND rising
        buy_condition = (df['rsi'] < oversold) & (df['rsi'] > df['rsi_prev'])
        df.loc[buy_condition, 'signal'] = 1
        
        # Sell when RSI overbought AND falling  
        sell_condition = (df['rsi'] > overbought) & (df['rsi'] < df['rsi_prev'])
        df.loc[sell_condition, 'signal'] = -1
        
        # Calculate positions and returns
        df['position'] = df['signal'].shift(1).fillna(0)  # Enter position next day
        df['returns'] = df['close'].pct_change()
        df['strategy_returns'] = df['position'] * df['returns']
        
        # Performance metrics
        total_return = (1 + df['strategy_returns']).prod() - 1
        
        # Sharpe ratio (annualized)
        if df['strategy_returns'].std() != 0:
            sharpe_ratio = (df['strategy_returns'].mean() / df['strategy_returns'].std()) * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        cumulative_returns = (1 + df['strategy_returns']).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Trade analysis
        trades = df[df['signal'] != 0]
        num_trades = len(trades)
        
        if num_trades > 0:
            winning_trades = len(trades[trades['strategy_returns'] > 0])
            win_rate = winning_trades / num_trades if num_trades > 0 else 0
            
            # Profit factor
            gross_profit = df[df['strategy_returns'] > 0]['strategy_returns'].sum()
            gross_loss = abs(df[df['strategy_returns'] < 0]['strategy_returns'].sum())
            profit_factor = gross_profit / gross_loss if gross_loss != 0 else float('inf')
        else:
            win_rate = 0
            profit_factor = 0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'num_trades': num_trades,
            'profit_factor': profit_factor
        }
    
    def optimize_parameters(self, symbol: str) -> List[OptimizationResult]:
        """Run grid search optimization"""
        print(f"\n🔍 Starting parameter optimization for {symbol}")
        print("-" * 60)
        
        # Get historical data
        df = self.get_historical_data(symbol)
        if df is None:
            return []
        
        results = []
        total_combinations = len(self.rsi_periods) * len(self.oversold_levels) * len(self.overbought_levels)
        current = 0
        
        # Grid search across all parameter combinations
        for rsi_period in self.rsi_periods:
            for oversold in self.oversold_levels:
                for overbought in self.overbought_levels:
                    current += 1
                    
                    # Skip invalid combinations
                    if oversold >= overbought:
                        continue
                    
                    try:
                        # Backtest this parameter combination
                        metrics = self.backtest_strategy(df, rsi_period, oversold, overbought)
                        
                        result = OptimizationResult(
                            rsi_period=rsi_period,
                            oversold_threshold=oversold,
                            overbought_threshold=overbought,
                            total_return=metrics['total_return'],
                            sharpe_ratio=metrics['sharpe_ratio'],
                            max_drawdown=metrics['max_drawdown'],
                            win_rate=metrics['win_rate'],
                            num_trades=metrics['num_trades'],
                            profit_factor=metrics['profit_factor']
                        )
                        
                        results.append(result)
                        
                        # Progress indicator
                        if current % 10 == 0:
                            print(f"⏳ Progress: {current}/{total_combinations} combinations tested")
                        
                    except Exception as e:
                        print(f"❌ Error testing RSI({rsi_period}, {oversold}, {overbought}): {e}")
        
        print(f"✅ Optimization complete! Tested {len(results)} valid combinations")
        return results
    
    def find_best_parameters(self, results: List[OptimizationResult], 
                           metric: str = 'sharpe_ratio') -> OptimizationResult:
        """Find best parameters based on specified metric"""
        if not results:
            return None
        
        # Sort by metric (higher is better for all our metrics except max_drawdown)
        if metric == 'max_drawdown':
            best_result = min(results, key=lambda x: abs(getattr(x, metric)))
        else:
            best_result = max(results, key=lambda x: getattr(x, metric))
        
        return best_result
    
    def print_optimization_summary(self, symbol: str, results: List[OptimizationResult]):
        """Print optimization results summary"""
        if not results:
            print("❌ No valid results found")
            return
        
        print(f"\n📊 OPTIMIZATION RESULTS FOR {symbol}")
        print("=" * 60)
        
        metrics = ['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate', 'profit_factor']
        
        for metric in metrics:
            best = self.find_best_parameters(results, metric)
            print(f"\n🏆 Best {metric.replace('_', ' ').title()}:")
            print(f"   RSI Period: {best.rsi_period}")
            print(f"   Oversold: {best.oversold_threshold}")
            print(f"   Overbought: {best.overbought_threshold}")
            print(f"   {metric.replace('_', ' ').title()}: {getattr(best, metric):.4f}")
            print(f"   Total Return: {best.total_return:.2%}")
            print(f"   Sharpe Ratio: {best.sharpe_ratio:.2f}")
            print(f"   Max Drawdown: {best.max_drawdown:.2%}")
            print(f"   Win Rate: {best.win_rate:.2%}")
            print(f"   Trades: {best.num_trades}")
    
    def save_results(self, symbol: str, results: List[OptimizationResult], filename: str = None):
        """Save optimization results to JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"rsi_optimization_{symbol}_{timestamp}.json"
        
        # Convert results to dict for JSON serialization
        results_dict = []
        for result in results:
            results_dict.append({
                'rsi_period': result.rsi_period,
                'oversold_threshold': result.oversold_threshold,
                'overbought_threshold': result.overbought_threshold,
                'total_return': result.total_return,
                'sharpe_ratio': result.sharpe_ratio,
                'max_drawdown': result.max_drawdown,
                'win_rate': result.win_rate,
                'num_trades': result.num_trades,
                'profit_factor': result.profit_factor
            })
        
        with open(filename, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"💾 Results saved to {filename}")

# Main execution
if __name__ == "__main__":
    optimizer = RSIParameterOptimizer()
    
    # Test symbols from your watchlist
    symbols = ['AAPL', 'MSFT']
    
    for symbol in symbols:
        results = optimizer.optimize_parameters(symbol)
        optimizer.print_optimization_summary(symbol, results)
        optimizer.save_results(symbol, results)
        
        # Get best parameters for implementation
        best_sharpe = optimizer.find_best_parameters(results, 'sharpe_ratio')
        
        if best_sharpe:
            print(f"\n🎯 RECOMMENDED PARAMETERS FOR {symbol}:")
            print(f"RSI_PERIOD={best_sharpe.rsi_period}")
            print(f"RSI_OVERSOLD={best_sharpe.oversold_threshold}")
            print(f"RSI_OVERBOUGHT={best_sharpe.overbought_threshold}")
        
        print("\n" + "="*80 + "\n")