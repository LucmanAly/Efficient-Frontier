"""
Efficient Frontier Portfolio Optimizer
A modular implementation for portfolio optimization and visualization
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from datetime import datetime, timedelta
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class PortfolioOptimizer:
    """
    A class to compute and visualize the efficient frontier for a portfolio of assets.
    """
    
    def __init__(self, tickers: List[str], start_date: str = None, end_date: str = None):
        """
        Initialize the optimizer with tickers and date range.
        
        Args:
            tickers: List of stock ticker symbols
            start_date: Start date for historical data (YYYY-MM-DD)
            end_date: End date for historical data (YYYY-MM-DD)
        """
        self.tickers = tickers
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.start_date = start_date or (datetime.now() - timedelta(days=365*3)).strftime('%Y-%m-%d')
        
        self.prices = None
        self.returns = None
        self.mean_returns = None
        self.cov_matrix = None
        self.rf_rate = 0.02  # Risk-free rate (2% annualized)
        
    def fetch_data(self) -> pd.DataFrame:
        """
        Fetch historical adjusted close prices using yfinance.
        
        Returns:
            DataFrame with adjusted close prices
        """
        print(f"Fetching data for {', '.join(self.tickers)}...")
        print(f"Period: {self.start_date} to {self.end_date}")
        
        data = yf.download(self.tickers, start=self.start_date, end=self.end_date, progress=False)
        
        # Handle different yfinance return structures
        if len(self.tickers) == 1:
            # Single ticker returns a simple DataFrame
            if 'Adj Close' in data.columns:
                self.prices = data['Adj Close'].to_frame()
                self.prices.columns = self.tickers
            else:
                self.prices = data[['Close']].copy()
                self.prices.columns = self.tickers
        else:
            # Multiple tickers - check if MultiIndex or regular columns
            if isinstance(data.columns, pd.MultiIndex):
                if 'Adj Close' in data.columns.get_level_values(0):
                    self.prices = data['Adj Close']
                else:
                    self.prices = data['Close']
            else:
                # Flat structure (newer yfinance versions)
                adj_close_cols = [col for col in data.columns if 'Adj Close' in str(col) or col in self.tickers]
                if adj_close_cols:
                    self.prices = data[adj_close_cols]
                    # Clean column names if needed
                    if isinstance(self.prices.columns[0], tuple):
                        self.prices.columns = [col[1] if isinstance(col, tuple) else col for col in self.prices.columns]
                else:
                    self.prices = data
        
        # Drop any NaN values
        self.prices = self.prices.dropna()
        
        # Ensure we have the right columns
        if list(self.prices.columns) != self.tickers:
            # Try to match columns to tickers
            available_cols = [col for col in self.prices.columns if col in self.tickers]
            if available_cols:
                self.prices = self.prices[available_cols]
                self.tickers = available_cols
        
        print(f"✓ Data fetched: {len(self.prices)} trading days")
        print(f"✓ Tickers loaded: {', '.join(self.prices.columns)}\n")
        return self.prices
    
    def calculate_returns(self) -> pd.DataFrame:
        """
        Calculate daily log returns and annualized statistics.
        
        Returns:
            DataFrame with daily returns
        """
        # Daily log returns
        self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
        
        # Annualized mean returns (assuming 252 trading days)
        self.mean_returns = self.returns.mean() * 252
        
        # Annualized covariance matrix
        self.cov_matrix = self.returns.cov() * 252
        
        return self.returns
    
    def portfolio_stats(self, weights: np.ndarray) -> Tuple[float, float]:
        """
        Calculate portfolio return and volatility.
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            Tuple of (return, volatility)
        """
        portfolio_return = np.sum(self.mean_returns * weights)
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        
        return portfolio_return, portfolio_vol
    
    def negative_sharpe_ratio(self, weights: np.ndarray) -> float:
        """
        Calculate negative Sharpe ratio for minimization.
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            Negative Sharpe ratio
        """
        p_return, p_vol = self.portfolio_stats(weights)
        return -(p_return - self.rf_rate) / p_vol
    
    def minimize_volatility(self, target_return: float) -> Dict:
        """
        Minimize portfolio volatility for a given target return.
        
        Args:
            target_return: Target portfolio return
            
        Returns:
            Optimization result dictionary
        """
        n_assets = len(self.tickers)
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Weights sum to 1
            {'type': 'eq', 'fun': lambda w: self.portfolio_stats(w)[0] - target_return}  # Target return
        ]
        
        # Bounds: weights between 0 and 1 (long-only)
        bounds = tuple((0, 1) for _ in range(n_assets))
        
        # Initial guess: equal weights
        init_weights = np.array([1/n_assets] * n_assets)
        
        # Optimize
        result = minimize(
            lambda w: self.portfolio_stats(w)[1],  # Minimize volatility
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        return result
    
    def maximize_sharpe_ratio(self) -> Dict:
        """
        Find portfolio with maximum Sharpe ratio.
        
        Returns:
            Optimization result dictionary
        """
        n_assets = len(self.tickers)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = tuple((0, 1) for _ in range(n_assets))
        init_weights = np.array([1/n_assets] * n_assets)
        
        result = minimize(
            self.negative_sharpe_ratio,
            init_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        return result
    
    def generate_efficient_frontier(self, n_portfolios: int = 100) -> pd.DataFrame:
        """
        Generate the efficient frontier by optimizing across different return levels.
        
        Args:
            n_portfolios: Number of portfolios to generate
            
        Returns:
            DataFrame with efficient frontier portfolios
        """
        print("Generating efficient frontier...")
        
        # Find min and max return levels
        min_return = self.mean_returns.min()
        max_return = self.mean_returns.max()
        
        target_returns = np.linspace(min_return, max_return, n_portfolios)
        
        efficient_portfolios = []
        
        for target in target_returns:
            try:
                result = self.minimize_volatility(target)
                if result.success:
                    p_return, p_vol = self.portfolio_stats(result.x)
                    efficient_portfolios.append({
                        'Return': p_return,
                        'Volatility': p_vol,
                        'Sharpe': (p_return - self.rf_rate) / p_vol,
                        'Weights': result.x
                    })
            except:
                continue
        
        frontier_df = pd.DataFrame(efficient_portfolios)
        print(f"✓ Generated {len(frontier_df)} efficient portfolios\n")
        
        return frontier_df
    
    def plot_efficient_frontier(self, frontier_df: pd.DataFrame, show_assets: bool = True):
        """
        Visualize the efficient frontier.
        
        Args:
            frontier_df: DataFrame with efficient frontier data
            show_assets: Whether to plot individual assets
        """
        plt.figure(figsize=(12, 8))
        
        # Plot efficient frontier
        plt.plot(frontier_df['Volatility'], frontier_df['Return'], 
                'b-', linewidth=3, label='Efficient Frontier')
        
        # Find and plot max Sharpe ratio portfolio
        max_sharpe_idx = frontier_df['Sharpe'].idxmax()
        max_sharpe_port = frontier_df.loc[max_sharpe_idx]
        
        plt.scatter(max_sharpe_port['Volatility'], max_sharpe_port['Return'],
                   marker='*', s=500, c='gold', edgecolors='black', 
                   label=f'Max Sharpe Ratio ({max_sharpe_port["Sharpe"]:.2f})')
        
        # Find and plot minimum volatility portfolio
        min_vol_idx = frontier_df['Volatility'].idxmin()
        min_vol_port = frontier_df.loc[min_vol_idx]
        
        plt.scatter(min_vol_port['Volatility'], min_vol_port['Return'],
                   marker='*', s=500, c='red', edgecolors='black',
                   label='Minimum Volatility')
        
        # Plot individual assets
        if show_assets:
            for ticker in self.tickers:
                asset_return = self.mean_returns[ticker]
                asset_vol = np.sqrt(self.cov_matrix.loc[ticker, ticker])
                plt.scatter(asset_vol, asset_return, marker='o', s=150, 
                           label=ticker, alpha=0.7)
        
        plt.xlabel('Volatility (Standard Deviation)', fontsize=12)
        plt.ylabel('Expected Return', fontsize=12)
        plt.title('Efficient Frontier - Portfolio Optimization', fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return max_sharpe_port, min_vol_port
    
    def print_portfolio_summary(self, weights: np.ndarray, portfolio_name: str = "Portfolio"):
        """
        Print a summary of portfolio allocation and statistics.
        
        Args:
            weights: Portfolio weights
            portfolio_name: Name of the portfolio
        """
        p_return, p_vol = self.portfolio_stats(weights)
        sharpe = (p_return - self.rf_rate) / p_vol
        
        print(f"\n{'='*60}")
        print(f"{portfolio_name} Summary")
        print(f"{'='*60}")
        print(f"Expected Annual Return: {p_return*100:.2f}%")
        print(f"Annual Volatility: {p_vol*100:.2f}%")
        print(f"Sharpe Ratio: {sharpe:.2f}")
        print(f"\nAsset Allocation:")
        print(f"{'-'*60}")
        
        for ticker, weight in zip(self.tickers, weights):
            print(f"{ticker:>8s}: {weight*100:>6.2f}%")
        print(f"{'='*60}\n")


def main():
    """
    Main execution function demonstrating the efficient frontier analysis.
    """
    # Define portfolio
    #tickers = ['XOM', 'MSFT', 'NEE', 'JNJ', 'GLD', 'JPM', 'TLT', 'V', 'WMT', 'PG']
    tickers = ['MA','V']
    
    # Initialize optimizer
    optimizer = PortfolioOptimizer(tickers, start_date='2021-01-01')
    
    # Fetch data and calculate returns
    optimizer.fetch_data()
    optimizer.calculate_returns()
    
    # Generate efficient frontier
    frontier_df = optimizer.generate_efficient_frontier(n_portfolios=100)
    
    # Find optimal portfolios
    print("Finding optimal portfolios...")
    max_sharpe_result = optimizer.maximize_sharpe_ratio()
    
    # Print summaries
    optimizer.print_portfolio_summary(max_sharpe_result.x, "Maximum Sharpe Ratio Portfolio")
    
    # Visualize
    max_sharpe_port, min_vol_port = optimizer.plot_efficient_frontier(frontier_df)
    
    # Print minimum volatility portfolio
    optimizer.print_portfolio_summary(min_vol_port['Weights'], "Minimum Volatility Portfolio")
    
    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    main()