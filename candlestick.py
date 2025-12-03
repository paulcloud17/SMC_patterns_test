"""
Academic Research: Statistical Efficacy of Candlestick Patterns in S&P 500 Futures
==================================================================================

This script tests whether Inside Bars, Fair Value Gaps, and Order Blocks provide
statistically significant edge compared to random noise using Monte Carlo simulation.

Author: Pavel Mráček
Date: 2025
"""

import os
import gzip
import json
from pathlib import Path
from typing import Tuple, Dict, List
import warnings

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = "data"
FORWARD_PERIODS = [1, 5, 10]  # Number of candles to look ahead
MONTE_CARLO_ITERATIONS = 1000  # Number of bootstrap simulations
RANDOM_SEED = 42  # For reproducibility
 
# Timeframes to analyze (timeframe label -> data filename)
TIMEFRAMES = {
    '1h': 'es_data_1h.jsonl.gz',
    '1m': 'es_data_1m.jsonl.gz'
}

np.random.seed(RANDOM_SEED)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_jsonl_gz_files(path: str) -> pd.DataFrame:
    """
    Load .jsonl.gz data from a directory (all files) or a specific file path and
    combine into a single DataFrame while normalizing column names.
    
    Parameters:
    -----------
    path : str
        Path to directory containing .jsonl.gz files or a single .jsonl.gz file
        
    Returns:
    --------
    pd.DataFrame
        Combined DataFrame with datetime index, sorted chronologically
    """
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if path_obj.is_dir():
        print(f"Loading data from directory {path_obj}...")
        gz_files = sorted(path_obj.glob("*.jsonl.gz"))
        if not gz_files:
            raise FileNotFoundError(f"No .jsonl.gz files found in {path}")
    else:
        if path_obj.suffixes[-2:] != ['.jsonl', '.gz'] and path_obj.suffix != '.gz':
            warnings.warn(f"Expected a .jsonl.gz file, got {path_obj.name}. Continuing anyway.")
        print(f"Loading data from file {path_obj}...")
        gz_files = [path_obj]

    all_data = []
    
    for file_path in gz_files:
        print(f"  Reading {file_path.name}...")
        with gzip.open(file_path, 'rt', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    all_data.append(record)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_data)
    
    # Determine timestamp column if available
    timestamp_col = None
    for candidate in ('t', 'timestamp', 'time'):
        if candidate in df.columns:
            timestamp_col = candidate
            break

    if timestamp_col:
        timestamp_series = df[timestamp_col]
        try:
            df['datetime'] = pd.to_datetime(timestamp_series, unit='ms')
        except (ValueError, TypeError):
            df['datetime'] = pd.to_datetime(timestamp_series)
        if timestamp_col != 'datetime':
            df = df.drop(columns=[timestamp_col])
    else:
        warnings.warn(
            "No timestamp column found in data; falling back to sequential index."
        )
        df['datetime'] = np.arange(len(df))

    # Set datetime/sequential index and sort to enforce chronological order
    df = df.set_index('datetime').sort_index()

    # Normalize OHLCV columns across legacy and new feeds
    column_aliases = {
        'Open': ['Open', 'open', 'o'],
        'High': ['High', 'high', 'h'],
        'Low': ['Low', 'low', 'l'],
        'Close': ['Close', 'close', 'c'],
        'Volume': ['Volume', 'volume', 'v']
    }

    rename_map = {}
    for canonical, aliases in column_aliases.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical
                break
        else:
            raise KeyError(f"Missing required column for {canonical} in {path}")

    df = df.rename(columns=rename_map)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    print(f"Loaded {len(df)} candles from {df.index[0]} to {df.index[-1]}\n")
    
    return df


# ============================================================================
# PATTERN DETECTION FUNCTIONS
# ============================================================================

from inside_bar import detect_inside_bar_bullish, detect_inside_bar_bearish
from fvg import detect_fair_value_gap_bullish, detect_fair_value_gap_bearish
from order_block import detect_order_block_bullish, detect_order_block_bearish


# ============================================================================
# PERFORMANCE MEASUREMENT
# ============================================================================

def calculate_forward_returns(df: pd.DataFrame, signal: pd.Series, 
                              periods: List[int], direction: str = 'long') -> Dict[int, pd.Series]:
    """
    Calculate forward returns for given signal over multiple time horizons.
    
    Parameters:
    -----------
    df : pd.DataFrame
        OHLCV DataFrame
    signal : pd.Series
        Boolean series indicating pattern occurrences
    periods : List[int]
        List of forward-looking periods (in candles)
    direction : str
        'long' for bullish patterns, 'short' for bearish patterns
        
    Returns:
    --------
    Dict[int, pd.Series]
        Dictionary mapping period -> Series of returns for each signal
    """
    returns_dict = {}
    
    for n in periods:
        # Calculate forward return: (Close[t+N] - Close[t]) / Close[t]
        forward_close = df['Close'].shift(-n)
        forward_return = (forward_close - df['Close']) / df['Close']
        
        # Invert returns for bearish patterns
        if direction == 'short':
            forward_return = -forward_return
        
        # Extract returns only where signal is True
        returns_dict[n] = forward_return[signal]
    
    return returns_dict


def backtest_limit_strategy(
    df: pd.DataFrame,
    signals: pd.Series,
    direction: str,
    wait_periods: int = 10,
    risk_reward_ratio: float = 2.0,
    confirmation_delay: int = 3
) -> Dict[str, float]:
    """Simulate limit-order execution for zone-based strategies.

    Parameters mirror spec: wait for price to revisit zone after a confirmation delay
    (matching order-block validation), then manage SL/TP in R multiples.
    Returns summary stats keyed by total_trades, win_rate, avg_return_R.
    """

    if wait_periods <= 0:
        wait_periods = 1

    if risk_reward_ratio <= 0:
        raise ValueError("risk_reward_ratio must be positive")

    signals = signals.fillna(False).astype(bool)
    trade_results: List[float] = []
    signal_positions = np.flatnonzero(signals.to_numpy())

    last_index = len(df)

    for idx in signal_positions:
        if idx >= last_index:
            continue

        row = df.iloc[idx]

        if direction == 'long':
            entry = row['High']
            stop = row['Low']
            risk = entry - stop
            take_profit = entry + risk * risk_reward_ratio
        elif direction == 'short':
            entry = row['Low']
            stop = row['High']
            risk = stop - entry
            take_profit = entry - risk * risk_reward_ratio
        else:
            raise ValueError("direction must be 'long' or 'short'")

        # Skip trades with invalid risk (flat candle)
        if risk <= 0:
            continue

        fill_idx = None
        max_wait_idx = min(idx + wait_periods + 1, last_index)
        start_search_idx = min(idx + confirmation_delay + 1, max_wait_idx)

        for j in range(start_search_idx, max_wait_idx):
            candle = df.iloc[j]
            if direction == 'long':
                if candle['Low'] <= entry:
                    fill_idx = j
                    break
            else:  # short
                if candle['High'] >= entry:
                    fill_idx = j
                    break

        if fill_idx is None:
            continue  # limit never filled

        outcome = 0.0  # default breakeven if neither TP nor SL hit

        for k in range(fill_idx, last_index):
            candle = df.iloc[k]
            if direction == 'long':
                if candle['Low'] <= stop:
                    outcome = -1.0
                    break
                if candle['High'] >= take_profit:
                    outcome = risk_reward_ratio
                    break
            else:  # short
                if candle['High'] >= stop:
                    outcome = -1.0
                    break
                if candle['Low'] <= take_profit:
                    outcome = risk_reward_ratio
                    break

        trade_results.append(outcome)

    total_trades = len(trade_results)
    wins = sum(1 for r in trade_results if r > 0)
    win_rate = wins / total_trades if total_trades else 0.0
    avg_return = float(np.mean(trade_results)) if trade_results else 0.0

    return {
        'total_trades': total_trades,
        'win_rate': win_rate,
        'avg_return_R': avg_return,
        'outcomes': trade_results
    }


# ============================================================================
# STATISTICAL VALIDATION (MONTE CARLO BOOTSTRAP)
# ============================================================================

def monte_carlo_null_model(df: pd.DataFrame, num_trades: int, 
                          periods: List[int], iterations: int = 1000,
                          direction: str = 'long') -> Dict[int, np.ndarray]:
    """
    Generate null distribution by randomly sampling entry points.
    
    Parameters:
    -----------
    df : pd.DataFrame
        OHLCV DataFrame
    num_trades : int
        Number of random trades to simulate (matching pattern count)
    periods : List[int]
        Forward-looking periods
    iterations : int
        Number of Monte Carlo simulations
    direction : str
        'long' or 'short'
        
    Returns:
    --------
    Dict[int, np.ndarray]
        Dictionary mapping period -> array of mean returns for each iteration
    """
    null_distributions = {n: [] for n in periods}
    
    # Valid indices (exclude last N candles to allow forward return calculation)
    max_period = max(periods)
    valid_indices = np.arange(len(df) - max_period)
    
    print(f"    Running {iterations} Monte Carlo simulations with {num_trades} random trades each...")
    
    for iteration in range(iterations):
        # Randomly select entry points
        random_indices = np.random.choice(valid_indices, size=num_trades, replace=False)
        
        for n in periods:
            # Calculate forward returns for random entries
            forward_close = df['Close'].iloc[random_indices + n].values
            entry_close = df['Close'].iloc[random_indices].values
            
            returns = (forward_close - entry_close) / entry_close
            
            if direction == 'short':
                returns = -returns
            
            null_distributions[n].append(np.mean(returns))
    
    # Convert to numpy arrays
    null_distributions = {n: np.array(v) for n, v in null_distributions.items()}
    
    return null_distributions


def calculate_p_value(pattern_mean: float, null_distribution: np.ndarray) -> float:
    """
    Calculate p-value: percentage of null samples that performed better than pattern.
    
    Parameters:
    -----------
    pattern_mean : float
        Mean return of the pattern
    null_distribution : np.ndarray
        Array of mean returns from null model
        
    Returns:
    --------
    float
        P-value (lower is better for positive returns)
    """
    # For positive pattern returns: what % of null performed better?
    # For negative pattern returns: what % of null performed worse?
    if pattern_mean >= 0:
        p_value = np.mean(null_distribution >= pattern_mean)
    else:
        p_value = np.mean(null_distribution <= pattern_mean)
    
    return p_value


# ============================================================================
# ANALYSIS AND REPORTING
# ============================================================================

def analyze_pattern(df: pd.DataFrame, pattern_name: str, signal: pd.Series,
                   periods: List[int], direction: str = 'long') -> Dict:
    """
    Comprehensive analysis of a single pattern including Monte Carlo validation.
    
    Parameters:
    -----------
    df : pd.DataFrame
        OHLCV DataFrame
    pattern_name : str
        Name of the pattern for reporting
    signal : pd.Series
        Boolean series indicating pattern occurrences
    periods : List[int]
        Forward-looking periods
    direction : str
        'long' or 'short'
        
    Returns:
    --------
    Dict
        Analysis results including statistics and null distributions
    """
    print(f"\n{'='*70}")
    print(f"Analyzing: {pattern_name}")
    print(f"{'='*70}")
    
    num_signals = signal.sum()
    print(f"  Pattern occurrences: {num_signals}")
    
    if num_signals == 0:
        print(f"  WARNING: No occurrences found for {pattern_name}")
        return None
    
    # Calculate forward returns
    returns_dict = calculate_forward_returns(df, signal, periods, direction)
    
    # Run Monte Carlo simulation
    null_distributions = monte_carlo_null_model(
        df, num_signals, periods, MONTE_CARLO_ITERATIONS, direction
    )
    
    # Compile results
    results = {
        'pattern_name': pattern_name,
        'count': num_signals,
        'direction': direction,
        'periods': {}
    }
    
    for n in periods:
        returns = returns_dict[n].dropna()
        
        if len(returns) == 0:
            continue
        
        win_rate = (returns > 0).mean()
        mean_return = returns.mean()
        median_return = returns.median()
        std_return = returns.std()
        
        # Calculate p-value
        p_value = calculate_p_value(mean_return, null_distributions[n])
        
        results['periods'][n] = {
            'returns': returns.values,
            'win_rate': win_rate,
            'mean_return': mean_return,
            'median_return': median_return,
            'std_return': std_return,
            'p_value': p_value,
            'null_distribution': null_distributions[n]
        }
        
        print(f"\n  Period: {n} candles")
        print(f"    Valid trades: {len(returns)}")
        print(f"    Win rate: {win_rate:.2%}")
        print(f"    Mean return: {mean_return:.4%}")
        print(f"    Median return: {median_return:.4%}")
        print(f"    Std dev: {std_return:.4%}")
        print(f"    P-value: {p_value:.4f} {'***' if p_value < 0.05 else '**' if p_value < 0.10 else '*' if p_value < 0.15 else ''}")
    
    return results


def create_summary_table(all_results: List[Dict], period: int) -> pd.DataFrame:
    """
    Create summary table for all patterns at a specific period.
    
    Parameters:
    -----------
    all_results : List[Dict]
        List of analysis results for all patterns
    period : int
        Forward-looking period to summarize
        
    Returns:
    --------
    pd.DataFrame
        Summary table
    """
    summary_data = []
    
    for result in all_results:
        if result is None or period not in result['periods']:
            continue
        
        stats = result['periods'][period]
        
        summary_data.append({
            'Pattern': result['pattern_name'],
            'Direction': result['direction'].capitalize(),
            'Count': result['count'],
            'Win Rate': f"{stats['win_rate']:.2%}",
            'Mean Return': f"{stats['mean_return']:.4%}",
            'Median Return': f"{stats['median_return']:.4%}",
            'Std Dev': f"{stats['std_return']:.4%}",
            'P-Value': f"{stats['p_value']:.4f}",
            'Significant': '***' if stats['p_value'] < 0.05 else '**' if stats['p_value'] < 0.10 else '*' if stats['p_value'] < 0.15 else ''
        })
    
    return pd.DataFrame(summary_data)


def plot_return_distributions(all_results: List[Dict], period: int, save_path: str = None):
    """
    Create histogram comparing pattern returns vs null distribution.
    
    Parameters:
    -----------
    all_results : List[Dict]
        List of analysis results for all patterns
    period : int
        Forward-looking period to plot
    save_path : str, optional
        Path to save figure
    """
    # Filter valid results
    valid_results = [r for r in all_results if r is not None and period in r['periods']]
    
    if not valid_results:
        print(f"No valid results to plot for period {period}")
        return
    
    # Create subplots
    n_patterns = len(valid_results)
    fig, axes = plt.subplots(n_patterns, 1, figsize=(12, 4 * n_patterns))
    
    if n_patterns == 1:
        axes = [axes]
    
    for idx, result in enumerate(valid_results):
        ax = axes[idx]
        stats = result['periods'][period]
        
        # Plot null distribution
        ax.hist(stats['null_distribution'] * 100, bins=50, alpha=0.5, 
               label='Null Model (Random)', color='gray', density=True)
        
        # Plot pattern returns
        ax.hist(stats['returns'] * 100, bins=50, alpha=0.7, 
               label=f'{result["pattern_name"]}', color='blue', density=True)
        
        # Add vertical lines for means
        ax.axvline(stats['null_distribution'].mean() * 100, 
                  color='gray', linestyle='--', linewidth=2, label='Null Mean')
        ax.axvline(stats['mean_return'] * 100, 
                  color='red', linestyle='--', linewidth=2, label='Pattern Mean')
        
        ax.set_xlabel('Return (%)')
        ax.set_ylabel('Density')
        ax.set_title(f'{result["pattern_name"]} ({result["direction"].capitalize()}) - {period} Candle Forward Return\n'
                    f'P-value: {stats["p_value"]:.4f} | Win Rate: {stats["win_rate"]:.2%}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nSaved plot to {save_path}")
    
    plt.show()


def plot_order_block_backtest(results: List[Dict], timeframe: str, save_path: str = None):
    """Visualize Order Block limit strategy vs random benchmark."""
    if not results:
        print("No Order Block results to plot.")
        return

    labels = [r['label'] for r in results]
    x = np.arange(len(labels))
    width = 0.35

    strategy_win = [r['strategy_win_rate'] * 100 for r in results]
    random_win = [r['random_win_rate'] * 100 for r in results]
    strategy_R = [r['strategy_avg_return'] for r in results]
    random_R = [r['random_avg_return'] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax0, ax1 = axes
    ax0.bar(x - width/2, strategy_win, width, label='Strategy')
    ax0.bar(x + width/2, random_win, width, label='Random')
    ax0.set_title(f'Order Block Win Rate ({timeframe})')
    ax0.set_ylabel('Win Rate (%)')
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=20, ha='right')
    ax0.legend()
    ax0.grid(True, axis='y', alpha=0.3)

    ax1.bar(x - width/2, strategy_R, width, label='Strategy')
    ax1.bar(x + width/2, random_R, width, label='Random')
    ax1.set_title(f'Order Block Avg Return ({timeframe})')
    ax1.set_ylabel('Average Return (R)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha='right')
    ax1.legend()
    ax1.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved Order Block plot to {save_path}")

    plt.show()


def plot_limit_density(strategy_outcomes: List[float], random_outcomes: List[float], label: str, timeframe: str):
    """Vykreslí histogram výnosů pro limitní strategii vs náhoda."""
    if not strategy_outcomes or not random_outcomes:
        print(f"Skipping plot for {label} (no data)")
        return

    plt.figure(figsize=(10, 6))

    # Random benchmark (gray)
    sns.kdeplot(random_outcomes, fill=True, color='gray', alpha=0.3, label='Random (Null Model)', bw_adjust=1.5)

    # Strategy plot (blue)
    sns.kdeplot(strategy_outcomes, fill=True, color='blue', alpha=0.3, label='Strategy', bw_adjust=1.5)

    # Means
    plt.axvline(np.mean(random_outcomes), color='gray', linestyle='--')
    plt.axvline(np.mean(strategy_outcomes), color='blue', linestyle='--')

    plt.title(f'{label} - Return Density ({timeframe})')
    plt.xlabel('Return (R-multiples)')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Saving
    safe_label = label.replace(" ", "_").replace("(", "").replace(")", "").lower()
    save_path = f'density_{safe_label}_{timeframe}.png'
    plt.savefig(save_path)
    print(f"Saved density plot to {save_path}")
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function for pattern analysis.
    """
    print("="*70)
    print("CANDLESTICK PATTERN STATISTICAL ANALYSIS")
    print("S&P 500 Futures Market")
    print("="*70)
    
    # Loop through configured timeframes mapped to explicit files
    for timeframe, filename in TIMEFRAMES.items():
        data_path = os.path.join(DATA_DIR, filename)
        print(f"\n{'='*70}")
        print(f"Processing timeframe: {timeframe} (data source: {data_path})")
        print(f"{'='*70}")

        # Load data for this timeframe
        try:
            df = load_jsonl_gz_files(data_path)
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            continue

        # Detect all patterns
        print("Detecting patterns...")
        patterns = {
            'Inside Bar (Bullish Reversal)': {
                'signal': detect_inside_bar_bullish(df),
                'direction': 'long'
            },
            'Inside Bar (Bearish Reversal)': {
                'signal': detect_inside_bar_bearish(df),
                'direction': 'short'
            },
            'Fair Value Gap (Bullish)': {
                'signal': detect_fair_value_gap_bullish(df),
                'direction': 'long'
            },
            'Fair Value Gap (Bearish)': {
                'signal': detect_fair_value_gap_bearish(df),
                'direction': 'short'
            }
        }

        # Analyze each pattern for this timeframe
        all_results = []
        for pattern_name, pattern_info in patterns.items():
            result = analyze_pattern(
                df,
                pattern_name,
                pattern_info['signal'],
                FORWARD_PERIODS,
                pattern_info['direction']
            )
            all_results.append(result)

        # Generate summary tables and visualizations for Inside Bar & FVG (legacy graphs)
        print("\n" + "="*70)
        print("SUMMARY TABLES")
        print("="*70)

        for period in FORWARD_PERIODS:
            print(f"\n{period}-Candle Forward Returns ({timeframe}):")
            print("-" * 70)
            summary_df = create_summary_table(all_results, period)
            print(summary_df.to_string(index=False))
            print("\nSignificance levels: *** p<0.05, ** p<0.10, * p<0.15")

        print("\n" + "="*70)
        print("GENERATING VISUALIZATIONS")
        print("="*70)

        for period in FORWARD_PERIODS:
            save_name = f'pattern_analysis_{period}candles_{timeframe}.png'
            plot_return_distributions(all_results, period,
                                     save_path=save_name)

        # Specialized backtest for Order Blocks using limit strategy
        print("\n" + "="*70)
        print("=== ORDER BLOCK LIMIT STRATEGY BACKTEST ===")
        print("="*70)

        ob_bullish_signal = detect_order_block_bullish(df)
        ob_bearish_signal = detect_order_block_bearish(df)

        ob_configs = [
            (
                "Order Block (Bullish)",
                ob_bullish_signal,
                'long',
                df['Close'] < df['Open']
            ),
            (
                "Order Block (Bearish)",
                ob_bearish_signal,
                'short',
                df['Close'] > df['Open']
            ),
        ]

        def run_random_benchmark(base_signal: pd.Series, direction: str, color_mask: pd.Series,
                                  iterations: int = 20) -> Dict[str, float]:
            signal_count = int(base_signal.sum())
            if signal_count == 0:
                return {'win_rate': 0.0, 'avg_return_R': 0.0, 'outcomes': []}

            base_bool = base_signal.fillna(False).astype(bool)
            candidate_mask = color_mask & (~base_bool)
            candidate_indices = np.flatnonzero(candidate_mask.to_numpy())

            if candidate_indices.size == 0:
                return {'win_rate': 0.0, 'avg_return_R': 0.0, 'outcomes': []}

            win_rates = []
            avg_returns = []
            all_outcomes: List[float] = []

            for _ in range(iterations):
                replace = candidate_indices.size < signal_count
                sampled_indices = np.random.choice(candidate_indices, size=signal_count, replace=replace)
                random_signal = pd.Series(False, index=base_signal.index)
                random_signal.iloc[sampled_indices] = True
                stats = backtest_limit_strategy(
                    df,
                    random_signal,
                    direction,
                    wait_periods=10,
                    risk_reward_ratio=2.0
                )
                win_rates.append(stats['win_rate'])
                avg_returns.append(stats['avg_return_R'])
                all_outcomes.extend(stats['outcomes'])

            return {
                'win_rate': float(np.mean(win_rates)) if win_rates else 0.0,
                'avg_return_R': float(np.mean(avg_returns)) if avg_returns else 0.0,
                'outcomes': all_outcomes
            }

        ob_plot_results = []

        for label, signal_series, dir_side, color_mask in ob_configs:
            stats = backtest_limit_strategy(
                df,
                signal_series,
                dir_side,
                wait_periods=10,
                risk_reward_ratio=2.0
            )

            random_stats = run_random_benchmark(signal_series, dir_side, color_mask)

            win_rate = stats['win_rate'] * 100
            avg_return = stats['avg_return_R']
            rand_win = random_stats['win_rate'] * 100
            rand_return = random_stats['avg_return_R']

            edge_win = win_rate - rand_win
            edge_return = avg_return - rand_return

            print(f"--- {label} Limit Strategy ---")
            print(f"Strategy: Win Rate {win_rate:.1f}%, Avg Return {avg_return:.2f} R")
            print(f"Random:   Win Rate {rand_win:.1f}%, Avg Return {rand_return:.2f} R")
            print(f"Edge:     {edge_win:+.1f}% Win Rate, {edge_return:+.2f} R")
            print("")

            ob_plot_results.append({
                'label': label,
                'strategy_win_rate': stats['win_rate'],
                'strategy_avg_return': avg_return,
                'random_win_rate': random_stats['win_rate'],
                'random_avg_return': rand_return
            })

            plot_limit_density(
                stats['outcomes'],
                random_stats['outcomes'],
                label,
                timeframe
            )

        plot_order_block_backtest(
            ob_plot_results,
            timeframe,
            save_path=f'order_block_limit_{timeframe}.png'
        )

        print("\n" + "="*70)
        print(f"ANALYSIS COMPLETE FOR {timeframe}")
        print("="*70)
    print("\nInterpretation Guide:")
    print("- P-value < 0.05: Statistically significant at 95% confidence")
    print("- P-value < 0.10: Statistically significant at 90% confidence")
    print("- Lower p-values indicate the pattern performs better than random chance")
    print("- Win rate > 50% suggests directional edge")
    print("- Compare mean return against null distribution mean")


if __name__ == "__main__":
    main()
