"""
Inside Bar reversal detection helpers.

Provides: detect_inside_bar_bullish(df), detect_inside_bar_bearish(df)
"""
import pandas as pd


def _base_inside_bar(df: pd.DataFrame) -> pd.Series:
    """Return boolean Series for generic inside bar definition."""
    return (
        (df['High'] < df['High'].shift(1)) &
        (df['Low'] > df['Low'].shift(1))
    )


def detect_inside_bar_bullish(df: pd.DataFrame) -> pd.Series:
    """Inside Bar with bearish mother bar signaling bullish reversal."""
    inside_bar = _base_inside_bar(df)
    mother_bar_bearish = df['Close'].shift(1) < df['Open'].shift(1)
    return inside_bar & mother_bar_bearish


def detect_inside_bar_bearish(df: pd.DataFrame) -> pd.Series:
    """Inside Bar with bullish mother bar signaling bearish reversal."""
    inside_bar = _base_inside_bar(df)
    mother_bar_bullish = df['Close'].shift(1) > df['Open'].shift(1)
    return inside_bar & mother_bar_bullish
