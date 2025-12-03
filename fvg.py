"""
Fair Value Gap (FVG) detection helpers

Provides: detect_fair_value_gap_bullish(df), detect_fair_value_gap_bearish(df)
"""
from typing import Any
import pandas as pd


def detect_fair_value_gap_bullish(df: pd.DataFrame) -> pd.Series:
    """Detect Bullish Fair Value Gap.

    Definition: Low of candle i > High of candle i-2
    """
    fvg_bullish = df['Low'] > df['High'].shift(2)
    return fvg_bullish


def detect_fair_value_gap_bearish(df: pd.DataFrame) -> pd.Series:
    """Detect Bearish Fair Value Gap.

    Definition: High of candle i < Low of candle i-2
    """
    fvg_bearish = df['High'] < df['Low'].shift(2)
    return fvg_bearish
