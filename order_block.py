"""
Order Block detection helpers

Provides: detect_order_block_bullish(df), detect_order_block_bearish(df)
"""
from typing import Any
import pandas as pd


def detect_order_block_bullish(df: pd.DataFrame) -> pd.Series:
    """Detect Bullish Order Block.

    Definition: Last bearish candle (Close < Open) before a sequence of 3 candles
    that results in price closing higher than the bearish candle's High.
    """
    bearish = df['Close'] < df['Open']
    order_block = pd.Series(False, index=df.index)

    for i in range(len(df) - 3):
        if bearish.iloc[i]:
            future_closes = df['Close'].iloc[i+1:i+4]
            bearish_high = df['High'].iloc[i]

            if (future_closes > bearish_high).any():
                order_block.iloc[i] = True

    return order_block


def detect_order_block_bearish(df: pd.DataFrame) -> pd.Series:
    """Detect Bearish Order Block.

    Definition: Last bullish candle (Close > Open) before a sequence of 3 candles
    that results in price closing lower than the bullish candle's Low.
    """
    bullish = df['Close'] > df['Open']
    order_block = pd.Series(False, index=df.index)

    for i in range(len(df) - 3):
        if bullish.iloc[i]:
            future_closes = df['Close'].iloc[i+1:i+4]
            bullish_low = df['Low'].iloc[i]

            if (future_closes < bullish_low).any():
                order_block.iloc[i] = True

    return order_block
