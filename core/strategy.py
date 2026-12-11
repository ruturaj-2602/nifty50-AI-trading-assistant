"""
Unified Intraday Strategy Engine for NIFTY 50 Options (`ORB Momentum Pro`).
Single source of truth shared identically by backtesting, live scanning, and paper tracking.

Rules:
- Trend Alignment: Close vs VWAP, 5m SuperTrend, EMA_9 vs EMA_21, RSI 52-74 CE / 26-48 PE.
- Opening Range Breakout + Rising Momentum: `orb_pos == +1/-1`, `ADX >= 18.0` & rising (`ADX > prev_ADX`).
- Anti-Exhaustion & Candle Confirmation: Entry bar must close in trend direction & beat prev_close,
  and same-day 1-hour Spot move must stay within +/-4.0 * ATR (prevents chasing exhausted 2h tops).
- Discipline: 09:25-14:30 IST window, 1 open position per direction (CE / PE, opposite side allowed),
  unlimited winning trades/day, 2-loss daily safety stop, 10-min post-exit same-side & post-SL cooldowns.
"""
from datetime import time as dtime
from typing import Optional, Tuple
import pandas as pd

from config import STRATEGY


def get_intraday_1h_ref_close(df_feat: pd.DataFrame, bar_idx: int) -> float:
    """
    Returns the reference close from 12 bars (~1 hour) earlier within the SAME trading session
    (or today's opening bar open if < 12 bars have elapsed), preventing overnight gap distortion.
    """
    if df_feat.empty or bar_idx < 0:
        return 0.0
    curr_date = df_feat.index[bar_idx].date()
    day_df = df_feat.loc[df_feat.index.date == curr_date]
    if day_df.empty:
        return float(df_feat.iloc[bar_idx]["Open"])
    curr_ts = df_feat.index[bar_idx]
    day_pos = day_df.index.get_loc(curr_ts)
    if isinstance(day_pos, slice):
        day_pos = day_pos.start
    if day_pos >= 12:
        return float(day_df.iloc[day_pos - 12]["Close"])
    return float(day_df.iloc[0]["Open"])


def compute_spot_sl_tp(atr: float, rr: float = STRATEGY.min_risk_reward) -> Tuple[float, float]:
    """Computes ATR-scaled Spot SL (26-42 pts) and R:R-aligned Spot Target 1."""
    sl_points = round(min(max(float(atr) * 1.15, 26.0), 42.0), 1)
    tp_points = round(sl_points * float(rr), 1)
    return sl_points, tp_points


def evaluate_unified_signal(
    bar: pd.Series,
    prev_bar: Optional[pd.Series],
    now_time: dtime,
    intraday_1h_ref: Optional[float] = None,
) -> Optional[Tuple[str, float, str]]:
    """
    Evaluates a closed 5m bar under `ORB Momentum Pro`.
    Returns (signal, synthetic_confidence, setup_reason) or None.
    """
    if not (dtime(9, 25) <= now_time <= dtime(14, 30)):
        return None
    if prev_bar is None:
        return None

    adx = float(bar.get("ADX", 0.0))
    prev_adx = float(prev_bar.get("ADX", adx))
    if adx < STRATEGY.adx_threshold or adx <= prev_adx:
        return None

    spot = float(bar["Close"])
    open_p = float(bar["Open"])
    vwap = float(bar["VWAP"])
    atr = max(float(bar.get("ATR", 25.0)), 1.0)
    st5 = int(bar["SuperTrend_Dir"])
    rsi = float(bar.get("RSI", 50.0))
    ema9 = float(bar.get("EMA_9", spot))
    ema21 = float(bar.get("EMA_21", spot))
    orb_pos = float(bar.get("orb_pos", 0.0))
    prev_close = float(prev_bar["Close"])

    ref_1h = float(intraday_1h_ref) if intraday_1h_ref and intraday_1h_ref > 0 else open_p
    move_1h_atr = (spot - ref_1h) / atr

    bull_bar = spot > open_p and spot > prev_close
    bear_bar = spot < open_p and spot < prev_close

    if orb_pos > 0 and spot > vwap and st5 == 1 and ema9 > ema21 and bull_bar and 52.0 <= rsi <= 74.0 and move_1h_atr <= 4.0:
        return "BUY_CE", 0.72, "ORB Momentum Pro"

    if orb_pos < 0 and spot < vwap and st5 == -1 and ema9 < ema21 and bear_bar and 26.0 <= rsi <= 48.0 and move_1h_atr >= -4.0:
        return "BUY_PE", 0.72, "ORB Momentum Pro"

    return None
