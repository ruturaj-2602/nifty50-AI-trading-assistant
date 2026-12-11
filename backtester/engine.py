"""
Event-Driven Intraday Options Backtesting Engine.
Simulates real-world execution with option Greeks, slippage,
transaction taxes (STT/GST/Exchange/SEBI), trailing SL, and 15:15 square-off.
"""
from dataclasses import dataclass
from datetime import timedelta
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from config import MARKET, STRATEGY, RISK
from core.options_pricer import BlackScholesEngine
from core.risk_manager import RiskManager
from core.indicators import add_all_indicators
from core.strategy import evaluate_unified_signal, get_intraday_1h_ref_close, compute_spot_sl_tp
from ai.features import engineer_features
from ai.model import IntradaySignalClassifier

@dataclass
class TradeRecord:
    trade_id: int
    entry_date: str
    entry_time: str
    exit_time: str
    contract: str
    option_type: str
    strike: int
    lots: int
    quantity: int
    spot_entry: float
    spot_exit: float
    entry_premium: float
    exit_premium: float
    gross_pnl: float
    total_charges: float
    net_pnl: float
    pnl_pct: float
    exit_reason: str
    holding_bars: int

class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = RISK.capital,
        confidence_threshold: float = STRATEGY.ml_confidence_threshold,
        iv: float = STRATEGY.default_iv
    ):
        self.initial_capital = initial_capital
        self.risk_manager = RiskManager(capital=initial_capital)
        self.bs_engine = BlackScholesEngine(risk_free_rate=STRATEGY.risk_free_rate)
        self.classifier = IntradaySignalClassifier(confidence_threshold=confidence_threshold)
        self.iv = iv
        
        self.trades: List[TradeRecord] = []
        self.equity_curve: List[Dict[str, Any]] = []

    def run(self, df: pd.DataFrame, train_ratio: float = 0.0) -> pd.DataFrame:
        """
        Runs conservative event-driven backtest of the Unified PB+ORB strategy
        (SL-first intrabar ordering, 1 open position per CE/PE side, unlimited daily trades,
        10-min post-SL & same-side post-exit cooldowns).
        """
        print("[Backtester] Preparing indicators and feature pipeline...")
        df_ind = add_all_indicators(df)
        df_feat = engineer_features(df_ind).dropna()

        test_df = df_feat.iloc[int(len(df_feat) * train_ratio):].copy() if train_ratio > 0 else df_feat
        print(f"[Backtester] Running Unified PB+ORB conservative simulation on {len(test_df)} candles...")

        active_trades: List[Dict[str, Any]] = []
        trade_id_counter = 1
        last_sl_bar = -99
        last_exit_bar_by_side: Dict[str, int] = {"CE": -99, "PE": -99}

        dates = test_df.index.date
        for idx in range(len(test_df)):
            row = test_df.iloc[idx]
            curr_date = dates[idx]
            curr_dt = test_df.index[idx]
            eval_dt = curr_dt + timedelta(minutes=5)
            curr_time = eval_dt.strftime("%H:%M")

            self.risk_manager.reset_daily_metrics_if_new_day(curr_date)

            if idx == 0 or dates[idx] != dates[idx - 1]:
                self.equity_curve.append({
                    "date": curr_date.strftime("%Y-%m-%d"),
                    "capital": round(self.risk_manager.current_capital, 2)
                })

            days_to_tue = (1 - curr_dt.weekday()) % 7
            dte = max(days_to_tue * 0.4 + 0.1, 0.15)

            # 1. Manage All Active Contract Positions (Conservative: Stop Loss checked BEFORE Target 1)
            remaining_trades: List[Dict[str, Any]] = []
            for tr in active_trades:
                spot_high = float(row['High'])
                spot_low = float(row['Low'])
                spot_close = float(row['Close'])
                tr['bars_held'] += 1

                exit_triggered = False
                exit_reason = ""
                spot_exit = spot_close
                is_ce = (tr['option_type'] == "CE")

                if (is_ce and spot_low <= tr['spot_sl']) or ((not is_ce) and spot_high >= tr['spot_sl']):
                    exit_triggered = True
                    exit_reason = "STOP_LOSS"
                    spot_exit = tr['spot_sl']
                    last_sl_bar = idx
                elif (is_ce and spot_high >= tr['spot_target']) or ((not is_ce) and spot_low <= tr['spot_target']):
                    exit_triggered = True
                    exit_reason = "TARGET_1_HIT"
                    spot_exit = tr['spot_target']
                elif curr_time >= MARKET.square_off_time:
                    exit_triggered = True
                    exit_reason = "INTRADAY_SQUARE_OFF"
                    spot_exit = spot_close

                if exit_triggered:
                    last_exit_bar_by_side[tr['option_type']] = idx
                    exit_greeks = self.bs_engine.calculate_greeks(
                        spot=spot_exit,
                        strike=tr['strike'],
                        dte_days=max(dte - 0.15, 0.05),
                        iv=self.iv,
                        option_type=tr['option_type']
                    )
                    exit_prem = max(round(exit_greeks.price, 2), 0.5)
                    gross_pnl = (exit_prem - tr['entry_premium']) * tr['quantity']
                    charges_dict = self.risk_manager.calculate_costs(
                        buy_price=tr['entry_premium'],
                        sell_price=exit_prem,
                        quantity=tr['quantity']
                    )
                    total_charges = charges_dict['total_costs']
                    net_pnl = gross_pnl - total_charges
                    pnl_pct = (net_pnl / tr['capital_committed']) * 100.0
                    self.risk_manager.update_capital(net_pnl)

                    self.trades.append(TradeRecord(
                        trade_id=trade_id_counter,
                        entry_date=tr['entry_date'],
                        entry_time=tr['entry_time'],
                        exit_time=curr_time,
                        contract=tr['contract'],
                        option_type=tr['option_type'],
                        strike=tr['strike'],
                        lots=tr['lots'],
                        quantity=tr['quantity'],
                        spot_entry=tr['spot_entry'],
                        spot_exit=round(spot_exit, 2),
                        entry_premium=tr['entry_premium'],
                        exit_premium=exit_prem,
                        gross_pnl=round(gross_pnl, 2),
                        total_charges=round(total_charges, 2),
                        net_pnl=round(net_pnl, 2),
                        pnl_pct=round(pnl_pct, 2),
                        exit_reason=exit_reason,
                        holding_bars=tr['bars_held']
                    ))
                    trade_id_counter += 1
                else:
                    remaining_trades.append(tr)
            active_trades = remaining_trades

            # 2. Check for New Entry using shared Unified Strategy (allows distinct contracts concurrently)
            if idx > 0 and dates[idx] == dates[idx - 1]:
                can_trade, _ = self.risk_manager.can_take_trade()
                if not can_trade or (idx - last_sl_bar) <= 2 or curr_time >= MARKET.square_off_time:
                    continue

                prev_bar = test_df.iloc[idx - 1]
                ref_1h = get_intraday_1h_ref_close(test_df, idx)
                res = evaluate_unified_signal(row, prev_bar, eval_dt.time(), intraday_1h_ref=ref_1h)
                if res:
                    signal, _, _ = res
                    spot_close = float(row['Close'])
                    atr = float(row['ATR'])
                    option_type = "CE" if signal == "BUY_CE" else "PE"
                    if (idx - last_exit_bar_by_side[option_type]) <= 2:
                        continue
                    if any(tr['option_type'] == option_type for tr in active_trades):
                        continue
                    strike = self.bs_engine.select_strike(
                        spot=spot_close,
                        option_type=option_type,
                        selection_mode=STRATEGY.strike_selection,
                        strike_gap=MARKET.strike_gap
                    )
                    sl_pts, tp_pts = compute_spot_sl_tp(atr, rr=STRATEGY.min_risk_reward)
                    spot_sl = spot_close - sl_pts if option_type == "CE" else spot_close + sl_pts
                    spot_tp1 = spot_close + tp_pts if option_type == "CE" else spot_close - tp_pts
                    spot_tp2 = spot_close + (tp_pts * 1.5) if option_type == "CE" else spot_close - (tp_pts * 1.5)

                    opt_levels = self.bs_engine.map_spot_to_option_levels(
                        spot_entry=spot_close, spot_sl=spot_sl, spot_target=spot_tp1,
                        strike=strike, option_type=option_type, dte_days=dte, iv=self.iv
                    )
                    entry_prem = opt_levels['entry_premium']
                    pos_res = self.risk_manager.calculate_position_size(
                        entry_premium=entry_prem, risk_per_share=opt_levels['risk_per_share']
                    )
                    locked_capital = sum(tr['capital_committed'] for tr in active_trades)
                    if pos_res.is_valid and pos_res.lots >= 1 and (self.risk_manager.current_capital - locked_capital) >= pos_res.capital_required:
                        active_trades.append({
                            "entry_date": curr_date.strftime("%Y-%m-%d"),
                            "entry_time": curr_time,
                            "contract": f"NIFTY {strike} {option_type}",
                            "option_type": option_type,
                            "strike": strike,
                            "lots": pos_res.lots,
                            "quantity": pos_res.quantity,
                            "capital_committed": pos_res.capital_required,
                            "spot_entry": round(spot_close, 2),
                            "spot_sl": round(spot_sl, 2),
                            "spot_target": round(spot_tp1, 2),
                            "spot_target_2": round(spot_tp2, 2),
                            "entry_premium": entry_prem,
                            "bars_held": 0,
                        })

        # Final equity point
        self.equity_curve.append({
            "date": dates[-1].strftime("%Y-%m-%d"),
            "capital": round(self.risk_manager.current_capital, 2)
        })
        
        # Convert trades to DataFrame
        trade_dicts = [t.__dict__ for t in self.trades]
        return pd.DataFrame(trade_dicts)
