"""
Multi-Strategy Paper Shadow Arena.
Runs 7 low-trade, high-conviction NIFTY 50 options strategies in parallel during live
market hours using real Spot + Option LTPs without placing duplicate real orders or alerts,
and generates a daily + cumulative EOD P&L comparison leaderboard.
"""
import os
import json
import glob
from datetime import datetime, time as dtime, timedelta
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

from config import MARKET, STRATEGY
from core.indicators import calculate_supertrend
from core.strategy import evaluate_unified_signal

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")


def compute_closed_15m_supertrend(df_ind: pd.DataFrame, now_dt: datetime) -> Optional[int]:
    """Computes the most recently closed 15m SuperTrend direction (+1 Bull / -1 Bear)."""
    if df_ind is None or df_ind.empty or not isinstance(df_ind.index, pd.DatetimeIndex):
        return None
    df_15m = df_ind[['Open', 'High', 'Low', 'Close']].resample('15min', label='left', closed='left').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
    }).dropna()
    if len(df_15m) < 12:
        return None
    _, st_dir = calculate_supertrend(df_15m)
    last_ts = df_15m.index[-1]
    now_ref = now_dt
    if getattr(last_ts, 'tzinfo', None) is not None and getattr(now_ref, 'tzinfo', None) is None:
        now_ref = datetime.now(last_ts.tzinfo)
    if (now_ref - last_ts).total_seconds() < 895 and len(st_dir) >= 2:
        return int(st_dir.iloc[-2])
    return int(st_dir.iloc[-1])


STRATEGY_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "id": "S1_ORB_Momentum_Pro",
        "label": "ORB Momentum Pro (Active)",
        "description": "15m ORB + rising ADX>=22 + VWAP/ST/EMA9-21 + candle confirm + 4 ATR cap (SL 1.15x, RR 1.50, Max 2L/d)",
        "max_trades": None,
        "max_losses": 2,
        "cooldown_mins": 10,
        "rr_tp": 1.50,
        "tp_opt": None,
    },
    {
        "id": "S2_PB_ORB_145R",
        "label": "PB+ORB Combo (1.45R)",
        "description": "EMA9 pullback or rising-ADX ORB + candle confirm (SL 1.15x, RR 1.45, 1 pos/contract)",
        "max_trades": None,
        "max_losses": 2,
        "cooldown_mins": 10,
        "rr_tp": 1.45,
        "tp_opt": None,
    },
    {
        "id": "S3_Core_ML_58",
        "label": "Regularized AI Hybrid (58%)",
        "description": "5m VWAP+ST + RegML>=58% + ADX>=16 + RSI[32,68] + 0-DTE lunch (RR 1.40, Max 2L/d)",
        "max_trades": None,
        "max_losses": 2,
        "cooldown_mins": 10,
        "rr_tp": 1.40,
        "tp_opt": None,
    },
    {
        "id": "S4_ST_Flip_Sniper",
        "label": "SuperTrend Flip Sniper",
        "description": "Fresh 5m SuperTrend flip + VWAP + EMA9/21 + ADX>=18 (RR 1.50, Max 2L/d)",
        "max_trades": None,
        "max_losses": 2,
        "cooldown_mins": 10,
        "rr_tp": 1.50,
        "tp_opt": None,
    },
]

_STRATEGY_MAP: Dict[str, Dict[str, Any]] = {s["id"]: s for s in STRATEGY_DEFINITIONS}


def _compute_charges_and_net(entry_p: float, exit_p: float, qty: int) -> Tuple[float, float, float]:
    """Computes gross PnL, statutory charges (matching TradeJournal), and net PnL."""
    gross = (exit_p - entry_p) * qty
    stt = exit_p * qty * 0.000625
    brokerage = 40.0
    exchange_fees = (entry_p + exit_p) * qty * 0.0005
    gst = (brokerage + exchange_fees) * 0.18
    total_charges = round(brokerage + stt + exchange_fees + gst, 2)
    net = round(gross - total_charges, 2)
    return round(gross, 2), total_charges, net


class StrategyArena:
    """Tracks shadow paper trades across multiple low-trade high-conviction strategies simultaneously."""

    def __init__(self, arena_date: Optional[str] = None):
        self.date_str = arena_date or datetime.now().strftime("%Y-%m-%d")
        os.makedirs(REPORTS_DIR, exist_ok=True)
        self.file_path = os.path.join(REPORTS_DIR, f"strategy_arena_{self.date_str}.json")
        self.state: Dict[str, Dict[str, Any]] = self._load()
        self._last_sl_dt: Dict[str, datetime] = {}

    def _default_state(self) -> Dict[str, Dict[str, Any]]:
        return {
            s["id"]: {"label": s["label"], "trades": [], "active": {}}
            for s in STRATEGY_DEFINITIONS
        }

    def _load(self) -> Dict[str, Dict[str, Any]]:
        state = self._default_state()
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                for sid, data in saved.items():
                    if sid in state:
                        state[sid]["trades"] = data.get("trades", [])
                        state[sid]["active"] = data.get("active", {})
            except Exception:
                pass
        return state

    def _save(self):
        try:
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            print(f"[Arena] Error saving state: {e}")

    def get_open_trackers(self) -> List[Dict[str, Any]]:
        """Returns unique active option trackers across all shadow strategies for LTP polling."""
        seen = set()
        trackers = []
        for sdata in self.state.values():
            for ckey, tr in sdata.get("active", {}).items():
                if ckey not in seen:
                    seen.add(ckey)
                    trackers.append(tr)
        return trackers

    def evaluate_signals(
        self,
        bar: pd.Series,
        now_time: dtime,
        bull_prob: float,
        bear_prob: float,
        st_15m: Optional[int],
        is_zero_dte: bool,
        prev_bar: Optional[pd.Series] = None,
        intraday_1h_ref: Optional[float] = None,
    ) -> Dict[str, Optional[Tuple[str, float]]]:
        """Evaluates tracked strategies on the closed 5m bar. Returns {strategy_id: (signal, confidence)}."""
        spot = float(bar["Close"])
        open_p = float(bar["Open"])
        high_p = float(bar["High"])
        low_p = float(bar["Low"])
        vwap = float(bar["VWAP"])
        atr = max(float(bar.get("ATR", 25.0)), 1.0)
        st5 = int(bar["SuperTrend_Dir"])
        adx = float(bar.get("ADX", 0.0))
        rsi = float(bar.get("RSI", 50.0))
        ema9 = float(bar.get("EMA_9", spot))
        ema21 = float(bar.get("EMA_21", spot))
        orb_pos = float(bar.get("orb_pos", 0.0))

        prev_st5 = int(prev_bar["SuperTrend_Dir"]) if prev_bar is not None else st5
        prev_close = float(prev_bar["Close"]) if prev_bar is not None else spot
        prev_adx = float(prev_bar.get("ADX", adx)) if prev_bar is not None else adx
        ref_1h = float(intraday_1h_ref) if intraday_1h_ref and intraday_1h_ref > 0 else open_p
        move_1h_atr = (spot - ref_1h) / atr

        out: Dict[str, Optional[Tuple[str, float]]] = {s["id"]: None for s in STRATEGY_DEFINITIONS}
        in_lunch = dtime(11, 30) <= now_time <= dtime(13, 15)

        # S1: ORB Momentum Pro (Primary Active Strategy)
        uni = evaluate_unified_signal(bar, prev_bar, now_time, intraday_1h_ref=intraday_1h_ref)
        if uni is not None:
            out["S1_ORB_Momentum_Pro"] = (uni[0], uni[1])

        # S2: EMA9 Pullback + ORB Combo (1.45R benchmark)
        if dtime(9, 25) <= now_time <= dtime(14, 30) and adx >= 18.0 and prev_bar is not None:
            if spot > vwap and st5 == 1 and ema9 > ema21 and spot > open_p and spot > prev_close and rsi >= 52.0:
                if (low_p <= ema9 + 0.25 * atr) or (orb_pos > 0 and move_1h_atr <= 4.0 and adx >= 22.0 and adx > prev_adx):
                    out["S2_PB_ORB_145R"] = ("BUY_CE", 0.72)
            elif spot < vwap and st5 == -1 and ema9 < ema21 and spot < open_p and spot < prev_close and rsi <= 48.0:
                if (high_p >= ema9 - 0.25 * atr) or (orb_pos < 0 and move_1h_atr >= -4.0 and adx >= 22.0 and adx > prev_adx):
                    out["S2_PB_ORB_145R"] = ("BUY_PE", 0.72)

        # S3: Regularized AI Hybrid (58% threshold + ADX>=16 + RSI[32,68] + 0-DTE lunch skip)
        if not (is_zero_dte and in_lunch) and dtime(9, 25) <= now_time <= dtime(14, 30) and adx >= 16.0:
            if spot >= vwap and st5 == 1 and bull_prob >= STRATEGY.ml_confidence_threshold and 48.0 <= rsi <= 68.0:
                out["S3_Core_ML_58"] = ("BUY_CE", bull_prob)
            elif spot <= vwap and st5 == -1 and bear_prob >= STRATEGY.ml_confidence_threshold and 32.0 <= rsi <= 52.0:
                out["S3_Core_ML_58"] = ("BUY_PE", bear_prob)

        # S4: SuperTrend Flip Sniper
        if dtime(9, 25) <= now_time <= dtime(14, 30) and adx >= 18.0:
            if st5 == 1 and prev_st5 == -1 and spot > vwap and ema9 > ema21 and 50.0 <= rsi <= 68.0:
                out["S4_ST_Flip_Sniper"] = ("BUY_CE", 0.72)
            elif st5 == -1 and prev_st5 == 1 and spot < vwap and ema9 < ema21 and 32.0 <= rsi <= 50.0:
                out["S4_ST_Flip_Sniper"] = ("BUY_PE", 0.72)

        return out

    def on_bar(
        self,
        bar: pd.Series,
        now_dt: datetime,
        bull_prob: float,
        bear_prob: float,
        st_15m: Optional[int],
        is_zero_dte: bool,
        dte_days: float,
        entry_spot: float,
        analyst,
        broker=None,
        prev_bar: Optional[pd.Series] = None,
        intraday_1h_ref: Optional[float] = None,
    ) -> List[str]:
        """Evaluates tracked strategies on a newly closed 5m bar and opens shadow positions."""
        signals = self.evaluate_signals(
            bar=bar,
            now_time=now_dt.time(),
            bull_prob=bull_prob,
            bear_prob=bear_prob,
            st_15m=st_15m,
            is_zero_dte=is_zero_dte,
            prev_bar=prev_bar,
            intraday_1h_ref=intraday_1h_ref,
        )

        triggered_logs: List[str] = []
        advisory_cache: Dict[Tuple[str, float, Any, Any], Optional[Dict[str, Any]]] = {}
        changed = False
        now_naive = now_dt.replace(tzinfo=None) if getattr(now_dt, "tzinfo", None) is not None else now_dt

        for sdef in STRATEGY_DEFINITIONS:
            sid = sdef["id"]
            res = signals.get(sid)
            if res is None:
                continue
            sig, conf = res

            # Enforce 1 open position per contract (other contracts may open concurrently) + cooldown + optional cap
            active_map = self.state[sid]["active"]
            opt_type = "CE" if sig == "BUY_CE" else "PE"
            candidate_strike = analyst.bs_engine.select_strike(
                spot=entry_spot,
                option_type=opt_type,
                selection_mode=STRATEGY.strike_selection,
                strike_gap=MARKET.strike_gap,
            )
            if any(
                tr.get("strike") == candidate_strike and tr.get("option_type") == opt_type
                for tr in active_map.values()
            ):
                continue
            max_trades = sdef.get("max_trades")
            if max_trades is not None and len(self.state[sid]["trades"]) >= max_trades:
                continue
            max_losses = sdef.get("max_losses")
            losses_today = sum(
                1 for t in self.state[sid]["trades"]
                if t.get("status") == "CLOSED" and float(t.get("net_pnl", 0.0)) <= 0
            )
            if max_losses is not None and losses_today >= max_losses:
                continue
            last_sl = self._last_sl_dt.get(sid)
            cooldown_mins = int(sdef.get("cooldown_mins", 10))
            if last_sl is not None and (now_naive - last_sl).total_seconds() < cooldown_mins * 60:
                continue

            rr_tp = sdef.get("rr_tp")
            tp_opt = sdef.get("tp_opt")
            cache_key = (sig, round(conf, 3), rr_tp, tp_opt)
            if cache_key not in advisory_cache:
                candle_dict = bar.to_dict()
                candle_dict["Close"] = entry_spot
                candle_dict["time_str"] = now_dt.strftime("%H:%M IST")
                advisory_cache[cache_key] = analyst.analyze_setup(
                    current_candle=candle_dict,
                    ml_prediction={"signal": sig, "confidence": conf},
                    iv=STRATEGY.default_iv,
                    dte_days=dte_days,
                    broker=broker,
                    tp_rr=rr_tp,
                    tp_opt_pts=tp_opt,
                )

            advisory = advisory_cache[cache_key]
            if not advisory:
                continue
            contract = advisory["contract"]
            if contract in active_map:
                continue

            qty = MARKET.lot_size
            trade_id = len(self.state[sid]["trades"]) + 1
            entry_rec = {
                "id": trade_id,
                "contract": contract,
                "symbol_token": advisory.get("symbol_token", ""),
                "option_type": advisory["option_type"],
                "strike": advisory["strike"],
                "quantity": qty,
                "entry_time": now_dt.strftime("%H:%M:%S"),
                "entry_spot": round(entry_spot, 2),
                "entry_premium": advisory["entry_premium"],
                "spot_sl": advisory["spot_sl"],
                "spot_target": advisory["spot_target"],
                "spot_target_2": advisory["spot_target_2"],
                "sl_premium": advisory["sl_premium"],
                "target_premium": advisory["target_premium"],
                "target_premium_2": advisory["target_premium_2"],
                "ai_confidence": f"{conf * 100:.1f}%",
                "status": "OPEN",
                "exit_time": None,
                "exit_premium": None,
                "exit_reason": None,
                "gross_pnl": 0.0,
                "taxes_and_charges": 0.0,
                "net_pnl": 0.0,
            }
            self.state[sid]["trades"].append(entry_rec)
            active_map[contract] = dict(entry_rec)
            changed = True
            triggered_logs.append(f"{sid}: {sig} {contract} @ ₹{advisory['entry_premium']:.1f}")

        if changed:
            self._save()
        return triggered_logs

    def on_tick(
        self,
        current_bar: Optional[pd.Series] = None,
        live_spot: Optional[float] = None,
        option_ltps: Optional[Dict[str, float]] = None,
        is_square_off: bool = False,
        exit_time_str: Optional[str] = None,
    ) -> List[str]:
        """Monitors all open shadow trades across every strategy against SL, Target 1, and 15:15 square-off."""
        option_ltps = option_ltps or {}
        if current_bar is not None:
            high = float(current_bar["High"])
            low = float(current_bar["Low"])
        elif live_spot is not None:
            high = low = float(live_spot)
        else:
            high = low = None

        exit_logs: List[str] = []
        changed = False
        now_dt = datetime.now()
        if exit_time_str:
            try:
                now_dt = datetime.strptime(f"{self.date_str} {exit_time_str}", "%Y-%m-%d %H:%M:%S")
            except Exception:
                pass
        ts_label = exit_time_str or now_dt.strftime("%H:%M:%S")

        for sdef in STRATEGY_DEFINITIONS:
            sid = sdef["id"]
            active_map = self.state[sid]["active"]
            for ckey in list(active_map.keys()):
                tr = active_map[ckey]
                opt_ltp = option_ltps.get(ckey)
                opt_ltp = float(opt_ltp) if (opt_ltp is not None and opt_ltp > 0) else None
                if high is None and opt_ltp is None and not is_square_off:
                    continue

                is_ce = tr["option_type"] == "CE"
                exit_triggered = False
                exit_reason = ""
                exit_prem = tr["entry_premium"]
                is_sl = False

                if is_square_off:
                    exit_triggered = True
                    exit_reason = "15:15 Square-off"
                    exit_prem = round(opt_ltp, 1) if opt_ltp is not None else tr["entry_premium"]
                else:
                    sl_ltp = opt_ltp is not None and opt_ltp <= tr["sl_premium"]
                    sl_spot = high is not None and (
                        (is_ce and low <= tr["spot_sl"]) or (not is_ce and high >= tr["spot_sl"])
                    )
                    t1_ltp = opt_ltp is not None and opt_ltp >= tr["target_premium"]
                    t1_spot = high is not None and (
                        (is_ce and high >= tr["spot_target"]) or (not is_ce and low <= tr["spot_target"])
                    )
                    if sl_ltp or sl_spot:
                        exit_triggered = True
                        is_sl = True
                        src = f"LTP ₹{opt_ltp:.1f}" if sl_ltp else f"Spot {tr['spot_sl']:.1f}"
                        exit_reason = f"Stop Loss ({src})"
                        exit_prem = tr["sl_premium"]
                    elif t1_ltp or t1_spot:
                        exit_triggered = True
                        src = f"LTP ₹{opt_ltp:.1f}" if t1_ltp else f"Spot {tr['spot_target']:.1f}"
                        exit_reason = f"Target 1 Hit ({src})"
                        exit_prem = tr["target_premium"]

                if exit_triggered:
                    if is_sl:
                        self._last_sl_dt[sid] = now_dt
                    gross, chg, net = _compute_charges_and_net(tr["entry_premium"], exit_prem, tr["quantity"])
                    for rec in self.state[sid]["trades"]:
                        if rec.get("id") == tr.get("id") and rec.get("status") == "OPEN":
                            rec["status"] = "CLOSED"
                            rec["exit_time"] = ts_label
                            rec["exit_premium"] = round(float(exit_prem), 2)
                            rec["exit_reason"] = exit_reason
                            rec["gross_pnl"] = gross
                            rec["taxes_and_charges"] = chg
                            rec["net_pnl"] = net
                            break
                    active_map.pop(ckey, None)
                    changed = True
                    exit_logs.append(f"{sid}: {ckey} {exit_reason} (Net ₹{net:+,.2f})")

        if changed:
            self._save()
        return exit_logs

    def get_today_summary(self) -> List[Dict[str, Any]]:
        """Returns per-strategy metrics for today."""
        rows = []
        for sdef in STRATEGY_DEFINITIONS:
            sid = sdef["id"]
            trades = self.state[sid]["trades"]
            closed = [t for t in trades if t.get("status") == "CLOSED"]
            wins = sum(1 for t in closed if t.get("net_pnl", 0) > 0)
            losses = sum(1 for t in closed if t.get("net_pnl", 0) <= 0)
            gross = sum(t.get("gross_pnl", 0.0) for t in closed)
            charges = sum(t.get("taxes_and_charges", 0.0) for t in closed)
            net = sum(t.get("net_pnl", 0.0) for t in closed)
            wr = (wins / len(closed) * 100.0) if closed else 0.0
            rows.append({
                "id": sid,
                "label": sdef["label"],
                "trades": len(closed),
                "open": len(trades) - len(closed),
                "wins": wins,
                "losses": losses,
                "win_rate": round(wr, 1),
                "gross_pnl": round(gross, 2),
                "charges": round(charges, 2),
                "net_pnl": round(net, 2),
            })
        return rows

    def get_cumulative_summary(self) -> Dict[str, Dict[str, Any]]:
        """Aggregates stats across all saved strategy_arena_YYYY-MM-DD.json files."""
        cum: Dict[str, Dict[str, Any]] = {
            s["id"]: {"days": 0, "trades": 0, "wins": 0, "net_pnl": 0.0}
            for s in STRATEGY_DEFINITIONS
        }
        files = sorted(glob.glob(os.path.join(REPORTS_DIR, "strategy_arena_*.json")))
        for fp in files:
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    day_data = json.load(f)
                for sid, sdata in day_data.items():
                    if sid not in cum:
                        continue
                    closed = [t for t in sdata.get("trades", []) if t.get("status") == "CLOSED"]
                    if closed:
                        cum[sid]["days"] += 1
                    cum[sid]["trades"] += len(closed)
                    cum[sid]["wins"] += sum(1 for t in closed if t.get("net_pnl", 0) > 0)
                    cum[sid]["net_pnl"] = round(
                        cum[sid]["net_pnl"] + sum(t.get("net_pnl", 0.0) for t in closed), 2
                    )
            except Exception:
                pass
        return cum

    def format_comparison_report(self) -> str:
        """Formats a concise daily + cumulative strategy comparison leaderboard."""
        today_rows = self.get_today_summary()
        cum_map = self.get_cumulative_summary()
        sorted_rows = sorted(today_rows, key=lambda r: (r["net_pnl"], r["wins"]), reverse=True)

        lines = [
            f"📊 *MULTI-STRATEGY ARENA LEADERBOARD ({self.date_str})*",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        ]
        for r in sorted_rows:
            sid = r["id"]
            c = cum_map.get(sid, {"days": 0, "trades": 0, "wins": 0, "net_pnl": 0.0})
            cum_wr = (c["wins"] / c["trades"] * 100.0) if c["trades"] else 0.0
            emoji = "🟢" if r["net_pnl"] > 0 else ("🔴" if r["net_pnl"] < 0 else "⚪")
            lines.append(
                f"{emoji} *{r['label']}*\n"
                f"   • Today: {r['trades']}T ({r['wins']}W/{r['losses']}L, {r['win_rate']:.0f}%) | "
                f"Net: *₹{r['net_pnl']:+,.2f}* (Gross ₹{r['gross_pnl']:+,.0f})\n"
                f"   • All-Time ({c['days']}d): {c['trades']}T ({cum_wr:.0f}% WR) | Net: ₹{c['net_pnl']:+,.2f}"
            )
        return "\n".join(lines)

    def save_comparison_report(self) -> str:
        """Saves today's comparison report + trade breakdown to reports/strategy_comparison_YYYY-MM-DD.txt."""
        text = self.format_comparison_report()
        detail_lines = [text, "", "DETAILED TRADES BY STRATEGY:", "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"]
        for sdef in STRATEGY_DEFINITIONS:
            sid = sdef["id"]
            trades = self.state[sid]["trades"]
            detail_lines.append(f"\n[{sid}] {sdef['label']} ({sdef['description']})")
            if not trades:
                detail_lines.append("  No trades triggered today.")
            else:
                for t in trades:
                    detail_lines.append(
                        f"  #{t['id']} {t['contract']} ({t['ai_confidence']}) | "
                        f"{t['entry_time']} -> {t.get('exit_time') or 'OPEN'} | "
                        f"₹{t['entry_premium']} -> ₹{t.get('exit_premium')} | "
                        f"{t.get('exit_reason') or 'OPEN'} | Net: ₹{t.get('net_pnl', 0.0):+,.2f}"
                    )
        full_text = "\n".join(detail_lines)
        out_path = os.path.join(REPORTS_DIR, f"strategy_comparison_{self.date_str}.txt")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(full_text)
        except Exception as e:
            print(f"[Arena] Error saving comparison report: {e}")
        return out_path
