"""
Multi-Strategy Paper Shadow Arena.
Runs all candidate NIFTY 50 options strategies in parallel during live market hours
using real Spot + Option LTPs without placing extra real orders or alerts, and generates
a daily + cumulative EOD P&L comparison leaderboard.
"""
import os
import json
import glob
from datetime import datetime, time as dtime
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd

from config import MARKET, STRATEGY
from core.indicators import calculate_supertrend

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


STRATEGY_DEFINITIONS: List[Dict[str, str]] = [
    {
        "id": "S1_Core_65",
        "label": "Core Reliable (65%+ADX15+RSI)",
        "description": "5m VWAP+ST + AI>=65% + ADX>=15 + RSI[28,72] + 0-DTE lunch skip",
    },
    {
        "id": "S2_Strict_70_15m",
        "label": "Strict Multi-TF (70%+15m+ADX18)",
        "description": "5m VWAP+ST + 15m ST + AI>=70% + ADX>=18 + RSI[28,72] + 0-DTE lunch",
    },
    {
        "id": "S3_Base_70",
        "label": "Original Base (70% No Filters)",
        "description": "5m VWAP+ST + AI>=70% (no ADX/RSI/15m/lunch filters)",
    },
    {
        "id": "S4_Active_60",
        "label": "Active AI (60%+ADX15+RSI)",
        "description": "5m VWAP+ST + AI>=60% + ADX>=15 + RSI[28,72]",
    },
    {
        "id": "S5_TechTrend_NoML",
        "label": "Pure Tech Trend (No ML Veto)",
        "description": "5m VWAP+ST + EMA9/21 + ADX>=18 + RSI[52-72/28-48]",
    },
    {
        "id": "S6_ORB_Momentum",
        "label": "ORB Breakout Momentum",
        "description": "15m ORB breakout + VWAP+ST + ADX>=20 + RSI[30,72] (09:30-14:30)",
    },
    {
        "id": "S7_VWAP_MeanRev",
        "label": "VWAP Mean-Reversion",
        "description": "|vwap_dev_atr|>=2.2 + RSI<=30/>=70 + reversal candle (ADX<=28)",
    },
]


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
    """Tracks shadow paper trades across multiple strategies simultaneously."""

    def __init__(self, arena_date: Optional[str] = None):
        self.date_str = arena_date or datetime.now().strftime("%Y-%m-%d")
        os.makedirs(REPORTS_DIR, exist_ok=True)
        self.file_path = os.path.join(REPORTS_DIR, f"strategy_arena_{self.date_str}.json")
        self.state: Dict[str, Dict[str, Any]] = self._load()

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
    ) -> Dict[str, Optional[Tuple[str, float]]]:
        """Evaluates every strategy on the closed 5m bar. Returns {strategy_id: (signal, confidence)}."""
        spot = float(bar["Close"])
        open_p = float(bar["Open"])
        vwap = float(bar["VWAP"])
        st5 = int(bar["SuperTrend_Dir"])
        adx = float(bar.get("ADX", 0.0))
        rsi = float(bar.get("RSI", 50.0))
        ema9 = float(bar.get("EMA_9", spot))
        ema21 = float(bar.get("EMA_21", spot))
        orb_pos = float(bar.get("orb_pos", 0.0))
        vwap_dev_atr = float(bar.get("vwap_dev_atr", 0.0))

        out: Dict[str, Optional[Tuple[str, float]]] = {s["id"]: None for s in STRATEGY_DEFINITIONS}
        in_lunch = dtime(11, 30) <= now_time <= dtime(13, 15)

        # S1: Core Reliable (65% + ADX>=15 + RSI[28,72] + 0-DTE lunch skip)
        if not (is_zero_dte and in_lunch) and adx >= 15.0:
            if spot >= vwap and st5 == 1 and bull_prob >= 0.65 and rsi <= 72.0:
                out["S1_Core_65"] = ("BUY_CE", bull_prob)
            elif spot <= vwap and st5 == -1 and bear_prob >= 0.65 and rsi >= 28.0:
                out["S1_Core_65"] = ("BUY_PE", bear_prob)

        # S2: Strict Multi-TF (70% + 15m ST + ADX>=18 + RSI[28,72] + 0-DTE lunch skip)
        if not (is_zero_dte and in_lunch) and adx >= 18.0:
            if spot >= vwap and st5 == 1 and (st_15m is None or st_15m == 1) and bull_prob >= 0.70 and rsi <= 72.0:
                out["S2_Strict_70_15m"] = ("BUY_CE", bull_prob)
            elif spot <= vwap and st5 == -1 and (st_15m is None or st_15m == -1) and bear_prob >= 0.70 and rsi >= 28.0:
                out["S2_Strict_70_15m"] = ("BUY_PE", bear_prob)

        # S3: Original Baseline (70%, no extra filters)
        if spot >= vwap and st5 == 1 and bull_prob >= 0.70:
            out["S3_Base_70"] = ("BUY_CE", bull_prob)
        elif spot <= vwap and st5 == -1 and bear_prob >= 0.70:
            out["S3_Base_70"] = ("BUY_PE", bear_prob)

        # S4: Active AI (60% + ADX>=15 + RSI[28,72])
        if adx >= 15.0:
            if spot >= vwap and st5 == 1 and bull_prob >= 0.60 and rsi <= 72.0:
                out["S4_Active_60"] = ("BUY_CE", bull_prob)
            elif spot <= vwap and st5 == -1 and bear_prob >= 0.60 and rsi >= 28.0:
                out["S4_Active_60"] = ("BUY_PE", bear_prob)

        # S5: Pure Technical Trend (No ML Veto)
        if adx >= 18.0:
            if spot >= vwap and st5 == 1 and ema9 > ema21 and 52.0 <= rsi <= 72.0:
                out["S5_TechTrend_NoML"] = ("BUY_CE", max(bull_prob, 0.65))
            elif spot <= vwap and st5 == -1 and ema9 < ema21 and 28.0 <= rsi <= 48.0:
                out["S5_TechTrend_NoML"] = ("BUY_PE", max(bear_prob, 0.65))

        # S6: ORB Breakout Momentum (09:30 - 14:30)
        if dtime(9, 30) <= now_time <= dtime(14, 30) and adx >= 20.0:
            if orb_pos > 0 and spot > vwap and st5 == 1 and 50.0 <= rsi <= 72.0:
                out["S6_ORB_Momentum"] = ("BUY_CE", max(bull_prob, 0.65))
            elif orb_pos < 0 and spot < vwap and st5 == -1 and 28.0 <= rsi <= 50.0:
                out["S6_ORB_Momentum"] = ("BUY_PE", max(bear_prob, 0.65))

        # S7: VWAP Mean-Reversion (Contrarian bounce/fade)
        if dtime(9, 45) <= now_time <= dtime(14, 15) and adx <= 28.0:
            if vwap_dev_atr <= -2.2 and rsi <= 30.0 and spot > open_p:
                out["S7_VWAP_MeanRev"] = ("BUY_CE", max(bull_prob, 0.65))
            elif vwap_dev_atr >= 2.2 and rsi >= 70.0 and spot < open_p:
                out["S7_VWAP_MeanRev"] = ("BUY_PE", max(bear_prob, 0.65))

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
    ) -> List[str]:
        """Evaluates all strategies on a newly closed 5m bar and opens shadow positions."""
        signals = self.evaluate_signals(
            bar=bar,
            now_time=now_dt.time(),
            bull_prob=bull_prob,
            bear_prob=bear_prob,
            st_15m=st_15m,
            is_zero_dte=is_zero_dte,
        )

        triggered_logs: List[str] = []
        advisory_cache: Dict[Tuple[str, float], Optional[Dict[str, Any]]] = {}
        changed = False

        for sdef in STRATEGY_DEFINITIONS:
            sid = sdef["id"]
            res = signals.get(sid)
            if res is None:
                continue
            sig, conf = res
            opt_type = "CE" if sig == "BUY_CE" else "PE"

            # Avoid duplicate concurrent position in same direction/strike for this strategy
            active_map = self.state[sid]["active"]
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

            cache_key = (sig, round(conf, 3))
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
        ts_label = exit_time_str or datetime.now().strftime("%H:%M:%S")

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
                        src = f"LTP ₹{opt_ltp:.1f}" if sl_ltp else f"Spot {tr['spot_sl']:.1f}"
                        exit_reason = f"Stop Loss ({src})"
                        exit_prem = tr["sl_premium"]
                    elif t1_ltp or t1_spot:
                        exit_triggered = True
                        src = f"LTP ₹{opt_ltp:.1f}" if t1_ltp else f"Spot {tr['spot_target']:.1f}"
                        exit_reason = f"Target 1 Hit ({src})"
                        exit_prem = tr["target_premium"]

                if exit_triggered:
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
