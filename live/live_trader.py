"""
Live Market Execution and Real-Time Scanner Engine for NIFTY Options.
Runs during live NSE market hours (09:15 to 15:30 IST).
Handles real-time candle ingestion, ML scoring, auto-trading or alert dispatch,
live trailing SL updates, and mandatory 15:15 IST square-off.
"""
import os
import time
from datetime import datetime, time as dtime
from typing import Optional, Dict, Any
import pandas as pd

from config import MARKET, STRATEGY, RISK, BROKER
from core.indicators import add_all_indicators
from core.options_pricer import BlackScholesEngine
from core.risk_manager import RiskManager
from core.strategy import evaluate_unified_signal, get_intraday_1h_ref_close
from ai.features import engineer_features
from ai.model import IntradaySignalClassifier
from ai.analyst import AIAnalyst
from brokers.base_broker import BaseBroker, PaperBroker
from brokers.angelone_adapter import AngelOneBroker
from ui.cli_view import display_signal_card, console
from live.strategy_arena import StrategyArena, compute_closed_15m_supertrend
from live.notifier import (
    format_telegram_alert,
    format_target1_alert,
    format_target2_alert,
    format_target2_info_alert,
    format_stoploss_alert,
    format_time_squareoff_alert,
    send_telegram_alert,
    send_whatsapp_alert
)

class LiveMarketRunner:
    def __init__(
        self,
        broker: Optional[BaseBroker] = None,
        broker_type: str = "paper",
        auto_trade: bool = False,
        poll_interval_sec: int = 15
    ):
        if broker is not None:
            self.broker = broker
        elif broker_type.lower() == "angel" or BROKER.mode == "ANGEL_ONE":
            console.print("[cyan]Connecting to Angel One SmartAPI...[/cyan]")
            self.broker = AngelOneBroker()
            connected = self.broker.connect()
            if not connected:
                console.print("[yellow]Angel One connection could not authenticate. Falling back to PaperBroker simulation.[/yellow]")
                self.broker = PaperBroker()
        else:
            self.broker = PaperBroker()
        self.auto_trade = auto_trade
        self.poll_interval = poll_interval_sec
        self.bs_engine = BlackScholesEngine(risk_free_rate=STRATEGY.risk_free_rate)
        self.risk_manager = RiskManager(capital=RISK.capital)
        self.analyst = AIAnalyst()
        self.classifier = IntradaySignalClassifier(confidence_threshold=STRATEGY.ml_confidence_threshold)
        
        # Load trained ML model
        if not self.classifier.load_model():
            print("[LiveRunner] No pre-trained model found. Initializing training...")
            from data.synthetic import generate_realistic_nifty_intraday
            df = generate_realistic_nifty_intraday(days=45)
            self.classifier.train(df)

        self.active_trades: Dict[str, Dict[str, Any]] = {}
        self.shadow_targets: Dict[str, Dict[str, Any]] = {}
        self.last_candle_time = None
        self.startup_synced = False
        self.cached_candles = None
        self.last_fetch_ts = 0.0
        self.next_bar_close_ts = 0.0
        self.today_synced = False
        from core.trade_journal import TradeJournal
        self.journal = TradeJournal()
        self.arena = StrategyArena()
        self.eod_report_sent = False
        self._cached_expiry_for_date = None
        self._cached_expiry_date = None
        self.last_sl_time: Optional[datetime] = None

        self.risk_manager.reset_daily_metrics_if_new_day(datetime.now().date())

        # Restore today's journal state: replay CLOSED PnL into RiskManager and track OPEN trades
        for t in self.journal.trades:
            status = t.get("status")
            if status == "CLOSED":
                self.risk_manager.update_capital(float(t.get("net_pnl", 0.0)))
            elif status == "OPEN":
                contract = t.get("contract")
                if contract:
                    self.active_trades[contract] = {
                        "journal_id": t["id"],
                        "contract": contract,
                        "symbol_token": t.get("symbol_token", ""),
                        "option_type": t["option_type"],
                        "strike": t["strike"],
                        "lots": t["lots"],
                        "quantity": t["quantity"],
                        "entry_spot": t["spot_entry"],
                        "entry_premium": t["entry_premium"],
                        "spot_sl": t["spot_sl"],
                        "spot_target": t["spot_target"],
                        "spot_target_2": t["spot_target_2"],
                        "sl_premium": t["sl_premium"],
                        "target_premium": t["target_premium"],
                        "target_premium_2": t["target_premium_2"],
                        "sl_trailed": t.get("target1_hit", False),
                        "entry_time": t.get("entry_time", "")
                    }
        self.risk_manager.daily_trade_count = max(self.risk_manager.daily_trade_count, len(self.journal.trades))

    def is_market_open(self) -> bool:
        """Checks if current time is within NSE market hours (09:15 - 15:30 IST)."""
        now = datetime.now().time()
        return dtime(9, 15) <= now <= dtime(15, 30)

    def is_entry_allowed(self) -> bool:
        """Entry allowed between 09:20 and 14:45 IST."""
        now = datetime.now().time()
        return dtime(9, 20) <= now <= dtime(14, 45)

    def is_square_off_time(self) -> bool:
        """Mandatory square off at or after 15:15 IST."""
        now = datetime.now().time()
        return now >= dtime(15, 15)

    def fetch_live_feed(self) -> pd.DataFrame:
        """
        Fetches the latest intraday 5-min candles efficiently.
        Loads baseline once, then queries today's bars ONLY when a new 5-minute candle has closed,
        with a strict minimum 60-second cooldown to guarantee zero AB1021 rate-limit errors.
        """
        now = datetime.now()
        now_ts = time.time()

        # Smart 5-minute candle synchronization & Rate-limiting guard:
        # A new 5-minute candle only closes at 09:20, 09:25, 09:30, 09:35, etc.
        # Don't poll getCandleData unless:
        # 1. Baseline cache is not loaded yet (startup)
        # 2. At least 60 seconds have passed since the last API call
        # 3. A new 5-minute bar has completed (now >= last_candle_time + 5 mins + 5 sec)
        if self.cached_candles is not None:
            time_since_fetch = now_ts - self.last_fetch_ts
            min_cooldown = 60 if self.today_synced else 5
            if time_since_fetch < min_cooldown:
                return self.cached_candles
            if self.today_synced and self.last_candle_time is not None:
                try:
                    last_dt = pd.to_datetime(self.last_candle_time)
                    if hasattr(last_dt, 'tz_localize') and last_dt.tzinfo is None:
                        last_dt = last_dt.tz_localize("Asia/Kolkata")
                    # last_candle_time is the last CLOSED bar; fetch 8s after next close to avoid :00/:05 spikes
                    next_bar_ts = max(self.next_bar_close_ts, last_dt.timestamp() + 608)
                    if now_ts < next_bar_ts:
                        return self.cached_candles
                except Exception:
                    pass

        # If connected to Angel One
        if isinstance(self.broker, AngelOneBroker) and self.broker.is_connected:
            try:
                today_str = datetime.now().strftime("%Y-%m-%d")
                
                # Step 1: Ensure baseline historical candles (loaded once)
                if self.cached_candles is None:
                    console.print("[cyan]Loading baseline historical market candles from Angel One cache...[/cyan]")
                    from data.angel_fetcher import fetch_angel_historical_data
                    self.cached_candles = fetch_angel_historical_data(
                        days=5,
                        interval="FIVE_MINUTE",
                        force_refresh=False,
                        broker=self.broker
                    )
                    if not isinstance(self.cached_candles.index, pd.DatetimeIndex):
                        self.cached_candles.index = pd.to_datetime(self.cached_candles.index)
                    if self.cached_candles.index.tz is None:
                        self.cached_candles.index = self.cached_candles.index.tz_localize("Asia/Kolkata")
                    else:
                        self.cached_candles.index = self.cached_candles.index.tz_convert("Asia/Kolkata")
                    # If baseline refresh already pulled the current bar (< 5m old), skip redundant startup API hit
                    last_bar_ts = self.cached_candles.index[-1].timestamp()
                    if (now_ts - last_bar_ts) < 300:
                        self.today_synced = True
                        self.last_fetch_ts = time.time()
                        return self.cached_candles
                    # Small pause after baseline fetch before live intraday bar query to avoid rate limits
                    time.sleep(0.8)

                # Step 2: Fetch only today's completed 5-min candles using existing broker session
                params = {
                    "exchange": "NSE",
                    "symboltoken": "99926000",
                    "interval": "FIVE_MINUTE",
                    "fromdate": f"{today_str} 09:15",
                    "todate": f"{today_str} 15:30"
                }
                res = None
                for attempt in range(2):
                    try:
                        res = self.broker.smart_api.getCandleData(params)
                        break
                    except Exception as api_err:
                        if attempt == 0 and "access rate" in str(api_err).lower():
                            time.sleep(2.0)
                            continue
                        raise

                self.last_fetch_ts = time.time()
                if res and res.get("status") and res.get("data"):
                    today_data = res["data"]
                    df_today = pd.DataFrame(today_data, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
                    df_today["Timestamp"] = pd.to_datetime(df_today["Timestamp"])
                    df_today.set_index("Timestamp", inplace=True)
                    if df_today.index.tz is None:
                        df_today.index = df_today.index.tz_localize("Asia/Kolkata")
                    else:
                        df_today.index = df_today.index.tz_convert("Asia/Kolkata")
                    for col in ["Open", "High", "Low", "Close"]:
                        df_today[col] = df_today[col].astype(float)
                    df_today["Volume"] = df_today["Volume"].astype(int)
                    
                    # Merge with baseline candles
                    combined = pd.concat([self.cached_candles, df_today])
                    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
                    self.cached_candles = combined
                    self.today_synced = True
                    return self.cached_candles
                elif self.cached_candles is not None:
                    # Short 8s retry backoff if API returned empty/non-ok status instead of 60s lockout
                    self.last_fetch_ts = time.time() - 52.0
                    return self.cached_candles
            except Exception as e:
                # Short 8s retry backoff on transient rate-limit/network errors (avoids 60s multi-minute delays)
                self.last_fetch_ts = time.time() - 52.0
                if self.cached_candles is not None:
                    console.print(f"[yellow]Notice: Could not refresh today's candle bar yet ({e}). Retrying in ~8s.[/yellow]")
                    return self.cached_candles
                console.print(f"[yellow]Angel One live feed fallback ({e}), checking Yahoo Finance...[/yellow]")

        from data.fetcher import get_nifty_intraday_data
        try:
            df = get_nifty_intraday_data(period="5d", interval="5m", force_refresh=True)
            self.cached_candles = df
            self.last_fetch_ts = now_ts
            return df
        except Exception:
            from data.synthetic import generate_realistic_nifty_intraday
            return generate_realistic_nifty_intraday(days=5, interval_mins=5)

    def _is_contract_active(self, contract: str = "", strike: int = 0, option_type: str = "") -> bool:
        """Enforces 1 open position per contract while allowing opportunities in other contracts."""
        if contract and contract in self.active_trades:
            return True
        return any(
            t.get("strike") == strike and t.get("option_type") == option_type
            for t in self.active_trades.values()
        )

    def _get_option_token(self, tracker: Dict[str, Any]) -> str:
        """Returns cached Angel One symbol_token for an option tracker, resolving it if needed."""
        token = str(tracker.get("symbol_token") or "").strip()
        if token and token != "0":
            return token
        try:
            from core.option_resolver import RESOLVER
            contract_info = RESOLVER.get_nearest_contract(tracker["strike"], tracker["option_type"])
            if contract_info and contract_info.get("token"):
                token = str(contract_info["token"])
                tracker["symbol_token"] = token
                if not tracker.get("contract") and contract_info.get("symbol"):
                    tracker["contract"] = contract_info["symbol"]
                return token
        except Exception:
            pass
        return ""

    def _fetch_live_option_ltps(self) -> Dict[str, float]:
        """Fetches live NFO option LTPs for all active trades, Target-2 trackers, and Strategy Arena shadow trades."""
        ltps: Dict[str, float] = {}
        if not (isinstance(self.broker, AngelOneBroker) and self.broker.is_connected):
            return ltps

        all_trackers = (
            list(self.active_trades.items())
            + list(self.shadow_targets.items())
            + [(t["contract"], t) for t in self.arena.get_open_trackers() if t.get("contract")]
        )
        for contract_key, tracker in all_trackers:
            if contract_key in ltps:
                continue
            token = self._get_option_token(tracker)
            symbol = tracker.get("contract", contract_key)
            if token and symbol:
                try:
                    opt_ltp = self.broker.get_ltp(symbol=symbol, symbol_token=token, exchange="NFO")
                    if opt_ltp > 0:
                        ltps[contract_key] = float(opt_ltp)
                except Exception:
                    pass
        return ltps

    def _manage_all_active_trades(
        self,
        current_bar: Optional[pd.Series] = None,
        live_spot: Optional[float] = None,
        option_ltps: Optional[Dict[str, float]] = None
    ):
        """Monitors all open contracts and informational Target-2 shadow trackers."""
        option_ltps = option_ltps or {}

        for contract_key in list(self.active_trades.keys()):
            trade = self.active_trades.get(contract_key)
            if trade is not None:
                exited = self._manage_live_position(
                    trade,
                    current_bar=current_bar,
                    live_spot=live_spot,
                    option_ltp=option_ltps.get(contract_key)
                )
                if exited:
                    self.active_trades.pop(contract_key, None)

        # Check closed trades watching for informational Target 2 milestone
        if self.shadow_targets:
            if current_bar is not None:
                high, low = float(current_bar['High']), float(current_bar['Low'])
            elif live_spot is not None:
                high = low = float(live_spot)
            else:
                high = low = None

            for contract_key in list(self.shadow_targets.keys()):
                st = self.shadow_targets[contract_key]
                is_ce = st['option_type'] == "CE"
                opt_ltp = option_ltps.get(contract_key)

                t2_hit_by_ltp = opt_ltp is not None and opt_ltp >= st['target_premium_2']
                t2_hit_by_spot = high is not None and (
                    (is_ce and high >= st['spot_target_2']) or (not is_ce and low <= st['spot_target_2'])
                )
                spot_reverted = high is not None and (
                    (is_ce and low <= st['entry_spot']) or (not is_ce and high >= st['entry_spot'])
                )

                if t2_hit_by_ltp or t2_hit_by_spot:
                    hit_note = f"LTP ₹{opt_ltp:.1f}" if t2_hit_by_ltp else f"Spot {st['spot_target_2']:.1f}"
                    console.print(f"[bold cyan]📣 Target 2 Info Hit ({contract_key}): ₹{st['target_premium_2']:.1f} (via {hit_note})[/bold cyan]")
                    t2_info = format_target2_info_alert(
                        contract=contract_key,
                        entry_premium=st['entry_premium'],
                        target_premium_2=st['target_premium_2']
                    )
                    send_telegram_alert(t2_info)
                    send_whatsapp_alert(t2_info)
                    self.shadow_targets.pop(contract_key, None)
                elif self.is_square_off_time() or spot_reverted:
                    self.shadow_targets.pop(contract_key, None)

        arena_exits = self.arena.on_tick(
            current_bar=current_bar,
            live_spot=live_spot,
            option_ltps=option_ltps,
            is_square_off=self.is_square_off_time(),
        )
        for msg in arena_exits:
            console.print(f"[dim][Arena Exit] {msg}[/dim]")

    def _get_nearest_expiry_date(self, ref_date, spot: float = 25000.0):
        """Resolves the nearest weekly NIFTY option expiry date from NFO instrument master."""
        if self._cached_expiry_for_date == ref_date and self._cached_expiry_date is not None:
            return self._cached_expiry_date

        expiry_date = None
        try:
            from core.option_resolver import RESOLVER
            atm_strike = int(round(spot / MARKET.strike_gap) * MARKET.strike_gap)
            for opt_t in ("CE", "PE"):
                info = RESOLVER.get_nearest_contract(atm_strike, opt_t)
                if info and info.get("expiry"):
                    exp = datetime.strptime(info["expiry"], "%d%b%Y").date()
                    if exp >= ref_date:
                        expiry_date = exp
                        break
        except Exception:
            pass

        if expiry_date is None:
            # Fallback to Tuesday weekly expiry (NSE NIFTY weekly expiry)
            days_to_tue = (1 - ref_date.weekday()) % 7
            from datetime import timedelta
            expiry_date = ref_date + timedelta(days=days_to_tue)

        self._cached_expiry_for_date = ref_date
        self._cached_expiry_date = expiry_date
        return expiry_date

    def evaluate_new_bar(self, df_ind: pd.DataFrame):
        """Processes the most recent completed 5-minute bar."""
        df_feat = engineer_features(df_ind).dropna()
        if df_feat.empty:
            return

        latest_bar = df_feat.iloc[-1]
        candle_time = df_feat.index[-1]
        now_dt = datetime.now(candle_time.tzinfo) if getattr(candle_time, "tzinfo", None) is not None else datetime.now()
        self.risk_manager.reset_daily_metrics_if_new_day(now_dt.date())

        # Never trigger signals on an unclosed, still-forming 5m bar:
        # If the trailing bar is < 295s old today, evaluate the most recently COMPLETED bar (iloc[-2]) instead.
        if candle_time.date() == now_dt.date() and 0 <= (now_dt - candle_time).total_seconds() < 295 and len(df_feat) >= 2:
            self.next_bar_close_ts = candle_time.timestamp() + 308
            eval_idx = len(df_feat) - 2
        else:
            self.next_bar_close_ts = candle_time.timestamp() + 608
            eval_idx = len(df_feat) - 1

        latest_bar = df_feat.iloc[eval_idx]
        candle_time = df_feat.index[eval_idx]
        prev_bar = (
            df_feat.iloc[eval_idx - 1]
            if eval_idx >= 1 and df_feat.index[eval_idx - 1].date() == candle_time.date()
            else None
        )
        ref_1h = get_intraday_1h_ref_close(df_feat, eval_idx)

        if candle_time == self.last_candle_time:
            return # Already evaluated this bar
        self.last_candle_time = candle_time

        bar_age_sec = (now_dt - candle_time).total_seconds()
        is_today_candle = candle_time.date() == now_dt.date()
        is_fresh_candle = is_today_candle and abs(bar_age_sec) <= 900

        # Startup baseline sync: do NOT fire an immediate trade on the initial historical/startup bar
        if not self.startup_synced:
            self.startup_synced = True
            console.print(
                f"[cyan][Startup] Baseline synced to {candle_time.strftime('%Y-%m-%d %H:%M IST')} "
                f"(Spot: ₹{latest_bar['Close']:,.1f}). Waiting for next live 5m bar before scanning signals...[/cyan]"
            )
            return

        console.print(f"[dim][{datetime.now().strftime('%H:%M:%S')}] New 5m Bar ({candle_time.strftime('%H:%M')}): ₹{latest_bar['Close']:,.1f} (VWAP: ₹{latest_bar['VWAP']:,.1f})[/dim]")

        # 1. Manage all currently active trades, Target-2 trackers, and Strategy Arena shadow trades
        if is_fresh_candle and (self.active_trades or self.shadow_targets or self.arena.get_open_trackers()):
            option_ltps = self._fetch_live_option_ltps()
            self._manage_all_active_trades(current_bar=latest_bar, option_ltps=option_ltps)

        # Guard against stale/non-today bars so an outdated candle never triggers an entry
        if not is_fresh_candle:
            console.print(f"[yellow]Skipping signal scan: candle {candle_time.strftime('%Y-%m-%d %H:%M')} is stale or not from today's live session.[/yellow]")
            return

        # Stale-bar entry rejection: reject entries > 90s past 5m bar close (300s bar + 90s grace = 390s)
        if bar_age_sec > 390:
            delay_past_close = int(bar_age_sec - 300)
            console.print(f"[yellow]Entry skipped: Bar {candle_time.strftime('%H:%M')} arrived {delay_past_close}s past close (> 90s stale-bar guard).[/yellow]")
            return

        # 2. Check entry timing filter
        if not self.is_entry_allowed():
            return

        spot_close = float(latest_bar['Close'])
        expiry_date = self._get_nearest_expiry_date(now_dt.date(), spot=spot_close)
        is_zero_dte = (expiry_date == now_dt.date())
        days_to_expiry = max((expiry_date - now_dt.date()).days, 0)
        dte = max(days_to_expiry * 0.4 + 0.1, 0.15)

        pred = self.classifier.predict(latest_bar)
        bull_prob = pred['bull_prob']
        bear_prob = pred['bear_prob']

        # Parallel shadow evaluation (Unified PB+ORB + benchmark tracks; no extra real orders/alerts)
        st_15m = compute_closed_15m_supertrend(df_ind.loc[:candle_time], now_dt)
        arena_logs = self.arena.on_bar(
            bar=latest_bar,
            now_dt=now_dt,
            bull_prob=bull_prob,
            bear_prob=bear_prob,
            st_15m=st_15m,
            is_zero_dte=is_zero_dte,
            dte_days=dte,
            entry_spot=spot_close,
            analyst=self.analyst,
            broker=self.broker,
            prev_bar=prev_bar,
            intraday_1h_ref=ref_1h,
        )
        for msg in arena_logs:
            console.print(f"[dim][Arena Entry] {msg}[/dim]")

        # Cooldown guard (10 min after a Stop Loss); per-contract lock allows concurrent trades in other contracts
        if self.last_sl_time is not None and (now_dt.replace(tzinfo=None) - self.last_sl_time).total_seconds() < 600:
            console.print("[dim]Entry skipped: 10-min post-Stop-Loss cooldown active.[/dim]")
            return

        # 3. Check Risk Manager Circuit Breakers & Daily Trade Cap
        if RISK.max_trades_per_day is not None and RISK.max_trades_per_day > 0 and len(self.journal.trades) >= RISK.max_trades_per_day:
            console.print(f"[yellow]Trade Skipped: Max daily trade limit ({RISK.max_trades_per_day}) reached.[/yellow]")
            return
        can_trade, reason = self.risk_manager.can_take_trade()
        if not can_trade:
            console.print(f"[yellow]Trade Skipped: {reason}[/yellow]")
            return

        # 4. Evaluate Primary Strategy (ORB Momentum Pro)
        primary_res = evaluate_unified_signal(
            bar=latest_bar,
            prev_bar=prev_bar,
            now_time=now_dt.time(),
            intraday_1h_ref=ref_1h,
        )
        signal = primary_res[0] if primary_res else None
        primary_conf = primary_res[1] if primary_res else max(bull_prob, bear_prob)
        if primary_res:
            console.print(f"[bold cyan][Strategy] {primary_res[2]} signal: {signal}[/bold cyan]")

        if signal:
            # Verify live spot anchor so entry_spot/SL cannot diverge from real-time feed
            entry_spot = spot_close
            if isinstance(self.broker, AngelOneBroker) and self.broker.is_connected:
                try:
                    live_spot = self.broker.get_ltp("Nifty 50", "99926000", "NSE")
                    if live_spot > 0:
                        if abs(live_spot - spot_close) > 50.0:
                            console.print(f"[yellow]Signal skipped: Bar close (₹{spot_close:.1f}) diverged from live spot (₹{live_spot:.1f}).[/yellow]")
                            return
                        adverse_drift = (spot_close - live_spot) if signal == "BUY_CE" else (live_spot - spot_close)
                        if adverse_drift > STRATEGY.max_adverse_spot_drift:
                            console.print(
                                f"[yellow]Signal skipped: Live spot (₹{live_spot:.1f}) already moved {adverse_drift:.1f} pts "
                                f"against {signal} vs bar close (₹{spot_close:.1f}) (> {STRATEGY.max_adverse_spot_drift:.0f} pts).[/yellow]"
                            )
                            return
                        entry_spot = float(live_spot)
                except Exception:
                    pass

            option_type = "CE" if signal == "BUY_CE" else "PE"
            candidate_strike = self.analyst.bs_engine.select_strike(
                spot=entry_spot,
                option_type=option_type,
                selection_mode=STRATEGY.strike_selection,
                strike_gap=MARKET.strike_gap
            )
            if self._is_contract_active(strike=candidate_strike, option_type=option_type):
                console.print(f"[dim]Signal skipped: NIFTY {candidate_strike} {option_type} already has an active trade.[/dim]")
                return

            candle_dict = latest_bar.to_dict()
            candle_dict['Close'] = entry_spot
            candle_dict['time_str'] = datetime.now().strftime("%H:%M IST")

            advisory = self.analyst.analyze_setup(
                current_candle=candle_dict,
                ml_prediction={"signal": signal, "confidence": primary_conf},
                iv=STRATEGY.default_iv,
                dte_days=dte,
                broker=self.broker,
                tp_rr=STRATEGY.min_risk_reward,
            )

            if advisory:
                if self._is_contract_active(
                    contract=advisory['contract'],
                    strike=advisory['strike'],
                    option_type=advisory['option_type']
                ):
                    console.print(f"[dim]Signal skipped: {advisory['contract']} already has an active trade.[/dim]")
                    return

                # Check position sizing
                pos_res = self.risk_manager.calculate_position_size(
                    entry_premium=advisory['entry_premium'],
                    risk_per_share=advisory['risk_per_share']
                )

                if self.auto_trade and not (pos_res.is_valid and pos_res.lots >= 1):
                    console.print(f"[yellow]Auto-Trade skipped: {pos_res.rejection_reason}[/yellow]")
                    return

                lots = pos_res.lots if (pos_res.is_valid and pos_res.lots >= 1) else 1
                qty = pos_res.quantity if (pos_res.is_valid and pos_res.lots >= 1) else MARKET.lot_size
                if not pos_res.is_valid:
                    console.print(f"[dim]Advisory note: {pos_res.rejection_reason}. Tracking 1-lot ({qty} Qty) advisory & SL/TP alerts.[/dim]")

                display_signal_card(advisory)

                # Dispatch Telegram / WhatsApp alerts if configured
                tg_msg = format_telegram_alert(advisory, lots=lots, quantity=qty)
                if send_telegram_alert(tg_msg):
                    console.print("[bold green]✓ Telegram Trade Alert dispatched.[/bold green]")
                if send_whatsapp_alert(tg_msg):
                    console.print("[bold green]✓ WhatsApp Trade Alert dispatched.[/bold green]")

                # Always record into persistent trade journal & active tracker whenever an alert is sent
                trade_payload = {
                    "contract": advisory['contract'],
                    "symbol_token": advisory.get('symbol_token', ''),
                    "option_type": advisory['option_type'],
                    "strike": advisory['strike'],
                    "lots": lots,
                    "quantity": qty,
                    "entry_time": datetime.now().strftime("%H:%M:%S"),
                    "entry_premium": advisory['entry_premium'],
                    "entry_spot": entry_spot,
                    "spot_sl": advisory['spot_sl'],
                    "spot_target": advisory['spot_target'],
                    "spot_target_2": advisory['spot_target_2'],
                    "sl_premium": advisory['sl_premium'],
                    "target_premium": advisory['target_premium'],
                    "target_premium_2": advisory['target_premium_2'],
                    "ai_confidence": advisory.get('ai_confidence', 'N/A')
                }
                journal_id = self.journal.record_entry(trade_payload)

                if self.auto_trade:
                    console.print(f"[bold green]🚀 AUTO-TRADE TRIGGERED: Placing {lots} Lots ({qty} Qty) on {advisory['contract']}...[/bold green]")
                    res = self.broker.place_order(
                        symbol=advisory['contract'],
                        action="BUY",
                        quantity=qty,
                        price=advisory['entry_premium'],
                        sl=advisory['sl_premium'],
                        target=advisory['target_premium'],
                        target_2=advisory['target_premium_2'],
                        strike=advisory['strike'],
                        option_type=advisory['option_type']
                    )
                    console.print(f"[bold green]✓ Order Executed: {res.message}[/bold green]")

                self.active_trades[advisory['contract']] = {
                    "journal_id": journal_id,
                    "contract": advisory['contract'],
                    "symbol_token": advisory.get('symbol_token', ''),
                    "option_type": advisory['option_type'],
                    "strike": advisory['strike'],
                    "lots": lots,
                    "quantity": qty,
                    "entry_spot": entry_spot,
                    "entry_premium": advisory['entry_premium'],
                    "spot_sl": advisory['spot_sl'],
                    "spot_target": advisory['spot_target'],
                    "spot_target_2": advisory['spot_target_2'],
                    "sl_premium": advisory['sl_premium'],
                    "target_premium": advisory['target_premium'],
                    "target_premium_2": advisory['target_premium_2'],
                    "sl_trailed": False,
                    "entry_time": datetime.now().strftime("%H:%M:%S")
                }

    def _manage_live_position(
        self,
        trade: Dict[str, Any],
        current_bar: Optional[pd.Series] = None,
        live_spot: Optional[float] = None,
        option_ltp: Optional[float] = None
    ) -> bool:
        """Monitors an active trade against SL, Target 1, Target 2, and 15:15 IST cutoff. Returns True if exited."""
        if trade is None:
            return False

        if current_bar is not None:
            high = float(current_bar['High'])
            low = float(current_bar['Low'])
        elif live_spot is not None:
            high = low = float(live_spot)
        else:
            high = low = None

        opt_ltp = float(option_ltp) if (option_ltp is not None and option_ltp > 0) else None
        if high is None and opt_ltp is None and not self.is_square_off_time():
            return False

        is_ce = trade['option_type'] == "CE"

        exit_triggered = False
        exit_reason = ""
        exit_alert_msg = ""
        exit_premium_used = trade['entry_premium']

        # 1. Mandatory 15:15 IST Square-off
        if self.is_square_off_time():
            exit_triggered = True
            exit_reason = "15:15 IST Mandatory Intraday Square-off"
            exit_premium_used = round(opt_ltp, 1) if opt_ltp is not None else trade['entry_premium']
            exit_alert_msg = format_time_squareoff_alert(
                contract=trade['contract'],
                entry_premium=trade['entry_premium'],
                exit_premium=exit_premium_used,
                quantity=trade['quantity']
            )

        # 2. Stop Loss Check (either real Option LTP or Spot level)
        else:
            sl_hit_by_ltp = opt_ltp is not None and opt_ltp <= trade['sl_premium']
            sl_hit_by_spot = high is not None and (
                (is_ce and low <= trade['spot_sl']) or (not is_ce and high >= trade['spot_sl'])
            )
            t1_hit_by_ltp = opt_ltp is not None and opt_ltp >= trade['target_premium']
            t1_hit_by_spot = high is not None and (
                (is_ce and high >= trade['spot_target']) or (not is_ce and low <= trade['spot_target'])
            )

            if sl_hit_by_ltp or sl_hit_by_spot:
                exit_triggered = True
                was_trailed = trade.get('sl_trailed', False)
                if not was_trailed:
                    self.last_sl_time = datetime.now()
                trigger_src = f"Option LTP ₹{opt_ltp:.1f}" if sl_hit_by_ltp else f"Spot {trade['spot_sl']:.1f}"
                exit_reason = "Stop Loss Hit (Trailed to Breakeven)" if was_trailed else f"Hard Stop Loss Hit ({trigger_src})"
                exit_premium_used = trade['entry_premium'] if was_trailed else trade['sl_premium']
                exit_alert_msg = format_stoploss_alert(
                    contract=trade['contract'],
                    entry_premium=trade['entry_premium'],
                    sl_premium=exit_premium_used,
                    lots=trade['lots'],
                    quantity=trade['quantity'],
                    was_trailed=was_trailed
                )

            # 3. Target 1 Check — Single-lot mode books 100% profit & closes position immediately
            elif t1_hit_by_ltp or t1_hit_by_spot:
                exit_triggered = True
                trigger_src = f"Option LTP ₹{opt_ltp:.1f}" if t1_hit_by_ltp else f"Spot {trade['spot_target']:.1f}"
                exit_reason = f"Target 1 Hit (Full Profit Booked @ {trigger_src})"
                exit_premium_used = trade['target_premium']
                exit_alert_msg = format_target1_alert(
                    contract=trade['contract'],
                    entry_premium=trade['entry_premium'],
                    target_premium=trade['target_premium'],
                    lots=trade['lots'],
                    quantity=trade['quantity']
                )
                # Keep lightweight shadow watch so user still gets an FYI alert if Target 2 hits
                self.shadow_targets[trade['contract']] = {
                    "contract": trade['contract'],
                    "symbol_token": trade.get('symbol_token', ''),
                    "strike": trade['strike'],
                    "option_type": trade['option_type'],
                    "entry_spot": trade['entry_spot'],
                    "spot_target_2": trade['spot_target_2'],
                    "entry_premium": trade['entry_premium'],
                    "target_premium_2": trade['target_premium_2']
                }

        # Execute Exit if triggered
        if exit_triggered:
            console.print(f"[bold red]🔔 EXIT TRIGGERED ({trade['contract']}): {exit_reason}[/bold red]")
            closed_net_pnl = None
            if trade.get('journal_id'):
                self.journal.record_exit(trade['journal_id'], exit_premium_used, exit_reason)
                for jt in self.journal.trades:
                    if jt.get("id") == trade['journal_id']:
                        closed_net_pnl = float(jt.get("net_pnl", 0.0))
                        break
            if closed_net_pnl is None:
                gross = (exit_premium_used - trade['entry_premium']) * trade['quantity']
                costs = self.risk_manager.calculate_costs(trade['entry_premium'], exit_premium_used, trade['quantity'])
                closed_net_pnl = gross - costs['total_costs']
            self.risk_manager.update_capital(closed_net_pnl)

            if self.auto_trade:
                res = self.broker.place_order(trade['contract'], "SELL", trade['quantity'], price=exit_premium_used)
                console.print(f"[yellow]{res.message}[/yellow]")
            if exit_alert_msg:
                send_telegram_alert(exit_alert_msg)
                send_whatsapp_alert(exit_alert_msg)
        return exit_triggered

    def send_and_save_eod_summary(self) -> str:
        """Generates, prints, persists to disk, and sends the EOD summary & Strategy Arena comparison."""
        summary = self.journal.get_eod_summary()
        from live.notifier import format_eod_summary_alert, send_telegram_alert, send_whatsapp_alert
        
        # 1. Format Primary EOD + Multi-Strategy Arena Leaderboard
        eod_msg = format_eod_summary_alert(summary)
        comp_path = self.arena.save_comparison_report()
        arena_report = self.arena.format_comparison_report()
        full_eod_msg = f"{eod_msg}\n\n{arena_report}"
        
        # 2. Print to Console
        console.print("\n[bold cyan]═══════════════════ END OF DAY PERFORMANCE REPORT ═══════════════════[/bold cyan]")
        console.print(full_eod_msg)
        console.print("[bold cyan]═════════════════════════════════════════════════════════════════════[/bold cyan]\n")
        
        # 3. Save persistent copies to disk
        reports_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")
        os.makedirs(reports_dir, exist_ok=True)
        txt_path = os.path.join(reports_dir, f"daily_summary_{summary['date']}.txt")
        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(full_eod_msg)
            console.print(f"[bold green]✓ Saved persistent EOD report copy to:[/] [cyan]{txt_path}[/cyan]")
            console.print(f"[bold green]✓ Saved Multi-Strategy comparison report to:[/] [cyan]{comp_path}[/cyan]")
        except Exception as e:
            console.print(f"[yellow]Could not save EOD text copy: {e}[/yellow]")
            
        # 4. Dispatch to Telegram and WhatsApp
        if send_telegram_alert(full_eod_msg):
            console.print("[bold green]✓ EOD Summary Report dispatched to Telegram![/bold green]")
        if send_whatsapp_alert(full_eod_msg):
            console.print("[bold green]✓ EOD Summary Report dispatched to WhatsApp![/bold green]")
        return full_eod_msg

    def start_loop(self):
        """Main live loop polling candles every interval."""
        console.print("[bold cyan]⚡ Live NIFTY Options AI Scanner Started.[/bold cyan]")
        console.print(f"Auto-Execution: [bold]{'ENABLED' if self.auto_trade else 'DISABLED (Advisory Only)'}[/bold]")
        console.print("Press Ctrl+C to stop scanner.\n")

        try:
            while True:
                # EOD Report Trigger & Clean Auto-Shutdown (at or after 15:30 IST)
                now_t = datetime.now().time()
                if now_t >= dtime(15, 30):
                    if self.active_trades or self.arena.get_open_trackers():
                        option_ltps = self._fetch_live_option_ltps()
                        self._manage_all_active_trades(option_ltps=option_ltps)
                    if not self.eod_report_sent:
                        self.send_and_save_eod_summary()
                        self.eod_report_sent = True
                    console.print("[bold cyan]⏹ Market closed (15:30 IST). Live scanner stopping automatically.[/bold cyan]")
                    break

                # Real-time position & Target-2 info tracking between 5m bars using lightweight Spot + Option LTP
                if (self.active_trades or self.shadow_targets or self.arena.get_open_trackers()) and isinstance(self.broker, AngelOneBroker) and self.broker.is_connected:
                    try:
                        spot_ltp = self.broker.get_ltp("Nifty 50", "99926000", "NSE")
                        spot_arg = spot_ltp if spot_ltp > 0 else None
                    except Exception:
                        spot_arg = None
                    option_ltps = self._fetch_live_option_ltps()
                    if spot_arg is not None or option_ltps:
                        self._manage_all_active_trades(live_spot=spot_arg, option_ltps=option_ltps)
                    # Brief spacing before fetch_live_feed() so LTP + getCandleData don't hit Angel One back-to-back
                    time.sleep(0.5)

                df = self.fetch_live_feed()
                df_ind = add_all_indicators(df)
                self.evaluate_new_bar(df_ind)
                time.sleep(self.poll_interval)
        except KeyboardInterrupt:
            console.print("\n[yellow]Scanner paused by user.[/yellow]")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true", help="Enable automatic paper/broker order execution")
    args = parser.parse_args()
    
    runner = LiveMarketRunner(auto_trade=args.auto, poll_interval_sec=10)
    runner.start_loop()

