from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List, Optional
from collections import defaultdict, deque
import math


class AdvancedMMStrategy(Strategy):
    """
    Adaptive Avellaneda-Stoikov Market Maker for Market Royale.

    Core idea: provide two-sided limit-order liquidity, capturing the spread
    while managing inventory risk through dynamic pricing.

    Key features:
      1. EMA-based log-return volatility estimation
      2. Inventory-penalized fair-value skew (Avellaneda-Stoikov)
      3. Multi-level limit order layering (2 levels each side)
      4. News-severity driven regime shifting
      5. Adverse-selection guards from order-book imbalance & trade flow
      6. Terminal unwinding in the last ~500 ticks
      7. 0.5% seller-tax compensation baked into ask pricing
      8. Fully asset-adaptive — all params derived from live data
    """

    # ── CONSTANTS (class-level for visibility, but all adaptive at runtime) ──

    # Volatility EMA
    VOL_EMA_ALPHA: float = 0.04          # ~25-tick half-life
    VOL_FLOOR_BPS: float = 1e-6          # absolute floor for vol

    # Spread
    SPREAD_VOL_MULT: float = 2.5         # base spread = mult * σ
    SPREAD_MIN_BPS: float = 0.001        # min spread as fraction of price
    INV_RISK_AVERSION: float = 0.0008    # γ for quadratic inventory penalty

    # Quoting
    N_LAYERS: int = 2                    # number of limit-order layers each side
    LAYER_STEP_MULT: float = 0.6         # each outer layer is step_mult * spread wider
    BASE_CLIP_FRAC: float = 0.06         # base order size as frac of max_pos
    OUTER_CLIP_MULT: float = 1.5         # outer layers are bigger

    # News
    NEWS_SKEW_MULT: float = 0.0015       # price skew per unit of news severity
    NEWS_WIDE_THRESH: int = 5            # |news| >= this → widen spread significantly
    NEWS_PULL_THRESH: int = 8            # |news| >= this → pull quotes entirely

    # Momentum
    MOM_EMA_ALPHA: float = 0.08          # momentum EMA decay
    MOM_SKEW_MULT: float = 0.3          # how much momentum shifts the fair price

    # Terminal unwind
    UNWIND_START_FRAC: float = 0.90      # start unwinding at 90% of session
    TERMINAL_FRAC: float = 0.98          # use market orders at 98% of session

    # Order-book imbalance
    IMBAL_SKEW_MULT: float = 0.15        # skew from book imbalance

    def __init__(self):
        # ── Per-commodity rolling state ──
        self._prev_mid: Dict[str, float] = {}
        self._vol: Dict[str, float] = {}             # EMA of σ²
        self._momentum: Dict[str, float] = {}         # EMA of log-returns
        self._tick_count: int = 0
        self._total_ticks: int = 5100                 # 5000 + 100 bootstrap default
        self._tick_sizes: Dict[str, float] = {}

    # ────────────────────────────────────────────────────────────────────────
    #  HELPERS
    # ────────────────────────────────────────────────────────────────────────

    def _update_vol(self, commodity: str, mid: float) -> float:
        """Update and return the EMA volatility estimate (σ, not σ²)."""
        prev = self._prev_mid.get(commodity)
        self._prev_mid[commodity] = mid

        if prev is None or prev <= 0 or mid <= 0:
            return self._vol.get(commodity, self.VOL_FLOOR_BPS)

        try:
            log_ret = math.log(mid / prev)
        except:
            return self._vol.get(commodity, self.VOL_FLOOR_BPS)

        ret_sq = log_ret * log_ret
        alpha = self.VOL_EMA_ALPHA

        if commodity not in self._vol:
            self._vol[commodity] = ret_sq
        else:
            self._vol[commodity] = alpha * ret_sq + (1 - alpha) * self._vol[commodity]

        # Also update momentum EMA
        m_alpha = self.MOM_EMA_ALPHA
        if commodity not in self._momentum:
            self._momentum[commodity] = log_ret
        else:
            self._momentum[commodity] = m_alpha * log_ret + (1 - m_alpha) * self._momentum[commodity]

        vol = math.sqrt(max(self._vol[commodity], self.VOL_FLOOR_BPS ** 2))
        return vol

    def _infer_tick_size(self, commodity: str, obs: Observation) -> float:
        """Infer the minimum price increment from the order book."""
        if commodity in self._tick_sizes:
            return self._tick_sizes[commodity]

        gaps = []
        try:
            depths = []
            if hasattr(obs, 'bid_depth') and obs.bid_depth:
                depths.extend(obs.bid_depth)
            if hasattr(obs, 'ask_depth') and obs.ask_depth:
                depths.extend(obs.ask_depth)

            prices = sorted(set(
                lvl[0] if isinstance(lvl, (list, tuple)) else getattr(lvl, 'price', 0)
                for lvl in depths
            ))
            for i in range(1, len(prices)):
                g = abs(prices[i] - prices[i - 1])
                if g > 1e-12:
                    gaps.append(g)
        except:
            pass

        if gaps:
            tick = min(gaps)
        elif obs.midprice and obs.midprice > 0:
            tick = obs.midprice * 0.0001  # fallback: 1 bps
        else:
            tick = 0.01

        self._tick_sizes[commodity] = tick
        return tick

    def _book_imbalance(self, obs: Observation) -> float:
        """
        Compute order-book imbalance ∈ [-1, +1].
        Positive = more bid depth (buy pressure), Negative = more ask depth.
        """
        bid_qty = 0.0
        ask_qty = 0.0
        try:
            if hasattr(obs, 'bid_depth') and obs.bid_depth:
                for lvl in obs.bid_depth:
                    q = lvl[1] if isinstance(lvl, (list, tuple)) else getattr(lvl, 'quantity', 0)
                    bid_qty += abs(q)
            if hasattr(obs, 'ask_depth') and obs.ask_depth:
                for lvl in obs.ask_depth:
                    q = lvl[1] if isinstance(lvl, (list, tuple)) else getattr(lvl, 'quantity', 0)
                    ask_qty += abs(q)
        except:
            return 0.0

        total = bid_qty + ask_qty
        if total < 1e-9:
            return 0.0
        return (bid_qty - ask_qty) / total

    def _trade_flow_signal(self, obs: Observation) -> float:
        """
        Analyze last_trades to detect aggressive buyer/seller dominance.
        Returns a value in roughly [-1, +1]: positive = buying pressure.
        """
        try:
            trades = obs.last_trades
            if not trades:
                return 0.0

            buy_vol = 0.0
            sell_vol = 0.0
            for t in trades:
                qty = 0
                side = None
                if isinstance(t, dict):
                    qty = abs(t.get('quantity', 0))
                    side = t.get('side', None)
                else:
                    qty = abs(getattr(t, 'quantity', 0))
                    side = getattr(t, 'side', None)

                if side is not None:
                    # Try to determine if it was a buy or sell aggressor
                    side_str = str(side).upper()
                    if 'BID' in side_str or 'BUY' in side_str:
                        buy_vol += qty
                    elif 'ASK' in side_str or 'SELL' in side_str:
                        sell_vol += qty
                else:
                    # If no side info, skip
                    pass

            total = buy_vol + sell_vol
            if total < 1e-9:
                return 0.0
            return (buy_vol - sell_vol) / total

        except:
            return 0.0

    def _session_progress(self) -> float:
        """Returns fraction of session elapsed, 0.0 to 1.0."""
        return min(self._tick_count / max(self._total_ticks, 1), 1.0)

    # ────────────────────────────────────────────────────────────────────────
    #  MAIN LOGIC
    # ────────────────────────────────────────────────────────────────────────

    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        self._tick_count += 1
        orders: List[OrderRequest] = []

        # ── Always cancel all resting orders first (fresh quotes each tick) ──
        orders.append(OrderRequest.cancel_all_orders())

        for commodity, obs in observations.items():
            try:
                new_orders = self._quote_commodity(commodity, obs)
                orders.extend(new_orders)
            except:
                # Safety net — never crash
                pass

        return orders

    def _quote_commodity(self, commodity: str, obs: Observation) -> List[OrderRequest]:
        """Generate quotes for one commodity."""
        orders: List[OrderRequest] = []

        # ── Attempt to read dynamic limits from observation ──
        try:
            max_pos = float(obs.max_position)
        except:
            max_pos = 500.0

        try:
            seller_tax = float(obs.seller_tax_rate)
        except:
            seller_tax = 0.005

        # ── Need a valid midprice to quote ──
        mid = obs.midprice
        if mid is None or mid <= 0:
            # Can't quote without a reference price — try to infer from bid/ask
            if obs.best_bid is not None and obs.best_ask is not None:
                mid = (obs.best_bid + obs.best_ask) / 2.0
            elif obs.best_bid is not None:
                mid = obs.best_bid
            elif obs.best_ask is not None:
                mid = obs.best_ask
            else:
                return orders  # truly no price info
            if mid <= 0:
                return orders

        # ── Volatility ──
        vol = self._update_vol(commodity, mid)
        tick_size = self._infer_tick_size(commodity, obs)

        # ── Current position ──
        try:
            pos = float(obs.position)
        except:
            pos = 0.0

        pos_frac = pos / max_pos  # ∈ [-1, +1]

        # ── Session progress & terminal logic ──
        progress = self._session_progress()

        # ── TERMINAL UNWIND: aggressive market orders in final ticks ──
        if progress >= self.TERMINAL_FRAC and abs(pos) > 0:
            # Aggressively unwind remaining position with market orders
            unwind_qty = min(abs(pos), max(1, int(abs(pos) * 0.25)))
            if pos > 0 and obs.best_bid is not None:
                orders.append(OrderRequest(
                    side=Side.ASK,
                    order_type=OrderType.MARKET,
                    quantity=unwind_qty,
                    commodity=commodity,
                ))
            elif pos < 0 and obs.best_ask is not None:
                orders.append(OrderRequest(
                    side=Side.BID,
                    order_type=OrderType.MARKET,
                    quantity=unwind_qty,
                    commodity=commodity,
                ))
            return orders  # don't place new limit orders in terminal phase

        # ── NEWS ANALYSIS ──
        try:
            news_val = obs.news.get(commodity, 0) if obs.news else 0
        except:
            news_val = 0

        abs_news = abs(news_val)

        # Extreme news → pull all quotes for this commodity
        if abs_news >= self.NEWS_PULL_THRESH:
            # Only unwind if we're on the wrong side
            if news_val > 0 and pos < 0 and obs.best_ask is not None:
                # Positive news but we're short → cover
                cover_qty = min(abs(pos), max(1, int(abs(pos) * 0.5)))
                orders.append(OrderRequest(
                    side=Side.BID,
                    order_type=OrderType.MARKET,
                    quantity=cover_qty,
                    commodity=commodity,
                ))
            elif news_val < 0 and pos > 0 and obs.best_bid is not None:
                # Negative news but we're long → dump
                dump_qty = min(abs(pos), max(1, int(abs(pos) * 0.5)))
                orders.append(OrderRequest(
                    side=Side.ASK,
                    order_type=OrderType.MARKET,
                    quantity=dump_qty,
                    commodity=commodity,
                ))
            return orders  # stay out until news calms down

        # ── FAIR PRICE CALCULATION ──
        fair = mid

        # 1. Inventory skew (Avellaneda-Stoikov): push price against inventory
        #    reservation_price = mid - γ * pos * σ²
        gamma = self.INV_RISK_AVERSION
        inv_skew = -gamma * pos * (vol ** 2) * mid
        fair += inv_skew

        # 2. News skew: shift fair price in news direction
        news_skew = news_val * self.NEWS_SKEW_MULT * mid
        fair += news_skew

        # 3. Momentum skew: lean into short-term trends
        momentum = self._momentum.get(commodity, 0.0)
        mom_skew = momentum * self.MOM_SKEW_MULT * mid
        fair += mom_skew

        # 4. Order-book imbalance: shift toward denser side
        imbal = self._book_imbalance(obs)
        imbal_skew = imbal * self.IMBAL_SKEW_MULT * vol * mid
        fair += imbal_skew

        # ── SPREAD CALCULATION ──
        # Base spread from volatility
        base_half_spread = max(
            self.SPREAD_VOL_MULT * vol * mid,    # volatility-based
            self.SPREAD_MIN_BPS * mid,            # minimum floor
            tick_size,                             # tick-size floor
        )

        # Inventory penalty: quadratic widening
        inv_penalty = 1.0 + 2.0 * (pos_frac ** 2)
        half_spread = base_half_spread * inv_penalty

        # News widening
        if abs_news >= self.NEWS_WIDE_THRESH:
            news_mult = 1.0 + 0.3 * (abs_news - self.NEWS_WIDE_THRESH + 1)
            half_spread *= news_mult

        # Trade-flow adverse selection: widen if aggressive flow detected
        trade_flow = self._trade_flow_signal(obs)
        if abs(trade_flow) > 0.5:
            half_spread *= 1.0 + 0.5 * abs(trade_flow)

        # Terminal unwind zone: skew quotes to flatten inventory
        unwind_mult = 1.0
        if progress >= self.UNWIND_START_FRAC:
            # Tighten on the unwind side, widen on the other
            unwind_urgency = (progress - self.UNWIND_START_FRAC) / (self.TERMINAL_FRAC - self.UNWIND_START_FRAC)
            unwind_urgency = min(unwind_urgency, 1.0)
            unwind_mult = 1.0 + 2.0 * unwind_urgency  # overall wider to be safe

        # ── ORDER SIZING ──
        clip = max(1, int(self.BASE_CLIP_FRAC * max_pos))

        # Available room on each side
        bid_room = max(0, int(max_pos - pos))     # how much more we can buy
        ask_room = max(0, int(max_pos + pos))      # how much more we can sell

        # ── GENERATE LAYERED QUOTES ──
        for layer in range(self.N_LAYERS):
            layer_offset = half_spread * (1.0 + layer * self.LAYER_STEP_MULT)
            layer_clip = clip if layer == 0 else int(clip * self.OUTER_CLIP_MULT)

            # ── BID (buy) side ──
            bid_price = fair - layer_offset
            bid_qty = min(layer_clip, bid_room)

            # During unwind, skew sizing
            if progress >= self.UNWIND_START_FRAC and pos > 0:
                # We're long and unwinding — reduce new buys
                bid_qty = max(1, int(bid_qty * 0.3))

            if bid_qty > 0 and bid_price > 0:
                # Round to tick
                bid_price = round(bid_price / tick_size) * tick_size
                if bid_price > 0:
                    orders.append(OrderRequest(
                        side=Side.BID,
                        order_type=OrderType.LIMIT,
                        quantity=bid_qty,
                        commodity=commodity,
                        price=bid_price,
                    ))
                    bid_room -= bid_qty

            # ── ASK (sell) side ──
            # Compensate for seller tax: shift ask up by tax amount
            ask_price = fair + layer_offset + (seller_tax * mid)
            ask_qty = min(layer_clip, ask_room)

            # During unwind, skew sizing
            if progress >= self.UNWIND_START_FRAC and pos < 0:
                # We're short and unwinding — reduce new sells
                ask_qty = max(1, int(ask_qty * 0.3))

            if ask_qty > 0 and ask_price > 0:
                # Round to tick
                ask_price = round(ask_price / tick_size) * tick_size
                if ask_price > 0:
                    orders.append(OrderRequest(
                        side=Side.ASK,
                        order_type=OrderType.LIMIT,
                        quantity=ask_qty,
                        commodity=commodity,
                        price=ask_price,
                    ))
                    ask_room -= ask_qty

        return orders
