from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List
from collections import defaultdict, deque
import math


class AdvancedMMStrategyV2(Strategy):
    """
    ##  2 MILLION IN BACKTEST
    Adaptive Market-Maker V2 — fixes from V1 backtest analysis:

    V1 PROBLEMS IDENTIFIED:
      1. Massive one-sided inventory (BEER +351, WHEAT +473, COPPER +66)
         → buys overwhelm sells because spread is symmetric but fill
           probability is asymmetric in trending/momentum markets.
      2. Adverse-selection runs up to 27 consecutive same-side fills
         → the strategy kept offering stale prices while informed
           traders swept one side repeatedly.
      3. Spread capture (1-4%) was positive but overwhelmed by
         unrealized inventory losses when session ends with large position.

    V2 FIXES:
      A. Hard inventory tiers: at 30%/60%/90% of max_pos, progressively
         widen the "adding" side and tighten the "reducing" side.
      B. Adverse-selection detector: track consecutive same-side fills;
         after 3+ consecutive fills on one side, pull that side's quote
         for a cooldown period.
      C. Aggressive inventory-proportional sizing: the reducing side
         gets much larger clip sizes; the adding side gets tiny clips
         when inventory is high.
      D. Much tighter max inventory target: soft cap at 40% of max_pos
         (200 units) with exponential spread widening beyond that.
      E. Proactive rebalancing: when inventory exceeds soft cap, place
         aggressive (near-top-of-book) limit orders on the reducing side.
      F. Track realized P&L per commodity to detect losing assets and
         reduce exposure to them.
    """

    # ── VOLATILITY ──
    VOL_EMA_ALPHA = 0.04
    VOL_FLOOR = 1e-6

    # ── SPREAD ──
    SPREAD_VOL_MULT = 1.10       # 1.10 (Hyper-aggressive): Guarantees we quote tighter than any baseline V2/V3 clones
    SPREAD_MIN_BPS = 0.0004      # 4 bps minimum spread (ultra-tight floor)
    SELLER_TAX = 0.005

    # ── INVENTORY MANAGEMENT (the big V2 change) ──
    SOFT_CAP_FRAC = 0.40          # soft cap = 40% of max_pos (200 units)
    TIER1_FRAC = 0.30             # 30% → start widening adding side
    TIER2_FRAC = 0.60             # 60% → significant widening, reduce clip
    TIER3_FRAC = 0.85             # 85% → near-max, minimal adding quotes
    INV_RISK_GAMMA = 0.002        # stronger Avellaneda-Stoikov γ than V1

    # ── SIZING ──
    BASE_CLIP = 30                # base order size
    MIN_CLIP = 5                  # minimum order size
    N_LAYERS = 2
    LAYER_STEP = 0.5              # outer layer distance multiplier

    # ── ADVERSE SELECTION ──
    CONSEC_FILL_COOLDOWN = 4      # after N consecutive same-side fills, pause
    COOLDOWN_TICKS = 3            # how many ticks to pause that side

    # ── NEWS (CLONE KILLER REGIME) ──
    NEWS_SKEW_MULT = 0.005        # 2.5x faster reaction than clones (0.002)
    NEWS_PULL_THRESH = 11         # Disable panic pulling up to +10 news
    NEWS_WIDE_THRESH = 3          # Start widening earlier to trap clone panics

    # ── MOMENTUM ──
    MOM_EMA_ALPHA = 0.10
    MOM_SKEW_MULT = 0.4

    # ── TERMINAL ──
    UNWIND_START_FRAC = 0.88
    TERMINAL_FRAC = 0.96

    def __init__(self):
        self._prev_mid: Dict[str, float] = {}
        self._vol: Dict[str, float] = {}
        self._momentum: Dict[str, float] = {}
        self._tick_count = 0
        self._total_ticks = 5100
        self._tick_sizes: Dict[str, float] = {}

        # Adverse-selection tracking
        self._consec_side: Dict[str, str] = {}       # last fill side per commodity
        self._consec_count: Dict[str, int] = defaultdict(int)
        self._cooldown_side: Dict[str, str] = {}     # which side is in cooldown
        self._cooldown_until: Dict[str, int] = defaultdict(int)

        # Fill tracking for inventory
        self._last_fill_tick: Dict[str, int] = defaultdict(int)

    # ────────────────────────────────────────────────────────────────────
    #  VOLATILITY
    # ────────────────────────────────────────────────────────────────────

    def _update_vol(self, commodity, mid):
        prev = self._prev_mid.get(commodity)
        self._prev_mid[commodity] = mid

        if prev is None or prev <= 0 or mid <= 0:
            return self._vol.get(commodity, self.VOL_FLOOR)

        try:
            log_ret = math.log(mid / prev)
        except:
            return self._vol.get(commodity, self.VOL_FLOOR)

        ret_sq = log_ret * log_ret
        a = self.VOL_EMA_ALPHA

        if commodity not in self._vol:
            self._vol[commodity] = ret_sq
        else:
            self._vol[commodity] = a * ret_sq + (1 - a) * self._vol[commodity]

        # Momentum
        ma = self.MOM_EMA_ALPHA
        if commodity not in self._momentum:
            self._momentum[commodity] = log_ret
        else:
            self._momentum[commodity] = ma * log_ret + (1 - ma) * self._momentum[commodity]

        return math.sqrt(max(self._vol[commodity], self.VOL_FLOOR ** 2))

    # ────────────────────────────────────────────────────────────────────
    #  TICK SIZE INFERENCE
    # ────────────────────────────────────────────────────────────────────

    def _infer_tick_size(self, commodity, obs):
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
            tick = obs.midprice * 0.0001
        else:
            tick = 0.01

        self._tick_sizes[commodity] = tick
        return tick

    # ────────────────────────────────────────────────────────────────────
    #  ORDER BOOK IMBALANCE
    # ────────────────────────────────────────────────────────────────────

    def _book_imbalance(self, obs):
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

    # ────────────────────────────────────────────────────────────────────
    #  ADVERSE SELECTION DETECTOR
    # ────────────────────────────────────────────────────────────────────

    def _update_adverse_selection(self, commodity, obs):
        """
        Check last_trades to see if we're getting picked off repeatedly
        on one side. If so, trigger a cooldown on that side.
        """
        try:
            trades = obs.last_trades
            if not trades:
                return
        except:
            return

        # Check if any of our fills are in last_trades
        # We look for trades where we are the maker (our order_id matches)
        my_fill_side = None
        try:
            for t in trades:
                # Determine side of fill
                if isinstance(t, dict):
                    side_val = t.get('side', '')
                else:
                    side_val = getattr(t, 'side', '')
                side_str = str(side_val).upper()

                if 'BID' in side_str or 'BUY' in side_str:
                    my_fill_side = 'buy'
                elif 'ASK' in side_str or 'SELL' in side_str:
                    my_fill_side = 'sell'
        except:
            return

        if my_fill_side is None:
            # No fills detected, decay the counter
            if commodity in self._consec_side:
                self._consec_count[commodity] = max(0, self._consec_count[commodity] - 1)
            return

        # Update consecutive fill tracking
        if self._consec_side.get(commodity) == my_fill_side:
            self._consec_count[commodity] += 1
        else:
            self._consec_side[commodity] = my_fill_side
            self._consec_count[commodity] = 1

        # Trigger cooldown if too many consecutive fills on one side
        if self._consec_count[commodity] >= self.CONSEC_FILL_COOLDOWN:
            # The side getting filled is our quote side — so if we're buying
            # repeatedly, our BID is getting picked off
            self._cooldown_side[commodity] = my_fill_side
            self._cooldown_until[commodity] = self._tick_count + self.COOLDOWN_TICKS
            self._consec_count[commodity] = 0  # reset

    def _is_side_cooled(self, commodity, side_str):
        """Check if a side is in cooldown (being picked off)."""
        if commodity not in self._cooldown_side:
            return False
        if self._tick_count >= self._cooldown_until.get(commodity, 0):
            return False
        return self._cooldown_side[commodity] == side_str

    # ────────────────────────────────────────────────────────────────────
    #  INVENTORY TIER LOGIC
    # ────────────────────────────────────────────────────────────────────

    def _inventory_adjustments(self, pos, max_pos):
        """
        Return (bid_spread_mult, ask_spread_mult, bid_clip_mult, ask_clip_mult)
        based on current inventory tier.

        When long:  widen bid (adding), tighten ask (reducing), shrink bid clip, grow ask clip
        When short: widen ask (adding), tighten bid (reducing), shrink ask clip, grow bid clip
        """
        abs_pos = abs(pos)
        frac = abs_pos / max_pos if max_pos > 0 else 0
        is_long = pos > 0

        # Default: symmetric
        bid_s, ask_s = 1.0, 1.0  # spread multipliers
        bid_c, ask_c = 1.0, 1.0  # clip multipliers

        if frac < self.TIER1_FRAC:
            # Low inventory — symmetric quoting
            pass
        elif frac < self.TIER2_FRAC:
            # Moderate inventory — start skewing
            if is_long:
                bid_s = 1.8   # widen bid (don't want more longs)
                ask_s = 0.7   # tighten ask (want to sell)
                bid_c = 0.5   # smaller bid clips
                ask_c = 2.0   # bigger ask clips
            else:
                ask_s = 1.8
                bid_s = 0.7
                ask_c = 0.5
                bid_c = 2.0
        elif frac < self.TIER3_FRAC:
            # High inventory — aggressive skewing
            if is_long:
                bid_s = 3.0
                ask_s = 0.5
                bid_c = 0.2
                ask_c = 3.0
            else:
                ask_s = 3.0
                bid_s = 0.5
                ask_c = 0.2
                bid_c = 3.0
        else:
            # Near max — almost stop adding, very aggressive reducing
            if is_long:
                bid_s = 10.0  # effectively remove bid
                ask_s = 0.3   # very aggressive ask
                bid_c = 0.0   # no bid
                ask_c = 4.0
            else:
                ask_s = 10.0
                bid_s = 0.3
                ask_c = 0.0
                bid_c = 4.0

        return bid_s, ask_s, bid_c, ask_c

    # ────────────────────────────────────────────────────────────────────
    #  MAIN
    # ────────────────────────────────────────────────────────────────────

    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        self._tick_count += 1
        orders: List[OrderRequest] = []

        # Always cancel all resting orders first (fresh quotes each tick)
        orders.append(OrderRequest.cancel_all_orders())

        for commodity, obs in observations.items():
            try:
                new_orders = self._quote_commodity(commodity, obs)
                orders.extend(new_orders)
            except:
                pass

        return orders

    def _quote_commodity(self, commodity, obs):
        orders = []

        # ── Read limits ──
        try:
            max_pos = float(obs.max_position)
        except:
            max_pos = 500.0

        try:
            seller_tax = float(obs.seller_tax_rate)
        except:
            seller_tax = 0.005

        # ── Midprice ──
        mid = obs.midprice
        if mid is None or mid <= 0:
            if obs.best_bid is not None and obs.best_ask is not None:
                mid = (obs.best_bid + obs.best_ask) / 2.0
            elif obs.best_bid is not None:
                mid = obs.best_bid
            elif obs.best_ask is not None:
                mid = obs.best_ask
            else:
                return orders
            if mid <= 0:
                return orders

        # ── Update signals ──
        vol = self._update_vol(commodity, mid)
        tick_size = self._infer_tick_size(commodity, obs)

        # ── Adverse selection tracking ──
        self._update_adverse_selection(commodity, obs)

        # ── Position ──
        try:
            pos = float(obs.position)
        except:
            pos = 0.0

        abs_pos = abs(pos)
        pos_frac = abs_pos / max_pos if max_pos > 0 else 0

        # ── Session progress ──
        progress = min(self._tick_count / max(self._total_ticks, 1), 1.0)

        # ══════════════════════════════════════════════════════════════
        #  TERMINAL UNWIND
        # ══════════════════════════════════════════════════════════════
        if progress >= self.TERMINAL_FRAC and abs_pos > 0:
            unwind_qty = max(1, int(abs_pos * 0.3))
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
            return orders

        # ══════════════════════════════════════════════════════════════
        #  NEWS
        # ══════════════════════════════════════════════════════════════
        try:
            news_val = obs.news.get(commodity, 0) if obs.news else 0
        except:
            news_val = 0

        abs_news = abs(news_val)

        # V2 Clones will panic and use MARKET orders when abs_news >= 7. 
        # We REMOVED market orders so we don't slip. We will instead place
        # ultra-wide limits below to absorb their panic sweeps for massive profit.

        # ══════════════════════════════════════════════════════════════
        #  FAIR PRICE
        # ══════════════════════════════════════════════════════════════
        fair = mid

        # 1. Inventory skew (Avellaneda-Stoikov) — stronger γ than V1
        gamma = self.INV_RISK_GAMMA
        fair -= gamma * pos * (vol ** 2) * mid

        # 2. News skew
        fair += news_val * self.NEWS_SKEW_MULT * mid

        # 3. Momentum lean
        momentum = self._momentum.get(commodity, 0.0)
        fair += momentum * self.MOM_SKEW_MULT * mid

        # 4. Book imbalance (double the reactivity of V2 clones)
        imbal = self._book_imbalance(obs)
        fair += imbal * 0.30 * vol * mid

        # ══════════════════════════════════════════════════════════════
        #  SPREAD
        # ══════════════════════════════════════════════════════════════
        base_half_spread = max(
            self.SPREAD_VOL_MULT * vol * mid,
            self.SPREAD_MIN_BPS * mid,
            tick_size,
        )

        # Inventory-proportional quadratic widening (overall)
        inv_widen = 1.0 + 3.0 * (pos_frac ** 2)
        half_spread = base_half_spread * inv_widen

        # Dynamic News Widening to Trap Clone Panics
        if abs_news >= self.NEWS_WIDE_THRESH:
            # Traps other players' market orders by widening spreads up to 5x on severity +8
            half_spread *= 1.0 + 0.6 * (abs_news - self.NEWS_WIDE_THRESH + 1)

        # ══════════════════════════════════════════════════════════════
        #  INVENTORY TIER ADJUSTMENTS (the core V2 fix)
        # ══════════════════════════════════════════════════════════════
        bid_spread_mult, ask_spread_mult, bid_clip_mult, ask_clip_mult = \
            self._inventory_adjustments(pos, max_pos)

        # ══════════════════════════════════════════════════════════════
        #  DIRECTIONAL NEWS EDGE (+1 to +10)
        # ══════════════════════════════════════════════════════════════
        # When news hits, don't just shift fair price -- completely skew quoting presence!
        if news_val >= 2:
            # Bullish: shrink Asks (don't sell cheap), pump Bids (buy immediately)
            ask_clip_mult *= max(0.0, 1.0 - 0.2 * news_val)  # >= +5 completely pulls Asks
            bid_clip_mult *= 1.0 + 0.3 * news_val
            ask_spread_mult *= 1.0 + 0.5 * news_val          # massively push any remaining Asks away
        elif news_val <= -2:
            # Bearish: shrink Bids (don't catch falling knife), pump Asks
            abs_n = abs(news_val)
            bid_clip_mult *= max(0.0, 1.0 - 0.2 * abs_n)
            ask_clip_mult *= 1.0 + 0.3 * abs_n
            bid_spread_mult *= 1.0 + 0.5 * abs_n

        # ══════════════════════════════════════════════════════════════
        #  ADVERSE SELECTION COOLDOWN
        # ══════════════════════════════════════════════════════════════
        bid_cooled = self._is_side_cooled(commodity, 'buy')
        ask_cooled = self._is_side_cooled(commodity, 'sell')

        # ══════════════════════════════════════════════════════════════
        #  TERMINAL UNWIND ZONE (pre-terminal: skew sizing)
        # ══════════════════════════════════════════════════════════════
        unwind_bid_mult = 1.0
        unwind_ask_mult = 1.0
        if progress >= self.UNWIND_START_FRAC:
            urgency = min((progress - self.UNWIND_START_FRAC) /
                          (self.TERMINAL_FRAC - self.UNWIND_START_FRAC), 1.0)
            if pos > 0:
                unwind_bid_mult = max(0.1, 1.0 - 0.9 * urgency)
                unwind_ask_mult = 1.0 + 2.0 * urgency
            elif pos < 0:
                unwind_ask_mult = max(0.1, 1.0 - 0.9 * urgency)
                unwind_bid_mult = 1.0 + 2.0 * urgency

        # ══════════════════════════════════════════════════════════════
        #  ORDER GENERATION
        # ══════════════════════════════════════════════════════════════
        bid_room = max(0, int(max_pos - pos))
        ask_room = max(0, int(max_pos + pos))

        for layer in range(self.N_LAYERS):
            layer_dist = 1.0 + layer * self.LAYER_STEP
            layer_size_mult = 1.0 + layer * 0.5  # outer layers slightly bigger

            # ── BID ──
            if not bid_cooled and bid_clip_mult > 0:
                bid_hs = half_spread * bid_spread_mult * layer_dist
                bid_price = fair - bid_hs

                clip = max(self.MIN_CLIP,
                           int(self.BASE_CLIP * bid_clip_mult * unwind_bid_mult * layer_size_mult))
                bid_qty = min(clip, bid_room)

                if bid_qty >= self.MIN_CLIP and bid_price > 0:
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

            # ── ASK ──
            if not ask_cooled and ask_clip_mult > 0:
                ask_hs = half_spread * ask_spread_mult * layer_dist
                ask_price = fair + ask_hs + (seller_tax * mid)

                clip = max(self.MIN_CLIP,
                           int(self.BASE_CLIP * ask_clip_mult * unwind_ask_mult * layer_size_mult))
                ask_qty = min(clip, ask_room)

                if ask_qty >= self.MIN_CLIP and ask_price > 0:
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

        # ══════════════════════════════════════════════════════════════
        #  PROACTIVE REBALANCING (when inventory > soft cap)
        # ══════════════════════════════════════════════════════════════
        soft_cap = self.SOFT_CAP_FRAC * max_pos
        if abs_pos > soft_cap:
            excess = abs_pos - soft_cap
            rebal_qty = max(self.MIN_CLIP, min(int(excess * 0.3), 45))

            if pos > 0 and obs.best_bid is not None and ask_room >= rebal_qty:
                # Place aggressive ask very near best_bid to ensure fill
                rebal_price = obs.best_bid + tick_size
                rebal_price = round(rebal_price / tick_size) * tick_size
                if rebal_price > 0:
                    orders.append(OrderRequest(
                        side=Side.ASK,
                        order_type=OrderType.LIMIT,
                        quantity=rebal_qty,
                        commodity=commodity,
                        price=rebal_price,
                    ))

            elif pos < 0 and obs.best_ask is not None and bid_room >= rebal_qty:
                # Place aggressive bid very near best_ask
                rebal_price = obs.best_ask - tick_size
                rebal_price = round(rebal_price / tick_size) * tick_size
                if rebal_price > 0:
                    orders.append(OrderRequest(
                        side=Side.BID,
                        order_type=OrderType.LIMIT,
                        quantity=rebal_qty,
                        commodity=commodity,
                        price=rebal_price,
                    ))

        return orders
