from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List
import math


class AdvancedMMStrategyV5(Strategy):
    """
    Adaptive Market-Maker V5 — Anti-Spoofing & Fair Value Anchoring.

    V5 protects against "wide-strike" market manipulation (where counterparties
    sweep or spoof the order book to force your fair-price far away from true
    value, thereby stealing edge).

    NEW DEFENSES:
      1. Microprice Anchoring: Replaces naive `(bid+ask)/2` with a volume-depth
         weighted microprice, making it much harder to spoof the midprice with
         small 1-lot volume at extreme distances.
      2. Volatility Price-Clamp: The strategy remembers the fair price from the
         previous tick. Even if the book jumps massively, we clamp the new fair
         price so it cannot move more than 5 standard deviations (5 * vol) per
         tick, completely ignoring fake spoof jumps.
      3. Trade VWAP Pull: If actual trades occur, the anchor is pulled toward
         the real Trade VWAP, meaning we only respect large price gaps if real
         money traded there.
      4. Hollow Book Refusal: If the raw spread is artificially manipulated to
         be > 15x normal volatility, we pull quotes entirely.
    """

    VOL_EMA_ALPHA = 0.05
    VOL_FLOOR = 1e-6

    # ── SPREAD ──
    SPREAD_VOL_MULT = 2.2
    SPREAD_MIN_BPS = 0.0008
    SELLER_TAX = 0.005

    # ── SIZING ──
    N_LAYERS = 2
    LAYER_STEP = 0.6
    LAYER_SIZE_GROWTH = 1.5
    BASE_CLIP_FRAC = 0.05
    MIN_CLIP = 3

    # ── RISK LIMITS ──
    HARD_STOP_FRAC = 0.60
    SOFT_STOP_FRAC = 0.35
    INV_RISK_GAMMA = 0.0025

    # ── MANIPULATION & TOXICITY SHIELDS ──
    FLOW_EMA_ALPHA = 0.15
    TOXIC_THRESH = 0.75
    MAX_PRICE_JUMP_STDEVS = 5.0   # Max allowed jump per tick in σ
    HOLLOW_SPREAD_MULT = 15.0     # Max allowed spread in σ before pausing

    # ── NEWS & TERMINAL ──
    NEWS_SKEW_MULT = 0.002
    NEWS_WIDE_THRESH = 4
    NEWS_PULL_THRESH = 7
    UNWIND_START_FRAC = 0.88
    TERMINAL_FRAC = 0.98

    def __init__(self):
        self._anchor_price: Dict[str, float] = {}   # Last accepted clean fair price
        self._vol: Dict[str, float] = {}
        self._trade_flow: Dict[str, float] = {}
        self._tick_count = 0
        self._total_ticks = 5100
        self._tick_sizes: Dict[str, float] = {}

    def _update_vol(self, commodity, mid):
        prev = self._anchor_price.get(commodity)
        
        if prev is None or prev <= 0 or mid <= 0:
            return self._vol.get(commodity, self.VOL_FLOOR)

        try:
            log_ret = math.log(mid / prev)
        except:
            return self._vol.get(commodity, self.VOL_FLOOR)

        ret_sq = log_ret * log_ret
        a = self.VOL_EMA_ALPHA
        self._vol[commodity] = a * ret_sq + (1 - a) * self._vol.get(commodity, self.VOL_FLOOR**2)
        return math.sqrt(max(self._vol[commodity], self.VOL_FLOOR**2))

    def _infer_tick_size(self, commodity, obs):
        if commodity in self._tick_sizes:
            return self._tick_sizes[commodity]

        gaps = []
        try:
            depths = []
            if obs.bid_depth: depths.extend(obs.bid_depth)
            if obs.ask_depth: depths.extend(obs.ask_depth)

            prices = []
            for lvl in depths:
                try: prices.append(lvl[0])
                except:
                    try: prices.append(lvl.price)
                    except: pass
            
            prices = sorted(set(prices))
            for i in range(1, len(prices)):
                if abs(prices[i] - prices[i - 1]) > 1e-12:
                    gaps.append(abs(prices[i] - prices[i - 1]))
        except: pass

        if gaps:
            tick = min(gaps)
        elif obs.midprice and obs.midprice > 0:
            tick = obs.midprice * 0.0001
        else:
            tick = 0.01

        self._tick_sizes[commodity] = tick
        return tick

    def _get_trade_vwap_and_flow(self, commodity, obs):
        """Returns (vwap, toxicity_ema). VWAP is None if no trades."""
        buy_v = 0.0
        sell_v = 0.0
        trade_value_sum = 0.0
        trade_vol_sum = 0.0

        try:
            trades = obs.last_trades
            if not trades:
                return None, self._trade_flow.get(commodity, 0.5)

            for t in trades:
                try: q = abs(t['quantity'])
                except:
                    try: q = abs(t.quantity)
                    except: q = 0

                try: p = float(t['price'])
                except:
                    try: p = float(t.price)
                    except: p = 0.0

                try: s = str(t['side']).upper()
                except:
                    try: s = str(t.side).upper()
                    except: s = ''
                
                if 'BID' in s or 'BUY' in s: buy_v += q
                if 'ASK' in s or 'SELL' in s: sell_v += q

                if q > 0 and p > 0:
                    trade_value_sum += p * q
                    trade_vol_sum += q

            total_flow = buy_v + sell_v
            if total_flow > 0:
                current_flow = buy_v / total_flow
                a = self.FLOW_EMA_ALPHA
                prev = self._trade_flow.get(commodity, 0.5)
                self._trade_flow[commodity] = a * current_flow + (1 - a) * prev

            vwap = trade_value_sum / trade_vol_sum if trade_vol_sum > 0 else None
            return vwap, self._trade_flow.get(commodity, 0.5)

        except:
            return None, self._trade_flow.get(commodity, 0.5)

    def _get_microprice(self, obs):
        """Depth-weighted midprice to reject 1-lot spoofing"""
        bq = 0.0
        try:
            if obs.bid_depth:
                for l in obs.bid_depth:
                    try: bq += abs(l[1])
                    except:
                        try: bq += abs(l.quantity)
                        except: pass
        except: pass

        aq = 0.0
        try:
            if obs.ask_depth:
                for l in obs.ask_depth:
                    try: aq += abs(l[1])
                    except:
                        try: aq += abs(l.quantity)
                        except: pass
        except: pass

        b_px = obs.best_bid
        a_px = obs.best_ask

        # If we have both sides and volume, do weighted microprice
        # Microprice = (Bid_px * Ask_vol + Ask_px * Bid_vol) / (Bid_vol + Ask_vol)
        if b_px is not None and a_px is not None and (bq + aq) > 1e-9:
            return (b_px * aq + a_px * bq) / (bq + aq), bq, aq
        
        # Fallback
        if b_px is not None and a_px is not None:
            return (b_px + a_px) / 2.0, bq, aq
        elif b_px is not None:
            return b_px, bq, aq
        elif a_px is not None:
            return a_px, bq, aq
        return None, 0.0, 0.0

    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        self._tick_count += 1
        orders: List[OrderRequest] = []
        orders.append(OrderRequest.cancel_all_orders())

        for c, obs in observations.items():
            try:
                orders.extend(self._quote_commodity(c, obs))
            except:
                pass

        return orders

    def _quote_commodity(self, commodity, obs):
        orders = []

        try: max_pos = float(obs.max_position)
        except: max_pos = 500.0

        try: stax = float(obs.seller_tax_rate)
        except: stax = 0.005

        try: pos = float(obs.position)
        except: pos = 0.0

        # ── ANTI-SPOOFING FAIR PRICE CALCULATION ──
        raw_mid = obs.midprice
        micro, bq, aq = self._get_microprice(obs)
        trade_vwap, toxicity = self._get_trade_vwap_and_flow(commodity, obs)

        # Baseline value target for this tick
        if trade_vwap is not None:
            target_px = trade_vwap
        elif micro is not None:
            target_px = micro
        elif raw_mid is not None and raw_mid > 0:
            target_px = raw_mid
        else:
            return []

        if target_px <= 0:
            return []

        # Initialize anchor if missing
        if commodity not in self._anchor_price or self._anchor_price[commodity] <= 0:
            self._anchor_price[commodity] = target_px

        anchor = self._anchor_price[commodity]
        vol = self._update_vol(commodity, target_px)
        
        # Clamp massive single-tick jumps (protects against sweeping/spoof gap moves)
        max_jump = self.MAX_PRICE_JUMP_STDEVS * vol * anchor
        safe_jump_px = min(max(target_px, anchor - max_jump), anchor + max_jump)
        self._anchor_price[commodity] = safe_jump_px  # Save for next tick
        
        mid = safe_jump_px  # This is our iron-clad, spoof-resistant mid
        tick = self._infer_tick_size(commodity, obs)
        prog = min(self._tick_count / max(self._total_ticks, 1), 1.0)
        abs_pos = abs(pos)
        pos_frac = abs_pos / max_pos if max_pos > 0 else 0

        # ── HOLLOW BOOK PROTECTION ──
        if obs.best_bid is not None and obs.best_ask is not None:
            spread = obs.best_ask - obs.best_bid
            if spread > self.HOLLOW_SPREAD_MULT * vol * mid:
                # Spread is completely disjointed / hollowed out
                # Either refuse to quote or widen aggressively. Let's just refuse.
                if prog < self.TERMINAL_FRAC:  # Only honor if we don't MUST unwind
                    return []

        # ── TERMINAL LIQUIDATION ──
        if prog >= self.TERMINAL_FRAC and abs_pos > 0:
            qty = max(1, int(abs_pos * 0.3))
            if pos > 0 and obs.best_bid is not None:
                return [OrderRequest(side=Side.ASK, order_type=OrderType.MARKET, quantity=qty, commodity=commodity)]
            if pos < 0 and obs.best_ask is not None:
                return [OrderRequest(side=Side.BID, order_type=OrderType.MARKET, quantity=qty, commodity=commodity)]
            return []

        # ── NEWS EMERGENCY ──
        try: nval = obs.news[commodity] if obs.news else 0
        except: nval = 0
        abs_news = abs(nval)

        if abs_news >= self.NEWS_PULL_THRESH:
            if nval > 0 and pos < 0 and obs.best_ask is not None:
                return [OrderRequest(side=Side.BID, order_type=OrderType.MARKET, quantity=max(1, int(abs_pos * 0.5)), commodity=commodity)]
            if nval < 0 and pos > 0 and obs.best_bid is not None:
                return [OrderRequest(side=Side.ASK, order_type=OrderType.MARKET, quantity=max(1, int(abs_pos * 0.5)), commodity=commodity)]
            return []

        # ── FAIR PRICE ADJUSTMENTS ──
        fair = mid
        fair -= self.INV_RISK_GAMMA * pos * (vol ** 2) * mid    # Avellaneda skew
        fair += nval * self.NEWS_SKEW_MULT * mid                # News
        imbal = (bq - aq) / (bq + aq) if (bq + aq) > 1e-9 else 0.0
        fair += imbal * 0.15 * vol * mid                        # Order book lean

        # ── BASE SPREAD W/ CONTINUOUS INVENTORY PENALTY ──
        base_hs = max(self.SPREAD_VOL_MULT * vol * mid, self.SPREAD_MIN_BPS * mid, tick)
        inv_widen = 1.0 + 3.0 * (pos_frac ** 2)  
        half_spread = base_hs * inv_widen
        
        if abs_news >= self.NEWS_WIDE_THRESH:
            half_spread *= 1.0 + 0.3 * (abs_news - self.NEWS_WIDE_THRESH + 1)

        # ── TOXICITY REGIMES ──
        bid_toxic = toxicity < (1.0 - self.TOXIC_THRESH)
        ask_toxic = toxicity > self.TOXIC_THRESH

        # ── INVENTORY CAP LOGIC (HARD STOPS) ──
        is_long = pos > 0
        allow_bid = True
        allow_ask = True
        bid_clip_mult = 1.0
        ask_clip_mult = 1.0
        bid_spread_mult = 1.0
        ask_spread_mult = 1.0

        if pos_frac >= self.HARD_STOP_FRAC:
            if is_long: allow_bid = False
            else: allow_ask = False
            if is_long: ask_clip_mult = 3.0; ask_spread_mult = 0.3
            else: bid_clip_mult = 3.0; bid_spread_mult = 0.3
            
        elif pos_frac >= self.SOFT_STOP_FRAC:
            if is_long:
                bid_clip_mult = 0.2
                bid_spread_mult = 3.0
                ask_clip_mult = 2.0
                ask_spread_mult = 0.7
            else:
                ask_clip_mult = 0.2
                ask_spread_mult = 3.0
                bid_clip_mult = 2.0
                bid_spread_mult = 0.7

        if prog >= self.UNWIND_START_FRAC:
            urgency = min((prog - self.UNWIND_START_FRAC) / (self.TERMINAL_FRAC - self.UNWIND_START_FRAC), 1.0)
            if is_long: 
                allow_bid = False
                ask_clip_mult *= (1.0 + 2.0 * urgency)
                ask_spread_mult *= max(0.2, 1.0 - 0.8 * urgency)
            elif pos < 0: 
                allow_ask = False
                bid_clip_mult *= (1.0 + 2.0 * urgency)
                bid_spread_mult *= max(0.2, 1.0 - 0.8 * urgency)

        if bid_toxic: allow_bid = False
        if ask_toxic: allow_ask = False

        # ── GENERATE QUOTES ──
        base_clip = max(self.MIN_CLIP, int(self.BASE_CLIP_FRAC * max_pos))
        bid_room = max(0, int(max_pos - pos))
        ask_room = max(0, int(max_pos + pos))

        for layer in range(self.N_LAYERS):
            l_dist = 1.0 + layer * self.LAYER_STEP
            l_size_mult = 1.0 + layer * (self.LAYER_SIZE_GROWTH - 1.0)

            if allow_bid and bid_clip_mult > 0 and bid_room > 0:
                qty = min(bid_room, int(base_clip * l_size_mult * bid_clip_mult))
                if qty >= self.MIN_CLIP:
                    px = fair - (half_spread * bid_spread_mult * l_dist)
                    px = round(px / tick) * tick
                    if px > 0:
                        orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=qty, commodity=commodity, price=px))
                        bid_room -= qty

            if allow_ask and ask_clip_mult > 0 and ask_room > 0:
                qty = min(ask_room, int(base_clip * l_size_mult * ask_clip_mult))
                if qty >= self.MIN_CLIP:
                    px = fair + (half_spread * ask_spread_mult * l_dist) + (stax * mid)
                    px = round(px / tick) * tick
                    if px > 0:
                        orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=qty, commodity=commodity, price=px))
                        ask_room -= qty

        return orders
