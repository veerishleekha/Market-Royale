from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List
import math


class AdvancedMMStrategyV4(Strategy):
    """
    Adaptive Market-Maker V4 — The "Best of Both Worlds" hybrid.

    V4 merges V2's continuous spread capture with V3's strict risk limits:
      1. Continuous Quadratic Spread Widening: Spreads dynamically widen
         with EVERY unit of inventory taken on, naturally deterring adverse
         sweeps while constantly capturing premium edge in calm markets.
      2. Hard Inventory Stops: At 60% capacity, adding-side clips drop
         to exactly 0, providing an absolute ceiling to exposure.
      3. Trade Flow Toxicity Guard: Proactively pulls quotes when >75%
         of the market volume is aggressively sweeping against that side.
      4. Healthy Layer Sizing: Restores healthy inner-clip sizes so we
         can generate solid P&L when the spread is safe to earn.
    """

    VOL_EMA_ALPHA = 0.05
    VOL_FLOOR = 1e-6

    # ── SPREAD ──
    SPREAD_VOL_MULT = 2.2         # solid base multiplier
    SPREAD_MIN_BPS = 0.0008       # min 8 bps
    SELLER_TAX = 0.005

    # ── SIZING ──
    N_LAYERS = 2
    LAYER_STEP = 0.6              # Outer layer distance mult
    LAYER_SIZE_GROWTH = 1.5       # Outer layer size mult
    BASE_CLIP_FRAC = 0.05         # 5% of max pos (~25 for max=500)
    MIN_CLIP = 3

    # ── RISK LIMITS ──
    HARD_STOP_FRAC = 0.60         # >60% inventory → absolute zero quotes on adding side
    SOFT_STOP_FRAC = 0.35         # >35% inventory → heavily penalize adding side
    INV_RISK_GAMMA = 0.0025       # Avellaneda skew

    # ── TOXICITY SHIELD ──
    FLOW_EMA_ALPHA = 0.15         # fast tracking of trade imbalance
    TOXIC_THRESH = 0.75           # if EMA of trade flow is > 75% one way, pull opposite quote

    # ── NEWS & TERMINAL ──
    NEWS_SKEW_MULT = 0.002
    NEWS_WIDE_THRESH = 4
    NEWS_PULL_THRESH = 7
    UNWIND_START_FRAC = 0.88
    TERMINAL_FRAC = 0.98

    def __init__(self):
        self._prev_mid: Dict[str, float] = {}
        self._vol: Dict[str, float] = {}
        self._trade_flow: Dict[str, float] = {}
        self._tick_count = 0
        self._total_ticks = 5100
        self._tick_sizes: Dict[str, float] = {}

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

    def _update_toxicity(self, commodity, obs):
        try:
            trades = obs.last_trades
            if not trades:
                return self._trade_flow.get(commodity, 0.5)

            buy_v = 0.0
            sell_v = 0.0

            for t in trades:
                try: q = abs(t['quantity'])
                except:
                    try: q = abs(t.quantity)
                    except: q = 0

                try: s = str(t['side']).upper()
                except:
                    try: s = str(t.side).upper()
                    except: s = ''
                
                if 'BID' in s or 'BUY' in s: buy_v += q
                if 'ASK' in s or 'SELL' in s: sell_v += q

            total = buy_v + sell_v
            if total > 0:
                current_flow = buy_v / total
                a = self.FLOW_EMA_ALPHA
                prev = self._trade_flow.get(commodity, 0.5)
                self._trade_flow[commodity] = a * current_flow + (1 - a) * prev
        except:
            pass

        return self._trade_flow.get(commodity, 0.5)

    def _book_imbalance(self, obs):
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
        
        total = bq + aq
        if total < 1e-9: return 0.0
        return (bq - aq) / total

    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        self._tick_count += 1
        orders: List[OrderRequest] = []
        
        # Fresh quotes each tick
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

        mid = obs.midprice
        if mid is None or mid <= 0:
            if obs.best_bid is not None and obs.best_ask is not None:
                mid = (obs.best_bid + obs.best_ask) / 2.0
            elif obs.best_bid is not None:
                mid = obs.best_bid
            elif obs.best_ask is not None:
                mid = obs.best_ask
            else:
                return []
            if mid <= 0:
                return []

        vol = self._update_vol(commodity, mid)
        tick = self._infer_tick_size(commodity, obs)
        toxicity = self._update_toxicity(commodity, obs)
        prog = min(self._tick_count / max(self._total_ticks, 1), 1.0)
        
        abs_pos = abs(pos)
        pos_frac = abs_pos / max_pos if max_pos > 0 else 0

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

        # ── FAIR PRICE CALCULATION ──
        fair = mid
        fair -= self.INV_RISK_GAMMA * pos * (vol ** 2) * mid    # Avellaneda skew
        fair += nval * self.NEWS_SKEW_MULT * mid                # News
        fair += self._book_imbalance(obs) * 0.15 * vol * mid    # Order book lean

        # ── BASE SPREAD W/ CONTINUOUS INVENTORY PENALTY (V2 RESTORED) ──
        base_hs = max(self.SPREAD_VOL_MULT * vol * mid, self.SPREAD_MIN_BPS * mid, tick)
        
        # The key to V2's solid margins: spread grows quadratically with inventory
        inv_widen = 1.0 + 3.0 * (pos_frac ** 2)  
        half_spread = base_hs * inv_widen
        
        if abs_news >= self.NEWS_WIDE_THRESH:
            half_spread *= 1.0 + 0.3 * (abs_news - self.NEWS_WIDE_THRESH + 1)

        # ── TOXICITY REGIMES ──
        # 0.0 = all selling sweeps, 1.0 = all buying sweeps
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
            # Absolute refusal to add
            if is_long: allow_bid = False
            else: allow_ask = False
            
            # Massive quote-side urgency
            if is_long: ask_clip_mult = 3.0; ask_spread_mult = 0.3
            else: bid_clip_mult = 3.0; bid_spread_mult = 0.3
            
        elif pos_frac >= self.SOFT_STOP_FRAC:
            # Thin out the adding side and push it far away
            if is_long:
                bid_clip_mult = 0.2     # greatly reduced clip for buying more
                bid_spread_mult = 3.0   # 3x further away
                ask_clip_mult = 2.0
                ask_spread_mult = 0.7   # tighter unloads
            else:
                ask_clip_mult = 0.2
                ask_spread_mult = 3.0
                bid_clip_mult = 2.0
                bid_spread_mult = 0.7

        # Terminal unwind phase: force-tilt the reducing side and kill the adding side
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

        # Toxicity overrides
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
                    # Seller tax is passed squarely onto the buyer
                    px = fair + (half_spread * ask_spread_mult * l_dist) + (stax * mid)
                    px = round(px / tick) * tick
                    if px > 0:
                        orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=qty, commodity=commodity, price=px))
                        ask_room -= qty

        return orders
