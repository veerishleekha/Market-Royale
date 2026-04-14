from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List
from collections import defaultdict
import math

class AdvancedMMStrategyV7(Strategy):
    """
    Adaptive Market-Maker V7 — "The Apex Hunter"
    
    Designed to prey specifically on 5-Layer "Thick-Book" V2 clones.
    
    HOW IT HUNTS:
      1. Dynamic Penny-Jumping (The Scalpel): It perfectly penny-jumps the clones' 
         innermost quotes, stealing their highest-probability fills at safe margins.
      2. Parasitic Toxicity Shield: It detects directional sweeps early. As soon as 
         toxicity rises, V7 pulls its quotes and lets the 5-layer thick-book clones 
         absorb the massive adverse selection hits.
      3. Elastic Inventory Tolerance (The Sponge): Soft cap increased to 60%. V7 will 
         accumulate up to 300 units without panicking, allowing it to organically 
         skew prices and ride mean-reversion without triggering aggressive rebalances too early.
      4. Absolute Directional News (+1 to +10): Converts completely to a 1-sided 
         accumulator on major news, feeding off the Market Order panic of old V2/V3 bots.
    """

    VOL_EMA_ALPHA = 0.05
    VOL_FLOOR = 1e-6

    # ── PREDATORY SPREAD ──
    SPREAD_VOL_MULT = 2.1        # Safe baseline, rely on penny-jumping to get inside
    SPREAD_MIN_BPS = 0.0008
    SELLER_TAX = 0.005

    # ── SIZING & LAYERS ──
    # We use 3 layers: Inner (Penny Jump), Middle (Core Inventory), Outer (Shock Absorber)
    N_LAYERS = 3                 
    LAYER_STEP = 0.7             
    LAYER_SIZE_GROWTH = 1.8      # Outer layers get significantly larger to trap spikes
    BASE_CLIP_FRAC = 0.05        # Base clip of 25 units
    MIN_CLIP = 3

    # ── ELASTIC INVENTORY (Adapted from the $2M Strat) ──
    HARD_STOP_FRAC = 0.85        # Don't hard stop until 85%
    SOFT_STOP_FRAC = 0.60        # Don't aggressively rebalance until 60%
    INV_RISK_GAMMA = 0.0015      # Much lower gamma, relies on elasticity

    # ── TOXICITY (The Parasite Shield) ──
    FLOW_EMA_ALPHA = 0.15
    TOXIC_THRESH = 0.70          # If 70% of flow is one-sided, pull our quote and let Clones eat it
    HOLLOW_SPREAD_MULT = 15.0     

    # ── DIRECTIONAL NEWS ──
    NEWS_SKEW_MULT = 0.004       
    UNWIND_START_FRAC = 0.85
    TERMINAL_FRAC = 0.98

    def __init__(self):
        self._anchor_price: Dict[str, float] = {}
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
        
        a = self.VOL_EMA_ALPHA
        self._vol[commodity] = a * (log_ret**2) + (1 - a) * self._vol.get(commodity, self.VOL_FLOOR**2)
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

    def _get_true_opponent_book(self, commodity, obs):
        """Finds the true best clone bids/asks minus our own resting orders."""
        my_bids = defaultdict(int)
        my_asks = defaultdict(int)
        try:
            if obs.open_orders and commodity in obs.open_orders:
                for o in obs.open_orders[commodity]:
                    try:
                        side = str(o['side']).upper() if isinstance(o, dict) else str(o.side).upper()
                        px = float(o['price']) if isinstance(o, dict) else float(o.price)
                        qty = int(o['quantity']) if isinstance(o, dict) else int(o.quantity)
                        if 'BID' in side or 'BUY' in side: my_bids[px] += qty
                        if 'ASK' in side or 'SELL' in side: my_asks[px] += qty
                    except: pass
        except: pass
        best_opp_bid = None
        best_opp_ask = None
        try:
            if obs.bid_depth:
                for lvl in obs.bid_depth:
                    try: px = float(lvl[0]); qty = int(lvl[1])
                    except: px = float(lvl.price); qty = int(lvl.quantity)
                    if my_bids.get(px, 0) < qty:
                        if best_opp_bid is None or px > best_opp_bid: best_opp_bid = px
        except: pass
        try:
            if obs.ask_depth:
                for lvl in obs.ask_depth:
                    try: px = float(lvl[0]); qty = int(lvl[1])
                    except: px = float(lvl.price); qty = int(lvl.quantity)
                    if my_asks.get(px, 0) < qty:
                        if best_opp_ask is None or px < best_opp_ask: best_opp_ask = px
        except: pass
        return best_opp_bid, best_opp_ask

    def _get_trade_vwap_and_flow(self, commodity, obs):
        buy_v, sell_v = 0.0, 0.0
        trade_value_sum, trade_vol_sum = 0.0, 0.0
        try:
            trades = obs.last_trades
            if not trades: return None, self._trade_flow.get(commodity, 0.5)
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
        bq, aq = 0.0, 0.0
        try:
            if obs.bid_depth:
                for l in obs.bid_depth:
                    try: bq += abs(l[1])
                    except:
                        try: bq += abs(l.quantity)
                        except: pass
            if obs.ask_depth:
                for l in obs.ask_depth:
                    try: aq += abs(l[1])
                    except:
                        try: aq += abs(l.quantity)
                        except: pass
        except: pass

        b_px, a_px = obs.best_bid, obs.best_ask
        if b_px is not None and a_px is not None and (bq + aq) > 1e-9:
            return (b_px * aq + a_px * bq) / (bq + aq), bq, aq
        elif b_px is not None and a_px is not None: return (b_px + a_px) / 2.0, bq, aq
        elif b_px is not None: return b_px, bq, aq
        elif a_px is not None: return a_px, bq, aq
        return None, 0.0, 0.0

    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        self._tick_count += 1
        orders = [OrderRequest.cancel_all_orders()]
        for c, obs in observations.items():
            try: orders.extend(self._quote_commodity(c, obs))
            except: pass
        return orders

    def _quote_commodity(self, commodity, obs):
        orders = []

        try: max_pos = float(obs.max_position)
        except: max_pos = 500.0

        try: stax = float(obs.seller_tax_rate)
        except: stax = 0.005

        try: pos = float(obs.position)
        except: pos = 0.0

        raw_mid = obs.midprice
        micro, bq, aq = self._get_microprice(obs)
        trade_vwap, toxicity = self._get_trade_vwap_and_flow(commodity, obs)

        if trade_vwap is not None: target_px = trade_vwap
        elif micro is not None: target_px = micro
        elif raw_mid is not None and raw_mid > 0: target_px = raw_mid
        else: return []

        if target_px <= 0: return []
        if commodity not in self._anchor_price or self._anchor_price[commodity] <= 0:
            self._anchor_price[commodity] = target_px

        anchor = self._anchor_price[commodity]
        vol = self._update_vol(commodity, target_px)
        
        # 5-Sigma Jump Clamp (Anti-Spoof)
        max_jump = 5.0 * vol * anchor
        safe_jump_px = min(max(target_px, anchor - max_jump), anchor + max_jump)
        self._anchor_price[commodity] = safe_jump_px  
        mid = safe_jump_px
        tick = self._infer_tick_size(commodity, obs)
        prog = min(self._tick_count / max(self._total_ticks, 1), 1.0)
        abs_pos = abs(pos)
        pos_frac = abs_pos / max_pos if max_pos > 0 else 0

        # Hollow Book check
        if obs.best_bid is not None and obs.best_ask is not None:
            spread = obs.best_ask - obs.best_bid
            if spread > max(self.HOLLOW_SPREAD_MULT * vol * mid, 0.05 * mid) and prog < self.TERMINAL_FRAC:
                return []

        # ── TERMINAL LIQUIDATION ──
        if prog >= self.TERMINAL_FRAC and abs_pos > 0:
            qty = max(1, int(abs_pos * 0.3))
            if pos > 0 and obs.best_bid is not None:
                return [OrderRequest(side=Side.ASK, order_type=OrderType.MARKET, quantity=qty, commodity=commodity)]
            if pos < 0 and obs.best_ask is not None:
                return [OrderRequest(side=Side.BID, order_type=OrderType.MARKET, quantity=qty, commodity=commodity)]
            return []

        # ── NEWS & EXPECTATION ──
        try: nval = obs.news[commodity] if obs.news else 0
        except: nval = 0

        fair = mid
        fair -= self.INV_RISK_GAMMA * pos * (vol ** 2) * mid    
        fair += nval * self.NEWS_SKEW_MULT * mid                
        fair += ((bq - aq) / (bq + aq) if (bq + aq) > 1e-9 else 0.0) * 0.20 * vol * mid

        # ── SPREAD CALCULATION ──
        base_hs = max(self.SPREAD_VOL_MULT * vol * mid, self.SPREAD_MIN_BPS * mid, tick)
        # Slower quadratic widening than V2 allowing massive inventory absorption
        inv_widen = 1.0 + 1.5 * (pos_frac ** 2)  
        half_spread = base_hs * inv_widen

        bid_toxic = toxicity < (1.0 - self.TOXIC_THRESH)
        ask_toxic = toxicity > self.TOXIC_THRESH

        is_long = pos > 0
        allow_bid = True
        allow_ask = True
        bid_clip_mult = 1.0
        ask_clip_mult = 1.0
        bid_spread_mult = 1.0
        ask_spread_mult = 1.0

        # ── INVENTORY TIER LIMITS ──
        if pos_frac >= self.HARD_STOP_FRAC:
            if is_long: allow_bid = False; ask_clip_mult = 4.0; ask_spread_mult = 0.2
            else: allow_ask = False; bid_clip_mult = 4.0; bid_spread_mult = 0.2
        elif pos_frac >= self.SOFT_STOP_FRAC:
            if is_long: bid_clip_mult = 0.3; bid_spread_mult = 2.5; ask_clip_mult = 2.0; ask_spread_mult = 0.6
            else: ask_clip_mult = 0.3; ask_spread_mult = 2.5; bid_clip_mult = 2.0; bid_spread_mult = 0.6

        # ── DIRECTIONAL PREDATOR NEWS REGIME (+1 to +10) ──
        if nval >= 2:
            ask_clip_mult *= max(0.0, 1.0 - 0.25 * nval)  # Zeroes out faster
            bid_clip_mult *= 1.0 + 0.4 * nval
            ask_spread_mult *= 1.0 + 0.5 * nval
        elif nval <= -2:
            abs_n = abs(nval)
            bid_clip_mult *= max(0.0, 1.0 - 0.25 * abs_n)
            ask_clip_mult *= 1.0 + 0.4 * abs_n
            bid_spread_mult *= 1.0 + 0.5 * abs_n

        if prog >= self.UNWIND_START_FRAC:
            urgency = min((prog - self.UNWIND_START_FRAC) / (self.TERMINAL_FRAC - self.UNWIND_START_FRAC), 1.0)
            if is_long: allow_bid = False; ask_clip_mult *= (1.0 + 2.0 * urgency); ask_spread_mult *= max(0.2, 1.0 - 0.8 * urgency)
            elif pos < 0: allow_ask = False; bid_clip_mult *= (1.0 + 2.0 * urgency); bid_spread_mult *= max(0.2, 1.0 - 0.8 * urgency)

        # PARASITE SHIELD: Stop quoting toxified sides and let clones take the loss
        if bid_toxic: allow_bid = False
        if ask_toxic: allow_ask = False

        base_clip = max(self.MIN_CLIP, int(self.BASE_CLIP_FRAC * max_pos))
        bid_room = max(0, int(max_pos - pos))
        ask_room = max(0, int(max_pos + pos))

        opp_best_bid, opp_best_ask = self._get_true_opponent_book(commodity, obs)

        # ── QUOTE GENERATOR ──
        for layer in range(self.N_LAYERS):
            l_dist = 1.0 + layer * self.LAYER_STEP
            l_size_mult = 1.0 + layer * (self.LAYER_SIZE_GROWTH - 1.0)

            # BID
            if allow_bid and bid_clip_mult > 0 and bid_room > 0:
                qty = min(bid_room, int(base_clip * l_size_mult * bid_clip_mult))
                if qty >= self.MIN_CLIP:
                    model_px = fair - (half_spread * bid_spread_mult * l_dist)
                    model_px = round(model_px / tick) * tick
                    final_px = model_px
                    
                    # Exact Penny Jumping on Layer 0
                    if layer == 0 and opp_best_bid is not None and model_px > 0:
                        if (opp_best_bid + tick) <= model_px:
                            final_px = opp_best_bid + tick
                            
                    if final_px > 0:
                        orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=qty, commodity=commodity, price=final_px))
                        bid_room -= qty

            # ASK
            if allow_ask and ask_clip_mult > 0 and ask_room > 0:
                qty = min(ask_room, int(base_clip * l_size_mult * ask_clip_mult))
                if qty >= self.MIN_CLIP:
                    model_px = fair + (half_spread * ask_spread_mult * l_dist) + (stax * mid)
                    model_px = round(model_px / tick) * tick
                    final_px = model_px
                    
                    # Exact Penny Jumping on Layer 0
                    if layer == 0 and opp_best_ask is not None and model_px > 0:
                        if (opp_best_ask - tick) >= model_px:
                            final_px = opp_best_ask - tick

                    if final_px > 0:
                        orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=qty, commodity=commodity, price=final_px))
                        ask_room -= qty

        # ── PROACTIVE REBALANCING ──
        soft_cap = self.SOFT_STOP_FRAC * max_pos
        if abs_pos > soft_cap and prog < self.UNWIND_START_FRAC:
            excess = abs_pos - soft_cap
            rebal_qty = max(self.MIN_CLIP, min(int(excess * 0.4), 60))

            if pos > 0 and allow_ask and obs.best_bid is not None and ask_room >= rebal_qty:
                rebal_price = obs.best_bid + tick
                rebal_price = round(rebal_price / tick) * tick
                if rebal_price > 0:
                    orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=rebal_qty, commodity=commodity, price=rebal_price))
            elif pos < 0 and allow_bid and obs.best_ask is not None and bid_room >= rebal_qty:
                rebal_price = obs.best_ask - tick
                rebal_price = round(rebal_price / tick) * tick
                if rebal_price > 0:
                    orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=rebal_qty, commodity=commodity, price=rebal_price))

        return orders
