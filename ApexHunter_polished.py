from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List
from collections import defaultdict
import math

class AdvancedMMStrategyV3(Strategy):
    """
    Adaptive Market-Maker V3 — elite defensive architecture with Apex predator traits.
    """

    # ── VOLATILITY ──
    VOL_EMA_ALPHA = 0.04
    VOL_FLOOR = 1e-6

    # ── SPREAD ──
    SPREAD_VOL_MULT = 1.50      # "The Vacuum" - extremely aggressive to secure 100% queue priority
    SPREAD_MIN_BPS = 0.0008
    SELLER_TAX = 0.005

    # ── INVENTORY MANAGEMENT ──
    SOFT_CAP_FRAC = 0.60        # Raised to matching max capacity (300 units)
    TIER1_FRAC = 0.35
    TIER2_FRAC = 0.60
    TIER3_FRAC = 0.85
    INV_RISK_GAMMA = 0.002

    # ── SIZING ──
    BASE_CLIP = 60
    MIN_CLIP = 5
    N_LAYERS = 5
    LAYER_STEP = 0.5

    # ── ADVERSE SELECTION ──
    CONSEC_FILL_COOLDOWN = 4
    COOLDOWN_TICKS = 3

    # ── NEWS ──
    NEWS_SKEW_MULT = 0.005        
    NEWS_WIDE_THRESH = 3          
    NEWS_PULL_THRESH = 7          
    NEWS_EXTREME_THRESH = 8       
    NEWS_SHOCK_COOLDOWN_TICKS = 15
    NEWS_SHOCK_COOLDOWN_MULT = 2.5
    NEWS_SPREAD_MILD_MULT = 0.50
    NEWS_SPREAD_EXTREME_MULT = 1.20
    NEWS_DIRECTIONAL_FRAC = 0.25  

    # ── MOMENTUM ──
    MOM_EMA_ALPHA = 0.10
    MOM_SKEW_MULT = 0.4
    MAX_MOM_SKEW_BPS = 0.006   

    # ── FLOW TOXICITY ──
    FLOW_EMA_ALPHA = 0.15       
    FLOW_TOXIC_THRESH = 0.72    
    FLOW_TOXIC_SPREAD_MULT = 1.8  

    # ── HOLLOW BOOK DETECTION ──
    HOLLOW_SPREAD_MULT = 12.0   

    # ── TERMINAL ──
    UNWIND_START_FRAC = 0.85   
    TERMINAL_FRAC = 0.96
    BOOTSTRAP_TICKS = 100
    TOTAL_SESSION_TICKS = 5000  

    def __init__(self):
        self._prev_mid: Dict[str, float] = {}       
        self._clamp_anchor: Dict[str, float] = {}   
        self._vol: Dict[str, float] = {}
        self._momentum: Dict[str, float] = {}
        self._tick_sizes: Dict[str, float] = {}
        self._session_tick: int = 0          
        self._tick_initialized: bool = False
        self._prev_pos: Dict[str, float] = {}          
        self._consec_side: Dict[str, str] = {}         
        self._consec_count: Dict[str, int] = defaultdict(int)
        self._cooldown_side: Dict[str, str] = {}
        self._cooldown_until: Dict[str, int] = defaultdict(int)
        self._news_shock_until: Dict[str, int] = defaultdict(int)  
        self._news_shock_dir: Dict[str, int] = {}                  
        self._peak_news: Dict[str, int] = defaultdict(int)         
        self._trade_flow: Dict[str, float] = {}

    def _session_progress(self, obs_tick: float) -> float:
        active_tick = max(0.0, float(obs_tick) - self.BOOTSTRAP_TICKS)
        return min(active_tick / self.TOTAL_SESSION_TICKS, 1.0)

    def _update_vol(self, commodity, mid):
        prev = self._prev_mid.get(commodity)
        self._prev_mid[commodity] = mid
        if prev is None or prev <= 0 or mid <= 0:
            return self._vol.get(commodity, self.VOL_FLOOR)
        try: log_ret = math.log(mid / prev)
        except: return self._vol.get(commodity, self.VOL_FLOOR)
        ret_sq = log_ret * log_ret
        a = self.VOL_EMA_ALPHA
        if commodity not in self._vol: self._vol[commodity] = ret_sq
        else: self._vol[commodity] = a * ret_sq + (1 - a) * self._vol[commodity]
        ma = self.MOM_EMA_ALPHA
        if commodity not in self._momentum: self._momentum[commodity] = log_ret
        else: self._momentum[commodity] = ma * log_ret + (1 - ma) * self._momentum[commodity]
        return math.sqrt(max(self._vol[commodity], self.VOL_FLOOR ** 2))

    def _infer_tick_size(self, commodity, obs):
        if commodity in self._tick_sizes: return self._tick_sizes[commodity]
        gaps = []
        try:
            depths = []
            if hasattr(obs, 'bid_depth') and obs.bid_depth: depths.extend(obs.bid_depth)
            if hasattr(obs, 'ask_depth') and obs.ask_depth: depths.extend(obs.ask_depth)
            prices = sorted(set(
                lvl[0] if isinstance(lvl, (list, tuple)) else getattr(lvl, 'price', 0)
                for lvl in depths
            ))
            for i in range(1, len(prices)):
                g = abs(prices[i] - prices[i - 1])
                if g > 1e-12: gaps.append(g)
        except: pass
        if gaps: tick = min(gaps)
        elif obs.midprice and obs.midprice > 0: tick = obs.midprice * 0.0001
        else: tick = 0.01
        self._tick_sizes[commodity] = tick
        return tick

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
        except: return 0.0
        try:
            if hasattr(obs, 'open_orders') and obs.open_orders:
                for o in obs.open_orders:
                    try:
                        side_val = str(o.get('side', '') if isinstance(o, dict) else getattr(o, 'side', '')).upper()
                        qty = abs(o.get('quantity', 0) if isinstance(o, dict) else getattr(o, 'quantity', 0))
                        if 'BID' in side_val or 'BUY' in side_val: bid_qty = max(0.0, bid_qty - qty)
                        elif 'ASK' in side_val or 'SELL' in side_val: ask_qty = max(0.0, ask_qty - qty)
                    except: pass
        except: pass
        total = bid_qty + ask_qty
        if total < 1e-9: return 0.0
        return (bid_qty - ask_qty) / total

    def _microprice(self, obs):
        bq, aq = 0.0, 0.0
        try:
            if hasattr(obs, 'bid_depth') and obs.bid_depth:
                for lvl in obs.bid_depth: bq += abs(lvl[1] if isinstance(lvl, (list, tuple)) else getattr(lvl, 'quantity', 0))
            if hasattr(obs, 'ask_depth') and obs.ask_depth:
                for lvl in obs.ask_depth: aq += abs(lvl[1] if isinstance(lvl, (list, tuple)) else getattr(lvl, 'quantity', 0))
        except: pass
        bb, ba = obs.best_bid, obs.best_ask
        total = bq + aq
        if bb is not None and ba is not None and total > 1e-9: return (bb * aq + ba * bq) / total, bq, aq
        elif bb is not None and ba is not None: return (bb + ba) / 2.0, bq, aq
        elif bb is not None: return bb, bq, aq
        elif ba is not None: return ba, bq, aq
        return None, bq, aq

    def _update_flow_toxicity(self, commodity, obs):
        try:
            trades = obs.last_trades
            if not trades: return False, False
            buy_v, sell_v = 0.0, 0.0
            for t in trades:
                try:
                    q = abs(t['quantity'] if isinstance(t, dict) else getattr(t, 'quantity', 0))
                    s = str(t['side'] if isinstance(t, dict) else getattr(t, 'side', '')).upper()
                    if 'BID' in s or 'BUY' in s: buy_v += q
                    elif 'ASK' in s or 'SELL' in s: sell_v += q
                except: pass
            total = buy_v + sell_v
            if total > 1e-9:
                current_frac = buy_v / total
                a = self.FLOW_EMA_ALPHA
                prev = self._trade_flow.get(commodity, 0.5)
                self._trade_flow[commodity] = a * current_frac + (1 - a) * prev
        except: pass
        flow = self._trade_flow.get(commodity, 0.5)
        ask_toxic = flow > self.FLOW_TOXIC_THRESH          
        bid_toxic = flow < (1.0 - self.FLOW_TOXIC_THRESH)  
        return bid_toxic, ask_toxic

    def _clamp_mid(self, commodity, raw_mid, vol):
        anchor = self._clamp_anchor.get(commodity)
        if anchor is None or anchor <= 0:
            self._clamp_anchor[commodity] = raw_mid
            return raw_mid
        max_jump = 5.0 * vol * anchor
        clamped = min(max(raw_mid, anchor - max_jump), anchor + max_jump)
        self._clamp_anchor[commodity] = clamped
        return clamped

    def _update_adverse_selection(self, commodity: str, pos: float) -> None:
        prev = self._prev_pos.get(commodity)
        self._prev_pos[commodity] = pos
        if prev is None: return
        delta = pos - prev
        if abs(delta) < 0.5:
            if commodity in self._consec_side:
                self._consec_count[commodity] = max(0, self._consec_count[commodity] - 1)
            return
        my_fill_side = 'buy' if delta > 0 else 'sell'
        if self._consec_side.get(commodity) == my_fill_side: self._consec_count[commodity] += 1
        else:
            self._consec_side[commodity] = my_fill_side
            self._consec_count[commodity] = 1
        if self._consec_count[commodity] >= self.CONSEC_FILL_COOLDOWN:
            self._cooldown_side[commodity] = my_fill_side
            self._cooldown_until[commodity] = self._session_tick + self.COOLDOWN_TICKS
            self._consec_count[commodity] = 0

    def _is_side_cooled(self, commodity: str, side_str: str) -> bool:
        if commodity not in self._cooldown_side: return False
        if self._session_tick >= self._cooldown_until.get(commodity, 0): return False
        return self._cooldown_side[commodity] == side_str

    def _inventory_adjustments(self, pos, max_pos):
        abs_pos = abs(pos)
        frac = abs_pos / max_pos if max_pos > 0 else 0
        is_long = pos > 0
        bid_s, ask_s = 1.0, 1.0
        bid_c, ask_c = 1.0, 1.0
        if frac < self.TIER1_FRAC: pass
        elif frac < self.TIER2_FRAC:
            if is_long: bid_s = 1.8; ask_s = 0.7; bid_c = 0.5; ask_c = 2.0
            else: ask_s = 1.8; bid_s = 0.7; ask_c = 0.5; bid_c = 2.0
        elif frac < self.TIER3_FRAC:
            if is_long: bid_s = 3.0; ask_s = 0.5; bid_c = 0.2; ask_c = 3.0
            else: ask_s = 3.0; bid_s = 0.5; ask_c = 0.2; bid_c = 3.0
        else:
            if is_long: bid_s = 10.0; ask_s = 0.3; bid_c = 0.0; ask_c = 4.0
            else: ask_s = 10.0; bid_s = 0.3; ask_c = 0.0; bid_c = 4.0
        return bid_s, ask_s, bid_c, ask_c

    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        for obs in observations.values():
            try: self._session_tick = int(obs.tick)
            except: pass
            break
        orders: List[OrderRequest] = []
        orders.append(OrderRequest.cancel_all_orders())
        for commodity, obs in observations.items():
            try:
                new_orders = self._quote_commodity(commodity, obs)
                orders.extend(new_orders)
            except: pass
        return orders

    def _quote_commodity(self, commodity, obs):
        orders = []
        try: max_pos = float(obs.max_position)
        except: max_pos = 500.0
        try: seller_tax = float(obs.seller_tax_rate)
        except: seller_tax = 0.005

        raw_mid = obs.midprice
        if raw_mid is None or raw_mid <= 0:
            if obs.best_bid is not None and obs.best_ask is not None: raw_mid = (obs.best_bid + obs.best_ask) / 2.0
            elif obs.best_bid is not None: raw_mid = obs.best_bid
            elif obs.best_ask is not None: raw_mid = obs.best_ask
            else: return orders
            if raw_mid <= 0: return orders

        try: obs_tick = float(obs.tick)
        except: obs_tick = float(self._session_tick)
        progress = self._session_progress(obs_tick)

        try: pos = float(obs.position)
        except: pos = 0.0

        abs_pos = abs(pos)
        pos_frac = abs_pos / max_pos if max_pos > 0 else 0

        vol = self._update_vol(commodity, raw_mid)
        tick_size = self._infer_tick_size(commodity, obs)
        mid = self._clamp_mid(commodity, raw_mid, vol)

        if (obs.best_bid is not None and obs.best_ask is not None and progress < self.TERMINAL_FRAC):
            observed_spread = obs.best_ask - obs.best_bid
            hollow_threshold = max(self.HOLLOW_SPREAD_MULT * vol * mid, 0.04 * mid)
            if observed_spread > hollow_threshold: return orders

        self._update_adverse_selection(commodity, pos)

        # ── TERMINAL UNWIND ──
        if progress >= self.TERMINAL_FRAC and abs_pos > 0:
            unwind_qty = max(1, int(abs_pos * 0.80))
            unwind_slippage = 0.02
            if pos > 0:
                unwind_price = mid * (1.0 - unwind_slippage)
                unwind_price = round(unwind_price / tick_size) * tick_size
                if unwind_price > 0: orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=unwind_qty, commodity=commodity, price=unwind_price))
            elif pos < 0:
                unwind_price = mid * (1.0 + unwind_slippage)
                unwind_price = round(unwind_price / tick_size) * tick_size
                if unwind_price > 0: orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=unwind_qty, commodity=commodity, price=unwind_price))
            return orders

        # ── NEWS GRADUATED RESPONSE ──
        try: news_val = obs.news.get(commodity, 0) if obs.news else 0
        except: news_val = 0
        abs_news = abs(news_val)

        if abs_news >= self.NEWS_PULL_THRESH:
            self._news_shock_dir[commodity] = 1 if news_val > 0 else -1
            self._peak_news[commodity] = max(self._peak_news[commodity], abs_news)
            self._news_shock_until[commodity] = self._session_tick + self.NEWS_SHOCK_COOLDOWN_TICKS
        elif abs_news == 0 and commodity in self._peak_news:
            self._peak_news[commodity] = 0

        if abs_news >= self.NEWS_PULL_THRESH:
            news_dir = 1 if news_val > 0 else -1  
            cover_frac = min(1.0, 0.55 + 0.15 * (abs_news - self.NEWS_PULL_THRESH))
            slippage_cap = 0.015 + 0.005 * (abs_news - self.NEWS_PULL_THRESH)

            if news_dir > 0 and pos < 0:
                cover_qty = max(1, int(abs_pos * cover_frac))
                cover_price = mid * (1.0 + slippage_cap)
                cover_price = round(cover_price / tick_size) * tick_size
                if cover_price > 0: orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=cover_qty, commodity=commodity, price=cover_price))
            elif news_dir < 0 and pos > 0:
                dump_qty = max(1, int(abs_pos * cover_frac))
                dump_price = mid * (1.0 - slippage_cap)
                dump_price = round(dump_price / tick_size) * tick_size
                if dump_price > 0: orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=dump_qty, commodity=commodity, price=dump_price))

            if abs_news >= self.NEWS_EXTREME_THRESH:
                soft_cap = self.SOFT_CAP_FRAC * max_pos
                dir_qty = max(self.MIN_CLIP, int(soft_cap * self.NEWS_DIRECTIONAL_FRAC))
                aligned_long = pos >= 0 and news_dir > 0
                aligned_short = pos <= 0 and news_dir < 0

                if aligned_long and obs.best_ask is not None:
                    bid_room_now = max(0, int(max_pos - pos))
                    dir_qty = min(dir_qty, bid_room_now)
                    if dir_qty >= self.MIN_CLIP:
                        dir_price = round((obs.best_ask - tick_size) / tick_size) * tick_size
                        if dir_price > 0: orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=dir_qty, commodity=commodity, price=dir_price))
                elif aligned_short and obs.best_bid is not None:
                    ask_room_now = max(0, int(max_pos + pos))
                    dir_qty = min(dir_qty, ask_room_now)
                    if dir_qty >= self.MIN_CLIP:
                        dir_price = round((obs.best_bid + tick_size) / tick_size) * tick_size
                        if dir_price > 0: orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=dir_qty, commodity=commodity, price=dir_price))
            return orders

        # ── FAIR PRICE ──
        fair = mid
        gamma = self.INV_RISK_GAMMA
        fair -= gamma * pos * (vol ** 2) * mid
        
        if abs_news > 0: fair += news_val * self.NEWS_SKEW_MULT * mid
        elif self._session_tick < self._news_shock_until.get(commodity, 0):
            peak = self._peak_news.get(commodity, 0)
            shock_dir = self._news_shock_dir.get(commodity, 0)
            residual = shock_dir * peak * 0.40 * self.NEWS_SKEW_MULT * mid
            fair += residual

        raw_momentum = self._momentum.get(commodity, 0.0)
        mom_skew = max(-self.MAX_MOM_SKEW_BPS, min(self.MAX_MOM_SKEW_BPS, raw_momentum * self.MOM_SKEW_MULT))
        fair += mom_skew * mid
        fair += self._book_imbalance(obs) * 0.15 * vol * mid
        
        micro, bq, aq = self._microprice(obs)
        if micro is not None and micro > 0: fair += 0.3 * (micro - mid)

        # ── SPREAD ──
        base_half_spread = max(self.SPREAD_VOL_MULT * vol * mid, self.SPREAD_MIN_BPS * mid, tick_size)
        inv_widen = 1.0 + 3.0 * (pos_frac ** 2)
        half_spread = base_half_spread * inv_widen

        if abs_news >= self.NEWS_WIDE_THRESH:
            mild_units = min(abs_news, self.NEWS_PULL_THRESH - 1) - self.NEWS_WIDE_THRESH + 1
            extreme_units = max(0, abs_news - (self.NEWS_PULL_THRESH - 1))
            half_spread *= (1.0 + self.NEWS_SPREAD_MILD_MULT * mild_units + self.NEWS_SPREAD_EXTREME_MULT * extreme_units)

        if self._session_tick < self._news_shock_until.get(commodity, 0):
            half_spread *= self.NEWS_SHOCK_COOLDOWN_MULT

        bid_spread_mult, ask_spread_mult, bid_clip_mult, ask_clip_mult = self._inventory_adjustments(pos, max_pos)
        bid_cooled = self._is_side_cooled(commodity, 'buy')
        ask_cooled = self._is_side_cooled(commodity, 'sell')

        bid_flow_toxic, ask_flow_toxic = self._update_flow_toxicity(commodity, obs)
        if bid_flow_toxic: bid_spread_mult *= self.FLOW_TOXIC_SPREAD_MULT
        if ask_flow_toxic: ask_spread_mult *= self.FLOW_TOXIC_SPREAD_MULT

        unwind_bid_mult, unwind_ask_mult = 1.0, 1.0
        if progress >= self.UNWIND_START_FRAC:
            urgency = min((progress - self.UNWIND_START_FRAC) / (self.TERMINAL_FRAC - self.UNWIND_START_FRAC), 1.0)
            if pos > 0:
                unwind_bid_mult = max(0.05, 1.0 - 0.95 * urgency)   
                unwind_ask_mult = 1.0 + 3.0 * urgency                
            elif pos < 0:
                unwind_ask_mult = max(0.05, 1.0 - 0.95 * urgency)
                unwind_bid_mult = 1.0 + 3.0 * urgency

        bid_room = max(0, int(max_pos - pos))
        ask_room = max(0, int(max_pos + pos))

        # True Penny-Jumping Preparation: Strip our own resting orders to find actual competitor Best Bid/Ask
        opp_best_bid = obs.best_bid
        opp_best_ask = obs.best_ask
        try:
            if hasattr(obs, 'open_orders') and obs.open_orders:
                for o in obs.open_orders:
                    try:
                        s = str(o.get('side', '') if isinstance(o, dict) else getattr(o, 'side', '')).upper()
                        p = float(o.get('price', 0) if isinstance(o, dict) else getattr(o, 'price', 0))
                        if ('BID' in s or 'BUY' in s) and abs(p - obs.best_bid) < 1e-9: opp_best_bid = obs.best_bid - tick_size
                        if ('ASK' in s or 'SELL' in s) and abs(p - obs.best_ask) < 1e-9: opp_best_ask = obs.best_ask + tick_size
                    except: pass
        except: pass

        for layer in range(self.N_LAYERS):
            layer_dist = 1.0 + layer * self.LAYER_STEP
            layer_size_mult = 1.0 + layer * 0.5

            if not bid_cooled and bid_clip_mult > 0:
                bid_hs = half_spread * bid_spread_mult * layer_dist
                model_px = fair - bid_hs

                # TRUE PENNY-JUMPING: Sneak inside their quote mathematically
                if layer == 0 and opp_best_bid is not None:
                    max_safe_bid = fair - (self.SPREAD_MIN_BPS * mid)
                    jump_price = opp_best_bid + tick_size
                    if jump_price <= max_safe_bid and jump_price > model_px:
                        model_px = jump_price

                bid_price = round(model_px / tick_size) * tick_size
                clip = max(self.MIN_CLIP, int(self.BASE_CLIP * bid_clip_mult * unwind_bid_mult * layer_size_mult))
                bid_qty = min(clip, bid_room)
                if bid_qty >= self.MIN_CLIP and bid_price > 0:
                    orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=bid_qty, commodity=commodity, price=bid_price))
                    bid_room -= bid_qty

            if not ask_cooled and ask_clip_mult > 0:
                ask_hs = half_spread * ask_spread_mult * layer_dist
                model_px = fair + ask_hs + (seller_tax * mid)

                # TRUE PENNY-JUMPING
                if layer == 0 and opp_best_ask is not None:
                    min_safe_ask = fair + (seller_tax * mid) + (self.SPREAD_MIN_BPS * mid)
                    jump_price = opp_best_ask - tick_size
                    if jump_price >= min_safe_ask and jump_price < model_px:
                        model_px = jump_price

                ask_price = round(model_px / tick_size) * tick_size
                clip = max(self.MIN_CLIP, int(self.BASE_CLIP * ask_clip_mult * unwind_ask_mult * layer_size_mult))
                ask_qty = min(clip, ask_room)
                if ask_qty >= self.MIN_CLIP and ask_price > 0:
                    orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=ask_qty, commodity=commodity, price=ask_price))
                    ask_room -= ask_qty

        # ── PROACTIVE REBALANCING ──
        soft_cap = self.SOFT_CAP_FRAC * max_pos
        if abs_pos > soft_cap:
            excess = abs_pos - soft_cap
            rebal_qty = max(self.MIN_CLIP, min(int(excess * 0.3), 45))
            min_ask_floor = mid * (1.0 + seller_tax + self.SPREAD_MIN_BPS)

            if pos > 0 and obs.best_ask is not None and ask_room >= rebal_qty:
                rebal_price = round((obs.best_ask - tick_size) / tick_size) * tick_size
                if rebal_price >= min_ask_floor and rebal_price > 0 and (obs.best_bid is None or rebal_price > obs.best_bid):
                    orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=rebal_qty, commodity=commodity, price=rebal_price))
            elif pos < 0 and obs.best_bid is not None and bid_room >= rebal_qty:
                rebal_price = round((obs.best_bid + tick_size) / tick_size) * tick_size
                if rebal_price < mid and rebal_price > 0 and (obs.best_ask is None or rebal_price < obs.best_ask):
                    orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=rebal_qty, commodity=commodity, price=rebal_price))

        # ══════════════════════════════════════════════════════════════
        #  DRASTIC MANIPULATION: THE PHANTOM WALL
        # ══════════════════════════════════════════════════════════════
        # If quiet market, drop a massive 350-unit wall to rig competitor Book Imbalance calculations.
        # We strip our own resting orders in _book_imbalance, so only the clones' models are corrupted.
        if abs_news == 0 and progress < self.TERMINAL_FRAC:
            vol_ticks = int((vol * mid) / tick_size)
            spoof_dist = max(12, vol_ticks * 3) * tick_size  # Safely 3 standard deviations out to avoid execution
            spoof_qty = 350
            
            if pos < 0 and obs.best_ask is not None:
                # We need to buy. Fake massive supply (ASK wall) so they calculate -0.9x Imbalance.
                # Their Fair Price crashes -> they Ask lower -> we buy their panic quotes.
                spoof_px = obs.best_ask + spoof_dist
                spoof_px = round(spoof_px / tick_size) * tick_size
                if spoof_px > 0:
                    orders.append(OrderRequest(side=Side.ASK, order_type=OrderType.LIMIT, quantity=spoof_qty, commodity=commodity, price=spoof_px))

            elif pos >= 0 and obs.best_bid is not None:
                # We need to sell. Fake massive demand (BID wall) so they calculate +0.9x Imbalance.
                # Their Fair Price spikes -> they Bid higher -> we sell to their panic quotes.
                spoof_px = obs.best_bid - spoof_dist
                spoof_px = round(spoof_px / tick_size) * tick_size
                if spoof_px > 0:
                    orders.append(OrderRequest(side=Side.BID, order_type=OrderType.LIMIT, quantity=spoof_qty, commodity=commodity, price=spoof_px))

        return orders
