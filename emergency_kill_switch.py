from market.sim.agents.strategy_interface import Strategy, Observation, OrderRequest
from market.sim.exchange.order import Side, OrderType
from typing import Dict, List

class EmergencyKillSwitch(Strategy):
    """
    EMERGENCY KILL SWITCH.
    Upload and run this strategy in the Market Royale interface to instantly liquidate 
    all current positions at market prices and cleanly cancel all resting limit orders. 
    It will passively hold 0 inventory once squared off.
    """
    def act(self, observations: Dict[str, Observation]) -> List[OrderRequest]:
        # Always start by cancelling all resting orders
        orders = [OrderRequest.cancel_all_orders()]
        
        for commodity, obs in observations.items():
            try:
                # Safely extract position
                try: pos = float(obs.position)
                except: pos = 0.0
                    
                abs_pos = int(abs(pos))
                
                if abs_pos > 0:
                    # If we are long (inventory > 0), we must SELL (ASK) to the best bids
                    if pos > 0 and obs.best_bid is not None:
                        orders.append(OrderRequest(
                            side=Side.ASK, 
                            order_type=OrderType.MARKET, 
                            quantity=abs_pos, 
                            commodity=commodity
                        ))
                    # If we are short (inventory < 0), we must BUY (BID) from the best asks
                    elif pos < 0 and obs.best_ask is not None:
                        orders.append(OrderRequest(
                            side=Side.BID, 
                            order_type=OrderType.MARKET, 
                            quantity=abs_pos, 
                            commodity=commodity
                        ))
            except:
                pass
                
        return orders
