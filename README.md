# Market Royale - Apex Hunter Algorithm 🦈

Welcome to the **Apex Hunter** algorithm repository, developed for the **Market Royale** algorithmic trading competition. 

This repository contains our elite, highly-optimized market-making strategy. We achieved top-tier performance by abandoning standard symmetric quoting and implementing aggressive adversarial microstructure tactics to mathematically dismantle clone strategies.

---

## 📁 Repository Structure

- **`ApexHunter_polished.py`**: The final, competition-ready strategy file (formerly V3).
- **`advanced_mm_strategy_v3.py`**: The original working copy of the submission.
- **`archive/`**: Iterative history of the strategy's evolution from V1 (The Sponge) to V7.
- **`data/`**: Trade logs and backtest CSV files for quantitative analysis.
- **`emergency_kill_switch.py`**: Isolated script for instant inventory liquidation at terminal phases.

---

## 🧠 Algorithmic Execution Breakdown

The fundamental philosophy of the Apex Hunter is that **we do not guess market direction; we actively manipulate the order book and execute risk-free arbitrage on mispriced competitors.**

The key components of our trading engine are:

### 1. The Phantom Wall (Quote Spoofing)
Almost all standard Market Royale algorithms (and competitors generally) blindly use basic `(bid_qty - ask_qty) / total` parameters to calculate their Book Imbalance, which directly drives their Fair Price models.

We exploit this mathematically. When the market is quiet, we deploy a massive **350-unit Phantom quote** exactly three standard deviations out of the money. 
*   **To Buy:** We drop the wall on the Ask side. Competitors calculate severe negative imbalance (`-0.90`), crash their fair prices in panic, and we buy their dumped inventory at massive discounts.
*   **Internal Insulation:** Our own `_book_imbalance` dynamically filters our open resting orders. The Phantom Wall only poisons the *competitors'* math, never our own.

### 2. "The Vacuum" Quotes & True Penny-Jumping
We abandoned the standard $2.0x$ spread multiplier used by generic clones.
*   **Base Spreads:** We tuned our `SPREAD_VOL_MULT` down to **1.50x**. This ensures we have absolute internal front-of-queue priority.
*   **Layer 0 Steal:** On our innermost quoting layer, the bot parses the opponent's true `best_bid / best_ask`. If they are inside our pricing model, we calculate an absolute minimum `SPREAD_MIN_BPS + seller_tax` floor. If profitable, we instantly quote `opp_best + 1 tick` to guarantee the fill.

### 3. Asymmetric Layering (The Sponge)
A typical problem in market making is adverse selection ("getting run over"). We use `N_LAYERS = 5` scaling aggressively. 
Our layer spacing distances our bulk clips far from the true mid. If a toxic momentum trader dumps 300 units, the price crashes through our outer layers, filling us at exponentially cheaper prices. We absorb the exact amount of noise needed without breaking the `max_position` limit.

### 4. Mean-Reversion Elasticity (60% Cap)
Instead of panic-selling inventory at 40% capacity like standard bots (which locks in losses in noisy markets), we expanded our `SOFT_CAP` to exactly **60% (300 units)**. We comfortably soak the noise of the cloning competition and wait for mathematical mean-reversion to clear our books.

### 5. Adverse Selection Cooldowns
Instead of using explicit counterparty IDs or complex VWAP flow tracking which delays execution, we use direct **Position-Delta inferencing**. If we get filled on the same side for 4 consecutive ticks, we immediately institute a hard cooldown and pull quotes on that side, letting the toxic flow sweep past us.

---

## 🚀 How to Run

1. Clone the repository.
2. Ensure you are running within the standard Market Royale simulator sandbox environment (Python 3.10+ recommended).
3. The Strategy class inside `ApexHunter_polished.py` requires no external library installations (`pandas/numpy` are explicitly avoided to meet strict sandbox limits).

---

> *"The optimal strategy is not predicting the next tick perfectly; it's predicting how wrong your competitors will interpret the next tick, and pricing accordingly."* 
