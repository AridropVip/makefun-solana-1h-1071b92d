"""Deterministic Solana 1h paper bot: breadth-gated multi-horizon momentum.

Long-only rotation across the seven house symbols. Every six tradable bars
the book is re-scored: each symbol earns a volatility-damped blend of its
3h/6h/12h/24h returns, total exposure follows market breadth (the share of
symbols scoring positive), and capital concentrates in the strongest names
under the 25% weight cap. Positions whose trend breaks or that fall far
from their post-entry peak are sold between rebalances. Sells and buys are
split across consecutive bars because sell proceeds cannot fund same-reply
buys. No clock, network, environment or randomness is read.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

HISTORY = {}
PEAK = {}
STATE = {"tradable": -1, "buy_next": False, "started": False}
SLIP_BPS = 500


def ret(closes, hours):
    if len(closes) <= hours:
        return None
    return closes[-1] / closes[-1 - hours] - 1.0


def score(symbol):
    closes = HISTORY.get(symbol, [])
    if len(closes) < 4:
        return None
    parts = []
    for hours, weight in ((3, 0.35), (6, 0.30), (12, 0.20), (24, 0.15)):
        value = ret(closes, hours)
        if value is not None:
            parts.append((value, weight))
    if not parts:
        return None
    total_weight = sum(w for _, w in parts)
    momentum = sum(v * w for v, w in parts) / total_weight
    window = closes[-25:]
    hourly = [math.log(window[i] / window[i - 1]) for i in range(1, len(window))]
    if len(hourly) >= 4:
        mean = sum(hourly) / len(hourly)
        vol = math.sqrt(sum((x - mean) ** 2 for x in hourly) / len(hourly))
    else:
        vol = 0.01
    # Reward steady climbs over violent ones; a small absolute hurdle keeps
    # flat names out so round-trip fees are not paid for noise.
    return momentum - 0.35 * vol - 0.0008


def targets(state):
    symbols = sorted(state.symbols)
    scores = {s: score(s) for s in symbols}
    known = {s: v for s, v in scores.items() if v is not None}
    if not known:
        # No warm-up history: start near buy-and-hold breadth, then let the
        # trend exits and rebalances shape the book as bars arrive.
        return {s: 0.92 / len(symbols) for s in symbols}
    breadth = sum(1 for v in known.values() if v > 0) / len(known)
    if breadth >= 0.55:
        exposure = 0.96
    elif breadth >= 0.40:
        exposure = 0.60
    elif breadth >= 0.25:
        exposure = 0.35
    else:
        exposure = 0.12
    ranked = sorted(known.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = [(s, v) for s, v in ranked if v > 0][:4]
    if not chosen:
        # Deep risk-off: keep a token stake in the least-bad liquid name so
        # a sharp reversal is not missed entirely.
        chosen = [ranked[0]]
        exposure = min(exposure, 0.15)
    strength = sum(max(v, 0.0005) for _, v in chosen)
    result = {}
    for symbol, value in chosen:
        result[symbol] = min(0.24, exposure * (0.5 / len(chosen) + 0.5 * max(value, 0.0005) / strength))
    # Redistribute what the cap clipped, still respecting it.
    leftover = exposure - sum(result.values())
    for symbol, _ in chosen:
        if leftover <= 0:
            break
        add = min(0.24 - result[symbol], leftover)
        result[symbol] += add
        leftover -= add
    return result


def held_value(state, symbol):
    holding = state.positions.get(symbol)
    return state.value(symbol, holding.qty) if holding else 0


def sell_orders(state, wanted):
    orders = []
    equity = max(state.equity, 1)
    for symbol in sorted(state.positions):
        holding = state.positions[symbol]
        value = held_value(state, symbol)
        goal = wanted.get(symbol, 0.0) * equity
        if value <= goal * 1.25:
            continue
        excess = value - goal
        if goal <= 0:
            qty = holding.qty
        else:
            qty = int(holding.qty * excess // max(value, 1))
        if qty > 0 and excess > equity * 0.02:
            orders.append({"side": "sell", "symbol": symbol, "qty": int(qty),
                           "max_slippage_bps": SLIP_BPS})
    return orders


def buy_orders(state, wanted):
    orders = []
    equity = max(state.equity, 1)
    cash = state.cash
    for symbol in sorted(wanted, key=lambda s: -wanted[s]):
        goal = wanted[symbol] * equity
        missing = goal - held_value(state, symbol)
        room = state.weight_room(symbol)
        spend = int(min(missing, room, cash * 0.995))
        if spend > equity * 0.02 and spend >= 1_000_000:
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": spend,
                           "max_slippage_bps": SLIP_BPS})
            cash -= spend
    return orders


def risk_exits(state):
    orders = []
    for symbol in sorted(state.positions):
        closes = HISTORY.get(symbol, [])
        if not closes:
            continue
        peak = PEAK.get(symbol, closes[-1])
        drawdown = closes[-1] / peak - 1.0
        value = held_value(state, symbol)
        cost = state.positions[symbol].cost
        pnl = value / cost - 1.0 if cost else 0.0
        current = score(symbol)
        if int(state.positions[symbol].qty) > 0 and ((drawdown < -0.13 and (current is None or current < 0)) or pnl < -0.16):
            orders.append({"side": "sell", "symbol": symbol,
                           "qty": int(state.positions[symbol].qty),
                           "max_slippage_bps": SLIP_BPS})
            PEAK.pop(symbol, None)
    return orders


def on_batch(state, batch):
    for bar in batch["bars"]:
        HISTORY.setdefault(bar["symbol"], []).append(int(bar["c"]))
        if bar["symbol"] in state.positions:
            PEAK[bar["symbol"]] = max(PEAK.get(bar["symbol"], 0), int(bar["c"]))
    if state.warming_up:
        return []
    STATE["tradable"] += 1
    wanted = targets(state)
    if STATE["buy_next"]:
        STATE["buy_next"] = False
        return buy_orders(state, wanted)
    if not STATE["started"]:
        STATE["started"] = True
        return buy_orders(state, wanted)
    exits = risk_exits(state)
    if exits:
        STATE["buy_next"] = True
        return exits
    if STATE["tradable"] % 6 == 0:
        sells = sell_orders(state, wanted)
        if sells:
            STATE["buy_next"] = True
            return sells
        return buy_orders(state, wanted)
    return []


if __name__ == "__main__":
    makefun_bars.run(on_batch)
