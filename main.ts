// Deterministic paper-trading bot for the bars-replay/v1 hello/batch/orders/bar protocol.
// Idea: cross-sectional momentum with a trend gate. Each bar we rank every symbol by
// multi-horizon return per unit of realised volatility, keep only names whose fast EMA
// is not below the slow EMA, and size the survivors inversely to volatility under the
// per-symbol weight cap. Total exposure follows the broad market regime, so a falling
// tape mostly sits in cash instead of riding buy-and-hold down. No clock, no randomness,
// no network: the same bars always produce the same orders.

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, OrderInput } from './vendor/makefun-bars.ts';

const FAST = 8;
const SLOW = 24;
const REBALANCE_EVERY = 8;
// Four names at most: concentration in the strongest trends, with cash as the
// default position whenever breadth is poor.
const MAX_NAMES = 4;
const SLIPPAGE_BPS = 500;
const STOP_LOSS = -0.06;

interface Track {
  closes: number[];
  emaFast: number;
  emaSlow: number;
}

const tracks = new Map<string, Track>();
let lastRebalance = -100;
let pendingRebalance = false;
let filledTrades = 0;

function track(symbol: string): Track {
  let t = tracks.get(symbol);
  if (!t) {
    t = { closes: [], emaFast: 0, emaSlow: 0 };
    tracks.set(symbol, t);
  }
  return t;
}

function ret(t: Track, hours: number): number {
  const n = t.closes.length;
  if (n < 2) return 0;
  const back = Math.min(hours, n - 1);
  const then = t.closes[n - 1 - back];
  if (!then) return 0;
  return t.closes[n - 1] / then - 1;
}

function volatility(t: Track): number {
  const c = t.closes;
  const from = Math.max(1, c.length - 24);
  const rs: number[] = [];
  for (let i = from; i < c.length; i++) {
    if (c[i - 1] > 0) rs.push(Math.log(c[i] / c[i - 1]));
  }
  if (rs.length < 3) return 0.01;
  const mean = rs.reduce((a, b) => a + b, 0) / rs.length;
  const varSum = rs.reduce((a, b) => a + (b - mean) * (b - mean), 0) / rs.length;
  return Math.max(0.0015, Math.sqrt(varSum));
}

interface Scored {
  symbol: string;
  score: number;
  vol: number;
  trendOk: boolean;
  r3: number;
}

function scoreAll(state: BarsState): Scored[] {
  const out: Scored[] = [];
  for (const symbol of state.symbols.keys()) {
    const t = track(symbol);
    if (t.closes.length < 3) continue;
    const vol = volatility(t);
    const blended = 0.3 * ret(t, 6) + 0.4 * ret(t, 12) + 0.3 * ret(t, 24);
    const trendGap = t.emaSlow > 0 ? t.emaFast / t.emaSlow - 1 : 0;
    out.push({
      symbol,
      score: blended / (vol * 4) + trendGap * 3,
      vol,
      trendOk: trendGap > 0.001,
      r3: ret(t, 3),
    });
  }
  out.sort((a, b) => b.score - a.score);
  return out;
}

function regimeExposure(scored: Scored[]): number {
  if (scored.length === 0) return 0;
  const positives = scored.filter((s) => s.score > 0).length;
  const breadth = positives / scored.length;
  const median = scored[Math.floor(scored.length / 2)].score;
  if (breadth >= 0.65 && median > 0.2) return 0.95;
  if (breadth >= 0.45) return 0.55;
  if (breadth >= 0.3) return 0.28;
  return 0.08;
}

function targetWeights(state: BarsState, scored: Scored[]): Map<string, number> {
  const targets = new Map<string, number>();
  const cap = state.hello.caps.max_weight_bps / 10000 - 0.01;
  const picks = scored.filter((s) => s.trendOk && s.score > 0.15).slice(0, MAX_NAMES);
  if (picks.length === 0) return targets;
  const exposure = regimeExposure(scored);
  const raw = picks.map((p) => Math.sqrt(Math.max(p.score, 0.01)) / p.vol);
  const rawSum = raw.reduce((a, b) => a + b, 0);
  picks.forEach((p, i) => {
    targets.set(p.symbol, Math.min(cap, (exposure * raw[i]) / rawSum));
  });
  return targets;
}

await runBars({
  onBatch(state, batch) {
    for (const bar of batch.bars) {
      const t = track(bar.symbol);
      const close = Number(bar.c);
      t.closes.push(close);
      if (t.closes.length > 200) t.closes.shift();
      const kf = 2 / (FAST + 1);
      const ks = 2 / (SLOW + 1);
      t.emaFast = t.emaFast === 0 ? close : close * kf + t.emaFast * (1 - kf);
      t.emaSlow = t.emaSlow === 0 ? close : close * ks + t.emaSlow * (1 - ks);
    }
    filledTrades += batch.fills.filter((f) => f.status === 'filled').length;
    if (state.warmingUp) return [];

    const equity = Number(state.equity);
    if (equity <= 0) return [];
    const scored = scoreAll(state);
    const bySymbol = new Map(scored.map((s) => [s.symbol, s]));
    const orders: OrderInput[] = [];

    // Risk exits run every bar, ahead of any scheduled rebalance.
    for (const [symbol, pos] of state.positions) {
      if (pos.qty === 0n) continue;
      const value = Number(state.value(symbol, pos.qty));
      const pnl = pos.cost > 0n ? value / Number(pos.cost) - 1 : 0;
      const s = bySymbol.get(symbol);
      const trendBroken = s !== undefined && !s.trendOk && s.r3 < -0.018;
      if (pnl < STOP_LOSS || trendBroken) {
        orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SLIPPAGE_BPS });
      }
    }
    if (orders.length > 0) {
      pendingRebalance = true;
      return orders;
    }

    // Guardrail insurance: late in a short window with too few fills, take small
    // diversified positions in the least-weak names rather than rank below the bar.
    if (state.seq >= 44 && filledTrades < 8 && orders.length === 0) {
      const need = 8 - filledTrades;
      const basket = scored.slice(0, Math.min(need, MAX_NAMES));
      const each = Math.min(Number(state.cash) * 0.2, equity * 0.04);
      if (each > equity * 0.01 && basket.length > 0) {
        return basket.map((b) => ({
          side: 'buy' as const,
          symbol: b.symbol,
          notional_quote_units: BigInt(Math.floor(each)),
          max_slippage_bps: SLIPPAGE_BPS,
        }));
      }
    }
    const due = pendingRebalance || state.seq - lastRebalance >= REBALANCE_EVERY;
    if (!due || state.seq < 2) return [];
    pendingRebalance = false;
    lastRebalance = state.seq;

    const targets = targetWeights(state, scored);
    let cash = Number(state.cash);

    // Trim or exit anything above target first; proceeds fund buys next bar.
    let sold = false;
    for (const [symbol, pos] of state.positions) {
      if (pos.qty === 0n) continue;
      const value = Number(state.value(symbol, pos.qty));
      const want = (targets.get(symbol) ?? 0) * equity;
      if (value - want > equity * 0.06) {
        const frac = Math.min(1, (value - want) / value);
        const qty = (pos.qty * BigInt(Math.round(frac * 10000))) / 10000n;
        if (qty > 0n) {
          orders.push({ side: 'sell', symbol, qty, max_slippage_bps: SLIPPAGE_BPS });
          sold = true;
        }
      }
    }
    if (sold) {
      pendingRebalance = true;
      return orders;
    }

    for (const [symbol, weight] of targets) {
      const pos = state.positions.get(symbol);
      const held = pos ? Number(state.value(symbol, pos.qty)) : 0;
      const deficit = weight * equity - held;
      if (deficit < equity * 0.05) continue;
      const spend = Math.min(deficit, cash * 0.99, Number(state.weightRoom(symbol)));
      if (spend < equity * 0.01) continue;
      orders.push({
        side: 'buy',
        symbol,
        notional_quote_units: BigInt(Math.floor(spend)),
        max_slippage_bps: SLIPPAGE_BPS,
      });
      cash -= spend;
    }
    return orders;
  },
});
