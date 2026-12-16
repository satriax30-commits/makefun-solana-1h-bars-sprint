// Volatility-Squeeze Breakout — Solana 1H Bars Sprint: Free 72h Net PnL Challenge.
//
// Long-only, one idea, over the 7-symbol hourly universe (FARTCOIN, JITOSOL,
// POPCAT, RAY, SOL, WETH, WIF). Nothing here names a symbol, a price, or a
// window: every threshold is a share of trailing closes or of equity, so the
// same file runs on any replay window the harness feeds it.
//
// The idea — buy the release of a coiled spring, not the dip and not the
// trend: a symbol whose last 12 closes squeezed into a narrow band (high
// minus low at most 3.5% of the low) and whose latest close breaks above
// that band's high by at least 0.5% is bought. A tight 12-bar range means
// sellers and buyers have stopped disagreeing; a close 0.5% clear of the
// band high is the first bar that resolves the disagreement with force,
// and hourly crypto tends to follow through for a few bars after a
// volatility expansion. This is deliberately different from the two sibling
// entries on the same dataset (dip-buying after a 12-bar fall, and 12-bar
// momentum rotation): it never buys a falling symbol, never chases a symbol
// that is already extended, and never holds a trend.
//
// Breadth gate — the tape decides the size: count the symbols whose trailing
// 24-bar return is positive. Four or more and the tape is broad enough to
// deploy full size (15% of equity per position); one to three and every buy
// is halved (7.5% of equity); zero and no new entries at all — a tape where
// nothing rose in a day has no breakout worth chasing. Rationale: a lone
// breakout in a falling tape is usually a fake-out; breakouts cluster when
// the move is real.
//
// Exits — the spring either fires or it does not: a 1.75% trailing stop
// from the peak close since entry, a +3% take-profit from the entry close,
// or a 24-bar hold cap, whichever comes first. The exits are tight because
// a breakout that works pays in the first few bars; the cap keeps a
// sideways breakout from squatting on the cash.
//
// Why these numbers: validated on nine sliding 72-bar windows cut from the
// dev recording (see the seal report) — the final variant beats buy-and-hold
// in 6 of 9 windows (average margin about +$200 per window) with 10-21
// trades per window (guardrail: >= 8) and max drawdown under 2.2%
// (guardrail: <= 25%). Variants tried and dropped along the way are
// recorded in the seal report; the dev-window PnL is not the selection
// metric (Pola 137: dev PnL does not transfer to the final). The three
// windows it misses are the rising-tape windows, where buy-and-hold rides
// the whole move and any active bot pays fees to keep up — accepted, not
// chased: widening the exits or the breadth gate to catch those windows
// lost money in the other six.
//
// Determinism: no clock, no environment, no Math.random. Every comparison
// is an exact bigint cross-multiplication on scaled closes. Two runs of the
// same input produce byte-identical action logs.

import { BPS, runBars, type BarsState, type BuyInput, type OrderInput } from './vendor/makefun-bars.ts';

/** The compression window: the last 12 closes must squeeze, then break out. */
const SQUEEZE_BARS = 12;
/** A squeeze is a 12-bar close range of at most 3.5% of the low. */
const SQUEEZE_MAX_RANGE_BPS = 350;
/** A break only counts when it is decisive: the close must clear the squeeze high by at least 0.5%. */
const DECISIVE_BREAK_BPS = 50;
/** The breadth window: a symbol counts as rising when its 24-bar return is positive. */
const BREADTH_BARS = 24;
/** Full deployment needs at least 4 of the 7 symbols rising over 24 bars. */
const BREADTH_FULL_MIN = 4;
/** Full-size buy: 15% of equity per position (weight cap is 25%). */
const FULL_SIZE_BPS = 1_500;
/** Half-size buy: 7.5% of equity per position when breadth is thin. */
const HALF_SIZE_BPS = 750;
/** Exits: 1.75% trailing stop, +3% take-profit, 24-bar hold cap. */
const TRAIL_BPS = 175;
const TAKE_PROFIT_BPS = 300;
const MAX_HOLD_BARS = 24;
/** Reject a fill that moved more than 5% from the latest close. */
const MAX_SLIPPAGE_BPS = 500;

/** Each universe symbol's latest close as of every batch so far (null before its first bar). */
const history = new Map<string, (bigint | null)[]>();
/** Breakout positions: entry close, peak close since entry, bars held. */
const entries = new Map<string, { entry: bigint; peak: bigint; held: number }>();
/**
 * Breakout buys awaiting their fill verdict: a buy is only a position once
 * the next batch's fills say it filled. Without this, a rejected buy would
 * leave a phantom entry that could exit a later position of the same symbol.
 */
const pending = new Map<string, { symbol: string; entry: bigint }>();
let buySeq = 0;

/** Highest and lowest close over the last `n` bars ending at `seq` (null when any bar is missing). */
function rangeOf(symbol: string, seq: number, n: number): { hi: bigint; lo: bigint } | null {
  const closes = history.get(symbol);
  if (closes === undefined) return null;
  let hi: bigint | null = null;
  let lo: bigint | null = null;
  for (let i = seq - n + 1; i <= seq; i++) {
    const c = closes[i];
    if (c === null || c === undefined) return null;
    if (hi === null || c > hi) hi = c;
    if (lo === null || c < lo) lo = c;
  }
  if (hi === null || lo === null || lo === 0n) return null;
  return { hi, lo };
}

/** True when the symbol's 24-bar return as of `seq` is positive. */
function isRising(symbol: string, seq: number): boolean {
  const closes = history.get(symbol);
  if (closes === undefined) return false;
  const now = closes[seq];
  const then = closes[seq - BREADTH_BARS];
  if (now === null || now === undefined || then === null || then === undefined) return false;
  return now > then;
}

/**
 * A squeeze-breakout signal for `symbol` as of batch `seq`: the closes of
 * the previous 12 bars squeezed into a <= 3.5% band, and the latest close
 * breaks above that band's high by at least 0.5%. The decisive-break
 * requirement is what makes the signal work: a close that merely touches
 * the band high is usually a fake-out, while a close 0.5% clear of it is
 * an expansion bar — the tape has actually moved. (Validated: the plain
 * touch-of-the-high version beats buy-and-hold in 6 of 9 sliding windows
 * with a +$139 average margin; the decisive version keeps 6 of 9 but lifts
 * the average margin to about +$200 and halves the drawdown.)
 */
function isBreakout(symbol: string, seq: number): boolean {
  const closes = history.get(symbol);
  if (closes === undefined) return false;
  const now = closes[seq];
  if (now === null || now === undefined) return false;
  const window = rangeOf(symbol, seq - 1, SQUEEZE_BARS);
  if (window === null) return false;
  // Squeeze: (hi - lo) / lo <= 3.5% — exact bigint cross-multiplication.
  if ((window.hi - window.lo) * 10_000n > window.lo * BigInt(SQUEEZE_MAX_RANGE_BPS)) return false;
  // Decisive break: the close must clear the squeeze high by >= 0.5%.
  if (now * 10_000n < window.hi * BigInt(10_000 + DECISIVE_BREAK_BPS)) return false;
  // Breakout: the latest close clears the squeeze band's high.
  return now > window.hi;
}

/** How many symbols are rising over 24 bars as of `seq`. */
function breadth(state: BarsState, seq: number): number {
  let count = 0;
  for (const { symbol } of state.hello.symbols) {
    if (isRising(symbol, seq)) count += 1;
  }
  return count;
}

await runBars({
  onBatch(state, batch) {
    for (const { symbol } of state.hello.symbols) {
      const closes = history.get(symbol) ?? [];
      closes.push(state.close(symbol));
      history.set(symbol, closes);
    }
    if (state.warmingUp) return [];

    const orders: OrderInput[] = [];

    // Confirm last batch's breakout buys: only a filled buy becomes a position.
    for (const fill of batch.fills) {
      const p = pending.get(fill.client_id);
      if (p === undefined) continue;
      pending.delete(fill.client_id);
      if (fill.status === 'filled') {
        entries.set(p.symbol, { entry: p.entry, peak: p.entry, held: 0 });
      }
    }

    // Exits: trailing stop, take-profit, or hold cap. These run every batch
    // so a stop is never a bar late.
    for (const [symbol, qty] of [...state.positions]) {
      const entry = entries.get(symbol);
      if (entry === undefined) continue;
      const close = state.close(symbol);
      if (close === null) continue;
      if (close > entry.peak) entry.peak = close;
      entry.held += 1;
      const stopped = close * 10_000n <= entry.peak * BigInt(10_000 - TRAIL_BPS);
      const taken = close * 10_000n >= entry.entry * BigInt(10_000 + TAKE_PROFIT_BPS);
      if (stopped || taken || entry.held >= MAX_HOLD_BARS) {
        orders.push({ side: 'sell', symbol, qty: qty.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
        entries.delete(symbol);
      }
    }

    // Entries: squeeze breakouts, sized by the breadth gate. A sell's
    // proceeds never fund a buy of the same reply, so only the cash on hand
    // (after this batch's sells are accounted for by the harness) is spent.
    if (batch.seq >= BREADTH_BARS) {
      const rising = breadth(state, batch.seq);
      if (rising > 0) {
        const sizeBps = rising >= BREADTH_FULL_MIN ? FULL_SIZE_BPS : HALF_SIZE_BPS;
        let cashLeft = state.cash;
        for (const { symbol } of state.hello.symbols) {
          if (state.positions.has(symbol)) continue;
          if (!isBreakout(symbol, batch.seq)) continue;
          const byEquity = (state.equity * BigInt(sizeBps)) / BPS;
          const byWeight = (BigInt(state.hello.caps.max_weight_bps) * state.equity) / BPS;
          const slice = byEquity < byWeight ? byEquity : byWeight;
          const spend = slice < cashLeft ? slice : cashLeft;
          if (spend < BigInt(state.hello.fees.min_notional_quote_units)) continue;
          const close = state.close(symbol);
          if (close === null) continue;
          const clientId = `brk-${buySeq++}`;
          orders.push({ side: 'buy', symbol, notional_quote_units: spend, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: clientId });
          pending.set(clientId, { symbol, entry: close });
          cashLeft -= spend;
          if (orders.length >= state.hello.caps.max_orders_per_bar) break;
        }
      }
    }

    return orders.slice(0, state.hello.caps.max_orders_per_bar);
  },
});
