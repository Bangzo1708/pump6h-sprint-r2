// Pump.fun 6H paper sprint: selective momentum rotation.
//
// Protocol notes (agent-fun/replay/v2): the hello message carries caps and
// fees, each batch carries this slot's events plus fills for earlier orders,
// and we answer every batch with a list of orders. Orders decided on a slot
// fill a couple of slots later, so entries avoid vertical moves that are
// likely to slip away before the fill lands.
//
// Idea: only buy coins that already show broad, buy-led flow on a curve with
// real SOL behind it, size each ticket small (the harness also caps a buy at
// 1% of the coin's real reserve), rotate out quickly on a stop, a trailing
// give-back, or staleness, and never re-enter a mint. Everything is decided
// from slot numbers and event data only, so two runs agree byte for byte.
import { runBot } from './vendor/makefun-bot.ts';
import type { Batch, BotState, OrderInput } from './vendor/makefun-bot.ts';

const LAMPORTS = 1_000_000_000;
const MAX_TICKET_SOL = 0.09; // hard per-coin ticket cap
const MAX_EXPOSURE_SOL = 0.42; // total cost we are willing to carry at once
const MIN_TICKET_SOL = 0.02; // below this, fees eat the trade
const STOP_RATIO = 0.88; // sell everything at about -12%
const PARTIAL_RATIO = 1.25; // bank part of the position here
const PARTIAL_FRACTION = 0.45;
const TRAIL_ARM_RATIO = 1.2; // trailing exit arms once we have seen +20%
const TRAIL_GIVEBACK = 0.9; // ... and fires after giving back 10% from peak
const HARD_TAKE_RATIO = 1.8;
const STALE_SLOTS = 700; // a few minutes without progress is dead money
const MAX_HOLD_SLOTS = 1400; // rotation beats hope: free the slot
const MAX_ENTRIES = 42; // enough round trips for the guardrail, no churn
const FLOW_HALF_LIFE_SLOTS = 250; // decay for buy/sell flow memory

interface PricePoint {
  slot: number;
  price: number;
}

interface Coin {
  firstSlot: number;
  lastSlot: number;
  trades: number;
  buys: number;
  sells: number;
  decayBuySol: number;
  decaySellSol: number;
  lastFlowSlot: number;
  buyers: Set<string>;
  firstPrice: number;
  peakPrice: number;
  history: PricePoint[];
  entered: boolean;
}

interface Held {
  sinceSlot: number;
  peakRatio: number;
  partialDone: boolean;
}

const coins = new Map<string, Coin>();
const held = new Map<string, Held>();
let firstBatchSlot = -1;
let entriesMade = 0;

function priceOf(virtualQuote: bigint, virtualToken: bigint): number {
  if (virtualToken <= 0n) return 0;
  return Number(virtualQuote) / Number(virtualToken);
}

function coinFor(mint: string, slot: number, price: number): Coin {
  let coin = coins.get(mint);
  if (coin === undefined) {
    coin = {
      firstSlot: slot,
      lastSlot: slot,
      trades: 0,
      buys: 0,
      sells: 0,
      decayBuySol: 0,
      decaySellSol: 0,
      lastFlowSlot: slot,
      buyers: new Set<string>(),
      firstPrice: price,
      peakPrice: price,
      history: [],
      entered: false,
    };
    coins.set(mint, coin);
  }
  return coin;
}

// Fold this batch's events into per-coin flow/momentum memory and return the
// mints that actually traded, which are the only entry candidates: a coin
// that is not trading right now cannot be entered at a known price anyway.
function observe(batch: Batch): string[] {
  const traded: string[] = [];
  const seen = new Set<string>();
  for (const event of batch.events) {
    if (event.event === 'CreateEvent') {
      const price = priceOf(BigInt(event.virtual_quote_reserves), BigInt(event.virtual_token_reserves));
      coinFor(event.mint, event.slot, price);
      continue;
    }
    if (event.event !== 'TradeEvent') continue;
    const price = priceOf(BigInt(event.virtual_quote_reserves), BigInt(event.virtual_token_reserves));
    const coin = coinFor(event.mint, event.slot, price);
    const decay = Math.exp(-Math.max(0, event.slot - coin.lastFlowSlot) / FLOW_HALF_LIFE_SLOTS);
    coin.decayBuySol *= decay;
    coin.decaySellSol *= decay;
    coin.lastFlowSlot = event.slot;
    const sol = Number(BigInt(event.quote_amount || event.sol_amount)) / LAMPORTS;
    coin.trades += 1;
    coin.lastSlot = event.slot;
    if (event.is_buy) {
      coin.buys += 1;
      coin.decayBuySol += sol;
      coin.buyers.add(event.user);
    } else {
      coin.sells += 1;
      coin.decaySellSol += sol;
    }
    if (coin.firstPrice <= 0 && price > 0) coin.firstPrice = price;
    if (price > coin.peakPrice) coin.peakPrice = price;
    const lastPoint = coin.history[coin.history.length - 1];
    if (price > 0 && (lastPoint === undefined || event.slot - lastPoint.slot >= 5)) {
      coin.history.push({ slot: event.slot, price });
      while (coin.history.length > 2 && coin.history[0].slot < event.slot - 1500) coin.history.shift();
    }
    if (!seen.has(event.mint)) {
      seen.add(event.mint);
      traded.push(event.mint);
    }
  }
  return traded;
}

// Price roughly `lookback` slots ago: the recorded point closest to that
// target, or the oldest point when the coin is younger than the lookback.
function referencePrice(coin: Coin, slot: number, lookback: number): number {
  const target = slot - lookback;
  let best = 0;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (const point of coin.history) {
    const distance = Math.abs(point.slot - target);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = point.price;
    }
  }
  return best;
}

function pendingSides(state: BotState): Map<string, string> {
  const sides = new Map<string, string>();
  for (const pending of state.pending.values()) sides.set(pending.order.mint, pending.order.side);
  return sides;
}

// Estimated SOL back from selling the whole position into the curve now,
// after the curve fee. Constant-product: out = vQuote * tokens / (vToken + tokens).
function exitRatio(state: BotState, mint: string): number {
  const position = state.positions.get(mint);
  const curve = state.curves.get(mint);
  if (position === undefined || curve === undefined || position.cost_lamports <= 0n) return 1;
  const tokens = Number(position.token_amount);
  const virtualToken = Number(curve.virtual_token_reserves);
  const virtualQuote = Number(curve.virtual_quote_reserves);
  if (tokens <= 0 || virtualToken <= 0 || virtualQuote <= 0) return 1;
  const solOut = (virtualQuote * tokens) / (virtualToken + tokens);
  return (solOut * 0.9875) / Number(position.cost_lamports);
}

function exitOrders(state: BotState, batch: Batch, pending: Map<string, string>): OrderInput[] {
  const orders: OrderInput[] = [];
  for (const [mint, position] of state.positions) {
    let meta = held.get(mint);
    if (meta === undefined) {
      meta = { sinceSlot: batch.slot, peakRatio: 1, partialDone: false };
      held.set(mint, meta);
    }
    const ratio = exitRatio(state, mint);
    if (ratio > meta.peakRatio) meta.peakRatio = ratio;
    if (pending.get(mint) === 'sell') continue;
    const age = batch.slot - meta.sinceSlot;
    const coin = coins.get(mint);
    const flowReversed =
      coin !== undefined && age > 120 && coin.decaySellSol > coin.decayBuySol * 1.6 && ratio < 1.05;
    const sellAll =
      ratio <= STOP_RATIO ||
      ratio >= HARD_TAKE_RATIO ||
      (meta.peakRatio >= TRAIL_ARM_RATIO && ratio <= meta.peakRatio * TRAIL_GIVEBACK) ||
      age >= MAX_HOLD_SLOTS ||
      (age >= STALE_SLOTS && ratio < 1.02) ||
      (age >= 250 && ratio < 0.97) ||
      flowReversed;
    if (sellAll) {
      orders.push({
        side: 'sell',
        mint,
        token_amount: position.token_amount,
        max_slippage_bps: 2500,
      });
    } else if (!meta.partialDone && ratio >= PARTIAL_RATIO) {
      meta.partialDone = true;
      const part = (position.token_amount * 45n) / 100n;
      if (part > 0n) {
        orders.push({ side: 'sell', mint, token_amount: part, max_slippage_bps: 1500 });
      }
    }
  }
  // Forget meta for positions that are gone so a later fill starts clean.
  for (const mint of [...held.keys()]) {
    if (!state.positions.has(mint) && pending.get(mint) !== 'buy') held.delete(mint);
  }
  return orders;
}

interface Candidate {
  mint: string;
  score: number;
  ticketSol: number;
}

function entryCandidates(
  state: BotState,
  batch: Batch,
  traded: string[],
  pending: Map<string, string>,
  tier: number,
): Candidate[] {
  const loose = tier >= 1;
  const desperate = tier >= 2;
  const candidates: Candidate[] = [];
  for (const mint of traded) {
    const coin = coins.get(mint);
    const curve = state.curves.get(mint);
    if (coin === undefined || curve === undefined || curve.complete) continue;
    if (coin.entered || state.positions.has(mint) || pending.has(mint)) continue;
    const reserveSol = Number(curve.real_quote_reserves) / LAMPORTS;
    const maxBuySol = Number(state.maxBuyLamports(mint)) / LAMPORTS;
    const price = priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
    if (price <= 0 || coin.firstPrice <= 0) continue;
    const momentum = price / referencePrice(coin, batch.slot, 180) - 1;
    const fromStart = price / coin.firstPrice;
    const flowTotal = coin.decayBuySol + coin.decaySellSol;
    const buyFlow = flowTotal > 0 ? coin.decayBuySol / flowTotal : 0;
    const ageSlots = batch.slot - coin.firstSlot;

    // Guardrail-shaped filters: enough real reserve that a >=0.01 SOL round
    // trip fits under the 1%-of-reserve cap, broad buy-led flow, positive
    // but not vertical short momentum, and not already many multiples up.
    if (reserveSol < (desperate ? 3 : loose ? 4 : 6) || reserveSol > 40) continue;
    if (maxBuySol < MIN_TICKET_SOL) continue;
    if (coin.trades < (desperate ? 12 : loose ? 14 : 20)) continue;
    if (coin.buys < (desperate ? 9 : loose ? 11 : 16)) continue;
    if (coin.buyers.size < (desperate ? 6 : loose ? 8 : 12)) continue;
    if (buyFlow < (desperate ? 0.6 : loose ? 0.66 : 0.72)) continue;
    // Moderate fresh buy flow only: a climax burst (huge decayed buy volume)
    // is where late buyers get dumped on, so cap it as well as floor it.
    if (coin.decayBuySol < (desperate ? 0.25 : 0.4)) continue;
    if (coin.decayBuySol > (desperate ? 6 : loose ? 5 : 3.5)) continue;
    if (momentum < (desperate ? -0.05 : -0.03)) continue;
    if (momentum > (desperate ? 0.3 : loose ? 0.25 : 0.18)) continue;
    if (fromStart < (desperate ? 1.1 : 1.2) || fromStart > (desperate ? 4 : 3.5)) continue;
    if (ageSlots < (desperate ? 250 : 500)) continue;
    if (coin.sells > coin.buys * 0.6) continue;

    const score =
      buyFlow * 2 +
      Math.min(momentum, 0.4) * 1.5 +
      Math.min(coin.buyers.size, 30) / 60 +
      Math.min(reserveSol, 20) / 80 -
      Math.max(0, fromStart - 2.5) * 0.15;
    const wanted = 0.05 + Math.min(0.04, Math.max(0, score - 1.4) * 0.05);
    const ticketSol = Math.min(MAX_TICKET_SOL, wanted, maxBuySol * 0.92);
    if (ticketSol >= MIN_TICKET_SOL) candidates.push({ mint, score, ticketSol });
  }
  candidates.sort((a, b) => b.score - a.score || (a.mint < b.mint ? -1 : 1));
  return candidates;
}

await runBot({
  onBatch(state, batch) {
    if (firstBatchSlot < 0) firstBatchSlot = batch.slot;
    const traded = observe(batch);
    const pending = pendingSides(state);
    const orders = exitOrders(state, batch, pending);

    // Pace guard: the guardrail needs round trips on at least 20 coins and
    // the final window is 6 hours (roughly 100k slots at this chain's slot
    // rate), so track a 30-entry pace over that horizon and loosen the
    // entry filters in tiers when falling behind it, rather than finish
    // the window under the bar.
    const elapsed = batch.slot - firstBatchSlot;
    const paceTarget = 30 * Math.min(1, elapsed / 100000);
    const tier =
      elapsed <= 6000 || entriesMade >= paceTarget * 0.8
        ? 0
        : entriesMade < paceTarget * 0.55
          ? 2
          : 1;

    let exposureSol = 0;
    for (const position of state.positions.values()) {
      exposureSol += Number(position.cost_lamports) / LAMPORTS;
    }
    for (const pendingOrder of state.pending.values()) {
      if (pendingOrder.order.side === 'buy') {
        exposureSol += Number(BigInt(pendingOrder.order.quote_lamports)) / LAMPORTS;
      }
    }

    let room = state.hello.caps.max_open_positions - state.committedPositionCount();
    const freeCashSol = Number(state.freeCashLamports()) / LAMPORTS;
    let buysThisBatch = 0;
    for (const candidate of entryCandidates(state, batch, traded, pending, tier)) {
      if (room <= 0 || buysThisBatch >= 2 || entriesMade >= MAX_ENTRIES) break;
      if (orders.length >= state.hello.caps.max_orders_per_batch) break;
      const ticket = Math.min(candidate.ticketSol, MAX_EXPOSURE_SOL - exposureSol, freeCashSol - 0.01);
      if (ticket < MIN_TICKET_SOL) continue;
      const coin = coins.get(candidate.mint);
      if (coin !== undefined) coin.entered = true;
      entriesMade += 1;
      exposureSol += ticket;
      room -= 1;
      buysThisBatch += 1;
      orders.push({
        side: 'buy',
        mint: candidate.mint,
        quote_lamports: BigInt(Math.floor(ticket * LAMPORTS)),
        max_slippage_bps: 900,
      });
    }
    return orders;
  },
});
