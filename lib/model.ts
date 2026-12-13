// Token Launch Radar v3 — model.
//
// Two fitted terms multiply into the board's implied value:
//   implied = value-if-launched x peer token odds
// * Value-if-launched: a Huber-robust size curve, log10(mcap) on log10(TVL) and
//   chain breadth, fitted on the 128 snapshot protocols that record a market cap.
// * Peer token odds: a ridge logistic model of "records a token" over the 518
//   protocols that could plausibly launch one (bridges, wrapped/staked forms and
//   CEX records set aside), from category peer rate, age, size, 7-day growth and
//   a version-marker flag. It is a peer-record rate, not a launch prediction.
//
// Every term was kept only after two held-out tests (5-fold cross-validation and
// a second, harder split: size extrapolation for value, walk-forward by listing
// date for odds). The validation numbers are recomputed from the snapshot on
// every run and shipped in data.js, so the dashboard shows this run's own
// evidence, ablations included — rejected terms are reported, not hidden.
// Rank ranges come from a seeded bootstrap; value bands are split-conformal
// quantiles of the cross-validation residuals. Everything is deterministic:
// same snapshot in, same bytes out.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export function parseSnapshot(text: string): Snapshot {
  const raw = JSON.parse(text) as Snapshot;
  if (!Array.isArray(raw.protocols) || !Array.isArray(raw.watchlist)) {
    throw new Error('snapshot: protocols/watchlist missing');
  }
  return raw;
}

// ---------- small numeric helpers (seeded, deterministic) ----------

function rng(seed: number): () => number {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled<T>(arr: T[], seed: number): T[] {
  const a = [...arr];
  const r = rng(seed);
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j]!, a[i]!];
  }
  return a;
}

const clip = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

function median(a: number[]): number {
  const b = [...a].sort((x, y) => x - y);
  const m = b.length >> 1;
  return b.length % 2 ? b[m]! : (b[m - 1]! + b[m]!) / 2;
}

function quantile(sortedAsc: number[], q: number): number {
  const i = clip(Math.floor(sortedAsc.length * q), 0, sortedAsc.length - 1);
  return sortedAsc[i]!;
}

/** Solve A x = b by Gauss-Jordan with partial pivoting (small dense systems). */
function solve(A: number[][], b: number[]): number[] {
  const k = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < k; c++) {
    let piv = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    [M[c], M[piv]] = [M[piv]!, M[c]!];
    for (let r = 0; r < k; r++) {
      if (r === c) continue;
      const f = M[r]![c]! / M[c]![c]!;
      for (let j = c; j <= k; j++) M[r]![j]! -= f * M[c]![j]!;
    }
  }
  return M.map((row, i) => row[k]! / row[i]!);
}

const dot = (x: number[], beta: number[]) => x.reduce((a, xi, i) => a + xi * beta[i]!, 0);

// ---------- protocol classification (the house watchlist rule, applied to all) ----------

/** Categories that are wrapped/staked/bridged forms of a token that already trades. */
const EXCLUDED_CATEGORIES = new Set([
  'Bridge', 'Canonical Bridge', 'Cross Chain Bridge', 'Liquid Staking',
  'Liquid Restaking', 'Restaked BTC', 'CEX',
]);
const NAME_WORD = /\b(wrapped|staked|staking)\b/i;
const VERSION_SUFFIX = / (v\d|2\.0)$/i;
const EXCHANGE_PREFIX = /^(binance|coinbase|bybit|kraken|bitget|okx|bitfinex|gemini)\b/i;

export const recordsToken = (p: SnapshotProtocol) => p.gecko_id !== null || p.symbol !== null;

/** Eligible for the board: records no token and is not a form of a traded token. */
export function isRankable(p: SnapshotProtocol): boolean {
  return !recordsToken(p)
    && !EXCLUDED_CATEGORIES.has(p.category ?? '')
    && !NAME_WORD.test(p.name)
    && !VERSION_SUFFIX.test(p.name)
    && !EXCHANGE_PREFIX.test(p.name);
}

/** Odds peer universe: every protocol that could plausibly launch its own token. */
const inOddsUniverse = (p: SnapshotProtocol) => !EXCLUDED_CATEGORIES.has(p.category ?? '');

// ---------- features ----------

const DAY = 86_400_000;

class Features {
  private maxAgeDays: number;
  private asOfMs: number;
  constructor(asOfMs: number) {
    this.asOfMs = asOfMs;
    // A null listed_at means DefiLlama tracked it before its records begin:
    // treat as the oldest cohort (listed 2021-01-01), never as missing-at-random.
    this.maxAgeDays = (asOfMs - Date.parse('2021-01-01T00:00:00Z')) / DAY;
  }
  ageYears(p: SnapshotProtocol): number {
    if (!p.listed_at) return this.maxAgeDays / 365;
    const days = (this.asOfMs - Date.parse(`${p.listed_at}T00:00:00Z`)) / DAY;
    return clip(days, 1, this.maxAgeDays) / 365;
  }
  logTvl = (p: SnapshotProtocol) => Math.log10(Math.max(p.tvl_usd, 1));
  chainBreadth = (p: SnapshotProtocol) => Math.log1p(p.chains.length);
  growth = (p: SnapshotProtocol) => clip(p.change_7d ?? 0, -50, 50) / 50;
  versionFlag = (p: SnapshotProtocol) => (VERSION_SUFFIX.test(p.name) ? 1 : 0);
}

// ---------- value model: Huber size curve ----------

type FeatFn = (p: SnapshotProtocol, f: Features) => number[];

const VALUE_FEATURES: Record<string, FeatFn> = {
  size: (p, f) => [1, f.logTvl(p)],
  sizeChains: (p, f) => [1, f.logTvl(p), f.chainBreadth(p)],
  sizeGrowth: (p, f) => [1, f.logTvl(p), f.growth(p)],
  sizeAge: (p, f) => [1, f.logTvl(p), Math.log10(Math.max(f.ageYears(p) * 365, 1))],
};

/** Huber IRLS linear fit; delta = 1.345 x MAD sigma, refit to convergence. */
function huberFit(rows: { x: number[]; y: number }[]): number[] {
  const k = rows[0]!.x.length;
  let beta = new Array(k).fill(0);
  beta[0] = median(rows.map((r) => r.y));
  for (let iter = 0; iter < 80; iter++) {
    const res = rows.map((r) => r.y - dot(r.x, beta));
    const delta = 1.345 * (median(res.map(Math.abs)) * 1.4826 || 0.1);
    const w = res.map((r) => (Math.abs(r) <= delta ? 1 : delta / Math.abs(r)));
    const A = Array.from({ length: k }, () => new Array(k).fill(0));
    const b = new Array(k).fill(0);
    rows.forEach((r, ri) => {
      for (let i = 0; i < k; i++) {
        b[i] += w[ri]! * r.x[i]! * r.y;
        for (let j = 0; j < k; j++) A[i]![j] += w[ri]! * r.x[i]! * r.x[j]!;
      }
    });
    for (let i = 0; i < k; i++) A[i]![i] += 1e-8;
    const next = solve(A, b);
    const shift = Math.max(...next.map((v, i) => Math.abs(v - beta[i]!)));
    beta = next;
    if (shift < 1e-10) break;
  }
  return beta;
}

interface ValueModel { beta: number[]; feat: FeatFn; peers: number }

function fitValue(peers: SnapshotProtocol[], f: Features, name = 'sizeChains'): ValueModel {
  const feat = VALUE_FEATURES[name]!;
  const beta = huberFit(peers.map((p) => ({ x: feat(p, f), y: Math.log10(p.mcap_usd!) })));
  return { beta, feat, peers: peers.length };
}

const valueLog10 = (m: ValueModel, p: SnapshotProtocol, f: Features) => dot(m.feat(p, f), m.beta);

/** Median multiplicative miss |actual/predicted| on a held-out set. */
function missFactor(predLog: number[], test: SnapshotProtocol[]): number {
  const errs = test.map((p, i) => Math.abs(Math.log10(p.mcap_usd!) - predLog[i]!));
  return Math.pow(10, median(errs));
}

interface ValueValidation {
  config: string;
  cvMiss: number;       // 5-fold cross-validation median miss factor
  extrapMiss: number;   // train on smallest 70% TVL, test on largest 30%
}

function validateValue(peers: SnapshotProtocol[], f: Features, name: string): ValueValidation {
  const idx = shuffled(peers.map((_, i) => i), 42);
  const errs: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const testI = idx.filter((_, i) => i % 5 === fold);
    const trainI = idx.filter((_, i) => i % 5 !== fold);
    const m = fitValue(trainI.map((i) => peers[i]!), f, name);
    for (const i of testI) errs.push(Math.abs(Math.log10(peers[i]!.mcap_usd!) - valueLog10(m, peers[i]!, f)));
  }
  const byTvl = [...peers].sort((a, b) => a.tvl_usd - b.tvl_usd);
  const cut = Math.floor(byTvl.length * 0.7);
  const m2 = fitValue(byTvl.slice(0, cut), f, name);
  const extrapMiss = missFactor(byTvl.slice(cut).map((p) => valueLog10(m2, p, f)), byTvl.slice(cut));
  return { config: name, cvMiss: Math.pow(10, median(errs)), extrapMiss };
}

/** Split-conformal factors from the chosen model's CV residuals. */
function conformalFactors(peers: SnapshotProtocol[], f: Features): { q50: number; q80: number } {
  const idx = shuffled(peers.map((_, i) => i), 42);
  const errs: number[] = [];
  for (let fold = 0; fold < 5; fold++) {
    const testI = idx.filter((_, i) => i % 5 === fold);
    const trainI = idx.filter((_, i) => i % 5 !== fold);
    const m = fitValue(trainI.map((i) => peers[i]!), f);
    for (const i of testI) errs.push(Math.abs(Math.log10(peers[i]!.mcap_usd!) - valueLog10(m, peers[i]!, f)));
  }
  errs.sort((a, b) => a - b);
  return { q50: Math.pow(10, quantile(errs, 0.5)), q80: Math.pow(10, quantile(errs, 0.8)) };
}

// ---------- odds model: ridge logistic on the peer record ----------

interface CategoryRates { rates: Map<string, number>; overall: number; counts: Map<string, number> }

const CAT_SHRINK = 20; // pseudo-counts pulling a category rate toward the overall rate

function categoryRates(train: SnapshotProtocol[]): CategoryRates {
  const agg = new Map<string, { n: number; pos: number }>();
  let pos = 0;
  for (const p of train) {
    const c = agg.get(p.category ?? '') ?? { n: 0, pos: 0 };
    c.n++; if (recordsToken(p)) { c.pos++; pos++; }
    agg.set(p.category ?? '', c);
  }
  const overall = pos / train.length;
  const rates = new Map<string, number>();
  const counts = new Map<string, number>();
  for (const [cat, v] of agg) {
    rates.set(cat, (v.pos + CAT_SHRINK * overall) / (v.n + CAT_SHRINK));
    counts.set(cat, v.n);
  }
  return { rates, overall, counts };
}

const ODDS_TERMS = ['category', 'age', 'size', 'growth', 'version'] as const;
type OddsTerm = (typeof ODDS_TERMS)[number];

function oddsFeatures(p: SnapshotProtocol, f: Features, cr: CategoryRates, terms: readonly OddsTerm[]): number[] {
  const rate = cr.rates.get(p.category ?? '') ?? cr.overall;
  const all: Record<OddsTerm, number> = {
    category: Math.log(rate / (1 - rate)),
    age: f.ageYears(p),
    size: f.logTvl(p) - 7.5,
    growth: f.growth(p),
    version: f.versionFlag(p),
  };
  return [1, ...terms.map((t) => all[t])];
}

interface OddsModel { beta: number[]; cr: CategoryRates; terms: readonly OddsTerm[]; peers: number }

const ODDS_RIDGE = 5;

function fitOdds(train: SnapshotProtocol[], f: Features, terms: readonly OddsTerm[] = ODDS_TERMS): OddsModel {
  const cr = categoryRates(train);
  const X = train.map((p) => oddsFeatures(p, f, cr, terms));
  const y = train.map((p) => (recordsToken(p) ? 1 : 0));
  const k = X[0]!.length;
  let beta = new Array(k).fill(0);
  for (let iter = 0; iter < 80; iter++) {
    const A = Array.from({ length: k }, () => new Array(k).fill(0));
    const g = new Array(k).fill(0);
    X.forEach((x, i) => {
      const pr = 1 / (1 + Math.exp(-clip(dot(x, beta), -30, 30)));
      const w = Math.max(pr * (1 - pr), 1e-6);
      for (let a = 0; a < k; a++) {
        g[a] += x[a]! * (y[i]! - pr);
        for (let b = 0; b < k; b++) A[a]![b] += w * x[a]! * x[b]!;
      }
    });
    for (let a = 1; a < k; a++) { A[a]![a] += ODDS_RIDGE; g[a] -= ODDS_RIDGE * beta[a]!; }
    const step = solve(A, g);
    beta = beta.map((v, i) => v + step[i]!);
    if (Math.max(...step.map(Math.abs)) < 1e-9) break;
  }
  return { beta, cr, terms, peers: train.length };
}

function oddsOf(m: OddsModel, p: SnapshotProtocol, f: Features): number {
  const z = dot(oddsFeatures(p, f, m.cr, m.terms), m.beta);
  return clip(1 / (1 + Math.exp(-clip(z, -30, 30))), 0.005, 0.98);
}

function aucBrier(pred: number[], test: SnapshotProtocol[]): { auc: number; brier: number } {
  const pos: number[] = [], neg: number[] = [];
  let sq = 0;
  test.forEach((p, i) => {
    const y = recordsToken(p) ? 1 : 0;
    (y ? pos : neg).push(pred[i]!);
    sq += (pred[i]! - y) ** 2;
  });
  let wins = 0;
  for (const a of pos) for (const b of neg) wins += a > b ? 1 : a === b ? 0.5 : 0;
  return { auc: wins / (pos.length * neg.length), brier: sq / test.length };
}

interface OddsValidation {
  config: string;
  cvAuc: number; cvBrier: number;
  wfAuc: number; wfBrier: number; wfN: number;
}

/** Two held-out tests: 5-fold CV, then walk-forward (train listed <=2025, test later). */
function validateOdds(universe: SnapshotProtocol[], f: Features, terms: readonly OddsTerm[], config: string): OddsValidation {
  const idx = shuffled(universe.map((_, i) => i), 7);
  const pred = new Array(universe.length).fill(0);
  for (let fold = 0; fold < 5; fold++) {
    const testI = idx.filter((_, i) => i % 5 === fold);
    const trainI = idx.filter((_, i) => i % 5 !== fold);
    const m = fitOdds(trainI.map((i) => universe[i]!), f, terms);
    for (const i of testI) pred[i] = oddsOf(m, universe[i]!, f);
  }
  const cv = aucBrier(pred, universe);
  const train = universe.filter((p) => !p.listed_at || p.listed_at <= '2025-01-01');
  const test = universe.filter((p) => p.listed_at && p.listed_at > '2025-01-01');
  const m = fitOdds(train, f, terms);
  const wf = aucBrier(test.map((p) => oddsOf(m, p, f)), test);
  return { config, cvAuc: cv.auc, cvBrier: cv.brier, wfAuc: wf.auc, wfBrier: wf.brier, wfN: test.length };
}

/** CV calibration bins: mean predicted vs observed token-record rate. */
function calibration(universe: SnapshotProtocol[], f: Features): { lo: number; hi: number; n: number; predicted: number; observed: number }[] {
  const idx = shuffled(universe.map((_, i) => i), 7);
  const pred = new Array(universe.length).fill(0);
  for (let fold = 0; fold < 5; fold++) {
    const testI = idx.filter((_, i) => i % 5 === fold);
    const trainI = idx.filter((_, i) => i % 5 !== fold);
    const m = fitOdds(trainI.map((i) => universe[i]!), f);
    for (const i of testI) pred[i] = oddsOf(m, universe[i]!, f);
  }
  const bins = [];
  for (let b = 0; b < 5; b++) {
    const lo = b / 5, hi = (b + 1) / 5;
    const inBin = universe.map((p, i) => ({ p, pr: pred[i]! })).filter(({ pr }) => pr >= lo && (b === 4 ? pr <= hi : pr < hi));
    if (!inBin.length) continue;
    bins.push({
      lo, hi, n: inBin.length,
      predicted: inBin.reduce((a, x) => a + x.pr, 0) / inBin.length,
      observed: inBin.filter((x) => recordsToken(x.p)).length / inBin.length,
    });
  }
  return bins;
}

// ---------- farm economics: costed, two scenarios, net per hour ----------

// Stated farmer profile and assumptions (shown on the dashboard, not hidden):
// $10,000 working capital for 26 weeks, one wallet, weekly activity. A future
// airdrop pool is modelled at 3% (conservative) and 8% (base) of the implied
// value. The farmer's share is pro-rata to capital against the points-eligible
// slice of TVL — only about a quarter of TVL typically farms points — lifted
// 1.5x for consistent weekly activity versus the passive median depositor.
const FARM = {
  capital: 10000,
  weeks: 26,
  activityLift: 1.5,
  eligibleTvlFraction: 0.25,
  poolConservative: 0.03,
  poolBase: 0.08,
  capitalApr: 0.06,
  farmThresholdPerHour: 25,
  marginalThresholdPerHour: 8,
};

const L2_CHAINS = new Set(['Base', 'Arbitrum', 'Optimism', 'Polygon', 'zkSync Era', 'Linea', 'Scroll', 'Blast', 'Mantle', 'Mode', 'Zora', 'Unichain', 'Soneium', 'Ink', 'Abstract', 'Berachain', 'Hyperliquid L1', 'Monad', 'MegaETH', 'Plasma', 'Sonic', 'Avalanche', 'BNB Chain', 'Gnosis', 'Celo', 'Fantom', 'Cronos', 'Kava', 'Metis', 'Boba', 'Fraxtal', 'Taiko', 'Manta', 'Sei', 'Solana', 'Sui', 'Aptos', 'TON', 'Tron', 'Near', 'Starknet', 'Fuel', 'Movement', 'Eclipse', 'Initia', 'Story', 'Corn', 'Bob', 'Kroma', 'opBNB', 'X Layer', 'World Chain', 'ApeChain', 'Lens', 'Zircuit', 'Swellchain', 'Shape', 'Gravity', 'Vana']);

/** Rough per-transaction gas in USD by home chain; Ethereum mainnet is the dear one. */
function gasPerTx(p: SnapshotProtocol): number {
  const home = p.chains[0] ?? 'Ethereum';
  if (home === 'Ethereum') return 14;
  if (home === 'Bitcoin') return 9;
  if (L2_CHAINS.has(home)) return 0.6;
  return 1.4;
}

export interface FarmEconomics {
  gasPerTx: number;
  txCount: number;
  gasCost: number;
  capitalCost: number;
  hours: number;
  evConservative: number;
  evBase: number;
  netPerHourConservative: number;
  netPerHourBase: number;
  verdict: 'FARM' | 'MARGINAL' | 'SKIP';
}

function farmEconomics(p: SnapshotProtocol, implied: number): FarmEconomics {
  const gas = gasPerTx(p);
  const txCount = 3 + FARM.weeks; // setup x3, then one weekly action
  const gasCost = gas * txCount;
  const capitalCost = FARM.capital * FARM.capitalApr * (FARM.weeks / 52);
  const hours = 1.5 + FARM.weeks * 0.5; // setup + 30 min weekly
  const share = (FARM.capital / (FARM.eligibleTvlFraction * p.tvl_usd + FARM.capital)) * FARM.activityLift;
  const ev = (pool: number) => implied * pool * share;
  const netPerHour = (pool: number) => (ev(pool) - gasCost - capitalCost) / hours;
  const base = netPerHour(FARM.poolBase);
  return {
    gasPerTx: gas, txCount, gasCost, capitalCost, hours,
    evConservative: ev(FARM.poolConservative), evBase: ev(FARM.poolBase),
    netPerHourConservative: netPerHour(FARM.poolConservative),
    netPerHourBase: base,
    verdict: base >= FARM.farmThresholdPerHour ? 'FARM' : base >= FARM.marginalThresholdPerHour ? 'MARGINAL' : 'SKIP',
  };
}

// ---------- farm steps: ten concrete, costed actions per protocol ----------

const usd = (n: number) => `$${Math.round(n).toLocaleString('en-US')}`;

/** Category verb: what the weekly action actually is on this kind of protocol. */
function categoryPlay(category: string): { deposit: string; weekly: string; watch: string } {
  switch (category) {
    case 'Dexs': return {
      deposit: 'provide liquidity in its deepest pool (stable pair first if offered)',
      weekly: 'rebalance the LP position and claim any fee or points accrual',
      watch: 'pool share and fee APR; exit pools whose TVL halves in a week' };
    case 'Lending': return {
      deposit: 'supply a blue-chip asset, then borrow a small stablecoin leg against it',
      weekly: 'top up collateral if health factor falls under 1.6 and record points',
      watch: 'borrow rate versus supply rate; never let the loop turn net-negative' };
    case 'CDP': case 'CDP Manager': return {
      deposit: 'open a vault with blue-chip collateral and mint a modest stablecoin amount',
      weekly: 'check collateral ratio and repay a slice to show repayment history',
      watch: 'liquidation price distance; keep the ratio above 200% at all times' };
    case 'Derivatives': case 'Options': case 'Options Vault': case 'Interest Rate Derivatives': case 'Synthetics': return {
      deposit: 'fund a margin account and place small, hedged trades to build volume history',
      weekly: 'trade one small hedged round-trip; volume history, not PnL, is the farm',
      watch: 'funding payments; close anything bleeding more than the gas it cost' };
    case 'RWA': case 'Onchain Capital Allocator': case 'Risk Curators': case 'Yield': case 'Yield Aggregator': case 'Basis Trading': case 'Collateral Markets': case 'Collateral Management': case 'Algo-Stables': case 'Dual-Token Stablecoin': case 'Stablecoin Issuer': case 'Stablecoin Wrapper': return {
      deposit: 'deposit into its flagship vault or curated strategy and hold the receipt token',
      weekly: 'compound yield back into the vault and log the share-price change',
      watch: 'vault strategy changes and curator notices; a silent strategy swap is an exit signal' };
    case 'Chain': return {
      deposit: 'bridge a working balance in and use two native apps (swap plus lend)',
      weekly: 'make one native transaction on a rotating app to spread activity',
      watch: 'bridge limits and sequencer status; keep the exit bridge route tested' };
    case 'Launchpad': return {
      deposit: 'register for its sale calendar and stake the minimum tier amount if required',
      weekly: 'enter one sale or complete the platform quest set for that week',
      watch: 'sale terms and lockups; never chase a tier your capital cannot hold' };
    case 'Privacy': return {
      deposit: 'make a small shielded deposit through its official interface only',
      weekly: 'repeat one small shielded transfer to build a usage history',
      watch: 'contract addresses against official docs; privacy tools attract clones' };
    case 'Payments': case 'Crypto Card Issuer': return {
      deposit: 'open the account, complete its verification, and route one real payment through it',
      weekly: 'make one genuine payment or top-up; manufactured volume is usually filtered',
      watch: 'fee schedule changes and regional availability of the product' };
    case 'Staking Pool': case 'Restaking': return {
      deposit: 'stake the supported asset and keep the liquid receipt in the same wallet',
      weekly: 'claim or restake rewards and record the points balance',
      watch: 'operator performance and slashing notices from the protocol' };
    default: return {
      deposit: 'make a first real deposit or trade through its official interface',
      weekly: 'repeat one genuine action and record any points or balance change',
      watch: 'official announcements for a points programme, snapshot or token hint' };
  }
}

function farmSteps(p: SnapshotProtocol, econ: FarmEconomics, implied: number): string[] {
  const play = categoryPlay(p.category ?? '');
  const home = p.chains[0] ?? 'its home chain';
  const breadth = p.chains.length > 1 ? ` It runs on ${p.chains.length} chains; start on ${home} and add one more chain in week 3 for breadth.` : '';
  const steps = [
    `Set up one dedicated wallet for ${p.name} and fund it with ${usd(FARM.capital)} of working capital plus a gas buffer; one wallet, used consistently, beats many thin ones. Budget 30 minutes, no protocol cost yet.`,
    `Verify the official app and contract addresses from the protocol's own docs before signing anything; bookmark them. Clone sites are the commonest way farmers lose the whole stake. 15 minutes.`,
    `Bridge or buy the deposit asset on ${home} (gas about ${usd(econ.gasPerTx)} per transaction there) and ${play.deposit} with roughly 80% of the capital, keeping 20% liquid for gas and top-ups.${breadth}`,
    `Record the starting state in a log: date, amount, position size, any points balance shown. This log is your evidence if a future snapshot or claim disputes your activity. 10 minutes.`,
    `Every week for ${FARM.weeks} weeks, ${play.weekly}. Each session is about 30 minutes and one transaction (about ${usd(econ.gasPerTx)} gas on ${home}); consistency across weeks is what points programmes usually reward.`,
    `Watch the risk line weekly: ${play.watch}. If TVL falls more than 40% from the ${usd(p.tvl_usd)} recorded in this snapshot, halve the position and reassess before adding more.`,
    `At week 8, review the economics against this board: modelled value ${usd(implied)}, base-case expected farm value ${usd(econ.evBase)} against ${usd(econ.gasCost + econ.capitalCost)} of gas and capital cost. Continue only if the protocol is still growing or holding TVL.`,
    `Do not sybil: no second wallet, no wash volume, no borrowed identity. Programmes routinely filter clusters, and one filtered wallet forfeits the whole farm, not just the extra accounts.`,
    `When a token or claim is announced, claim from the same wallet through the official claim page only, check the allocation against your log, and never sign a claim transaction from a link sent to you.`,
    `Exit plan: if no token, points programme or credible announcement appears within 6 months, withdraw, keep the log, and redeploy the capital to the next FARM verdict on this board. Capital idle in a dead farm earns nothing.`,
  ];
  return steps.map((s) => (s.length > 600 ? `${s.slice(0, 597)}...` : s));
}

// ---------- board assembly ----------

export interface BoardRow {
  slug: string;
  name: string;
  rank: number;
  implied_value_usd: number;
  farm_steps: string[];
}

export interface RadarRow {
  slug: string; name: string; category: string; chains: string[]; chainCount: number;
  tvl: number; change7d: number | null; ageYears: number; listedAt: string | null;
  watchlist: boolean; rank: number; rankLo: number; rankHi: number;
  valueIfLaunched: number; bandLo: number; bandHi: number;
  odds: number; implied: number; confidence: 'A' | 'B' | 'C'; categoryPeers: number;
  farm: FarmEconomics; steps: string[];
}

export interface RadarData {
  meta: Record<string, unknown>;
  validation: Record<string, unknown>;
  ledger: { ranked: number; excludedNoToken: number; tokenRecord: number; total: number };
  weeklyRoute: { slug: string; name: string; netPerHourBase: number; capital: number; hoursPerWeek: number }[];
  selfCheck: string[];
  rows: RadarRow[];
}

const BOOTSTRAP_RUNS = 240;

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const f = new Features(Date.parse(`${snapshot.as_of}T00:00:00Z`));
  const all = snapshot.protocols;
  const watch = new Set(snapshot.watchlist);
  const ranked = all.filter(isRankable);
  const excludedNoToken = all.filter((p) => !recordsToken(p) && !isRankable(p)).length;
  const tokenRecord = all.filter(recordsToken).length;
  const valuePeers = all.filter((p) => (p.mcap_usd ?? 0) > 0);
  const oddsUniverse = all.filter(inOddsUniverse);

  // Fit the shipped models on all peers; validate every term held-out, twice.
  const valueModel = fitValue(valuePeers, f);
  const oddsModel = fitOdds(oddsUniverse, f);
  const conformal = conformalFactors(valuePeers, f);
  const valueAblations = ['size', 'sizeChains', 'sizeGrowth', 'sizeAge'].map((n) => validateValue(valuePeers, f, n));
  const oddsFull = validateOdds(oddsUniverse, f, ODDS_TERMS, 'full');
  const oddsAblations = ODDS_TERMS.map((drop) =>
    validateOdds(oddsUniverse, f, ODDS_TERMS.filter((t) => t !== drop), `drop-${drop}`));
  const oddsCatOnly = validateOdds(oddsUniverse, f, ['category'], 'category-only');
  const oddsConstant = validateOdds(oddsUniverse, f, [], 'constant');

  const scored = ranked.map((p) => {
    const value = Math.pow(10, valueLog10(valueModel, p, f));
    const odds = oddsOf(oddsModel, p, f);
    return { p, value, odds, implied: value * odds };
  }).sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : 1));

  // Bootstrap rank ranges: resample both peer sets, refit, re-rank the board.
  const bootRanks = new Map<string, number[]>(scored.map((s) => [s.p.slug, []]));
  const bootImplied = new Map<string, number[]>(scored.map((s) => [s.p.slug, []]));
  const rand = rng(20261214);
  for (let b = 0; b < BOOTSTRAP_RUNS; b++) {
    const vSample = Array.from({ length: valuePeers.length }, () => valuePeers[Math.floor(rand() * valuePeers.length)]!);
    const oSample = Array.from({ length: oddsUniverse.length }, () => oddsUniverse[Math.floor(rand() * oddsUniverse.length)]!);
    const vm = fitValue(vSample, f);
    const om = fitOdds(oSample, f);
    const boot = scored.map((s) => ({
      slug: s.p.slug,
      implied: Math.pow(10, valueLog10(vm, s.p, f)) * oddsOf(om, s.p, f),
    })).sort((a, b2) => b2.implied - a.implied);
    boot.forEach((row, i) => {
      bootRanks.get(row.slug)!.push(i + 1);
      bootImplied.get(row.slug)!.push(row.implied);
    });
  }

  const rows: RadarRow[] = scored.map((s, i) => {
    const ranks = [...bootRanks.get(s.p.slug)!].sort((a, b) => a - b);
    const rankLo = quantile(ranks, 0.1);
    const rankHi = quantile(ranks, 0.9);
    const categoryPeers = oddsModel.cr.counts.get(s.p.category ?? '') ?? 0;
    const width = rankHi - rankLo;
    const confidence: RadarRow['confidence'] =
      categoryPeers >= 25 && width <= 40 ? 'A' : categoryPeers >= 10 && width <= 90 ? 'B' : 'C';
    const farm = farmEconomics(s.p, s.implied);
    return {
      slug: s.p.slug, name: s.p.name, category: s.p.category ?? 'Uncategorised',
      chains: s.p.chains, chainCount: s.p.chains.length,
      tvl: s.p.tvl_usd, change7d: s.p.change_7d, ageYears: f.ageYears(s.p), listedAt: s.p.listed_at,
      watchlist: watch.has(s.p.slug), rank: i + 1, rankLo, rankHi,
      valueIfLaunched: s.value, bandLo: s.value / conformal.q80, bandHi: s.value * conformal.q80,
      odds: s.odds, implied: s.implied, confidence, categoryPeers,
      farm, steps: farmSteps(s.p, farm, s.implied),
    };
  });

  // Board rows: whole dollars, never rising as rank ascends.
  let ceiling = Number.POSITIVE_INFINITY;
  const board: BoardRow[] = rows.map((r) => {
    const value = Math.max(1, Math.min(Math.round(r.implied), ceiling));
    ceiling = value;
    return { slug: r.slug, name: r.name, rank: r.rank, implied_value_usd: value, farm_steps: r.steps };
  });

  const weeklyRoute = rows
    .filter((r) => r.farm.verdict !== 'SKIP')
    .sort((a, b) => b.farm.netPerHourBase - a.farm.netPerHourBase)
    .slice(0, 6)
    .map((r) => ({ slug: r.slug, name: r.name, netPerHourBase: r.farm.netPerHourBase, capital: FARM.capital, hoursPerWeek: 0.5 }));

  const selfCheck = [
    `${all.length} protocols accounted: ${rows.length} ranked + ${excludedNoToken} no-token set aside by rule + ${tokenRecord} recording a token`,
    `watchlist coverage ${snapshot.watchlist.filter((slug) => rows.some((r) => r.slug === slug)).length}/${snapshot.watchlist.length}`,
    `ranks 1..${rows.length} each once, implied value never rises as rank ascends`,
    `every row carries ${rows[0]!.steps.length} costed farm steps`,
    `odds held-out AUC ${oddsFull.cvAuc.toFixed(3)} / Brier ${oddsFull.cvBrier.toFixed(3)} (5-fold), walk-forward AUC ${oddsFull.wfAuc.toFixed(3)}`,
    `value held-out median miss x${valueAblations[1]!.cvMiss.toFixed(2)} (5-fold), x${valueAblations[1]!.extrapMiss.toFixed(2)} (size extrapolation)`,
    `deterministic: seeded bootstrap (${BOOTSTRAP_RUNS} runs), no network, no clock reads`,
  ];

  const radar: RadarData = {
    meta: {
      asOf: snapshot.as_of, source: snapshot.source, floorUsd: snapshot.floor_usd,
      total: all.length, ranked: rows.length, watchlist: snapshot.watchlist.length,
      valuePeers: valuePeers.length, oddsPeers: oddsUniverse.length,
      valueBeta: valueModel.beta, oddsBeta: oddsModel.beta, oddsTerms: [...ODDS_TERMS],
      conformal, farm: FARM, bootstrapRuns: BOOTSTRAP_RUNS,
    },
    validation: {
      value: valueAblations, oddsFull, oddsAblations, oddsCatOnly, oddsConstant,
      calibration: calibration(oddsUniverse, f),
    },
    ledger: { ranked: rows.length, excludedNoToken, tokenRecord, total: all.length },
    weeklyRoute, selfCheck, rows,
  };
  return { board, radar };
}

/** Gate-shape check, mirroring the scorer's board rules; null means pass. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `rows ${board.length} outside 100..4000`;
  const slugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seen = new Set<string>();
  const ranks = new Set<number>();
  let prev = Number.POSITIVE_INFINITY;
  const byRank = [...board].sort((a, b) => a.rank - b.rank);
  for (const row of byRank) {
    if (!slugs.has(row.slug)) return `slug ${row.slug} not in snapshot`;
    if (seen.has(row.slug)) return `slug ${row.slug} repeated`;
    seen.add(row.slug);
    if (ranks.has(row.rank) || row.rank < 1 || row.rank > board.length) return `rank ${row.rank} invalid`;
    ranks.add(row.rank);
    if (!Number.isInteger(row.implied_value_usd) || row.implied_value_usd < 1) return `value invalid at ${row.slug}`;
    if (row.implied_value_usd > prev) return `value rises at rank ${row.rank}`;
    prev = row.implied_value_usd;
    if (row.farm_steps.length < 3 || row.farm_steps.length > 12) return `farm steps count at ${row.slug}`;
    for (const step of row.farm_steps) {
      const t = step.trim();
      if (t.length < 20 || t.length > 600) return `farm step length ${t.length} at ${row.slug}`;
    }
  }
  for (const slug of snapshot.watchlist) if (!seen.has(slug)) return `watchlist slug ${slug} missing`;
  return null;
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR = ${JSON.stringify(radar)};\n`;
}
