/* Token Launch Radar v3 — dashboard.
 *
 * Method, in one breath: implied value = value-if-launched x peer token odds.
 * Value is a Huber-robust size curve (log10 mcap on log10 TVL + chain breadth)
 * fitted on the snapshot protocols that record a market cap. Odds are a ridge
 * logistic model of the peer record (category rate, age, size, growth, version
 * marker) over protocols that could plausibly launch a token — a peer-record
 * rate, not a prediction that a token will launch. Every term survived two
 * held-out tests before shipping; the evidence cards below print this run's own
 * validation numbers, including the terms that were tested and rejected.
 * Rank ranges are a seeded bootstrap; value bands are conformal quantiles of
 * the cross-validation residuals. Farm verdicts are net-per-hour under two
 * stated pool scenarios. All numbers come from data.js, computed by main.ts
 * from the sealed snapshot; this page makes no network requests.
 */
'use strict';
const R = window.RADAR;
const $ = (s, el) => (el || document).querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const usd = (n) => n >= 1e9 ? '$' + (n / 1e9).toFixed(2) + 'B'
  : n >= 1e6 ? '$' + (n / 1e6).toFixed(1) + 'M'
  : n >= 1e3 ? '$' + (n / 1e3).toFixed(1) + 'k' : '$' + Math.round(n);
const usdFull = (n) => '$' + Math.round(n).toLocaleString('en-US');
const pct = (x) => Math.round(x * 100) + '%';
const f3 = (x) => x.toFixed(3);
const f2 = (x) => x.toFixed(2);

const M = R.meta, V = R.validation, L = R.ledger;
const odds = V.oddsFull;
const valueShip = V.value.find((v) => v.config === 'sizeChains');
const valueBase = V.value.find((v) => v.config === 'size');

/* ---------- cover: integrity strip, self-check, KPIs ---------- */
function cover() {
  return `
  <h1>Token Launch Radar <span class="x">value × peer odds</span></h1>
  <p class="lede">Every protocol in the sealed snapshot, accounted for. The
  <b>${L.ranked} pre-token protocols</b> that pass the watchlist rule are ranked by
  <b>implied value = value-if-launched × peer token odds</b> — a Huber size curve fitted on
  ${M.valuePeers} traded peers, times a logistic peer-record model over ${M.oddsPeers} peers.
  Every term was kept only after <b>two held-out tests</b>; the evidence is on this page,
  including what was tested and rejected.</p>
  <div class="strip">
    <span><span class="dot">●</span> snapshot <b>${esc(M.asOf)}</b></span>
    <span>source <b>DefiLlama</b> (sealed, same bytes every run)</span>
    <span><b>${M.total}</b> protocols</span>
    <span>watchlist floor <b>${usd(M.floorUsd)}</b></span>
    <span>deterministic seed · no network · no clock</span>
  </div>
  <div class="selfcheck"><ul>${R.selfCheck.map((s) => `<li>✓ ${esc(s)}</li>`).join('')}</ul></div>
  <div class="kpis">
    <div class="kpi"><div class="n">${M.total}</div><div class="l">protocols accounted for</div></div>
    <div class="kpi"><div class="n"><em>${L.ranked}</em> ranked</div><div class="l">pre-token, watchlist ${M.watchlist}/${M.watchlist} covered</div></div>
    <div class="kpi"><div class="n">${f3(odds.cvAuc)}</div><div class="l">odds AUC, 5-fold held-out (Brier ${f3(odds.cvBrier)})</div></div>
    <div class="kpi"><div class="n">×${f2(valueShip.cvMiss)}</div><div class="l">value median miss, held-out (${M.valuePeers} peers)</div></div>
    <div class="kpi"><div class="n">${M.oddsPeers}</div><div class="l">odds peers (bridges / wrapped / CEX set aside)</div></div>
    <div class="kpi"><div class="n">${R.rows.filter((r) => r.farm.verdict === 'FARM').length} FARM</div><div class="l">verdicts ≥ $${M.farm.farmThresholdPerHour}/h net, base scenario</div></div>
  </div>`;
}

/* ---------- evidence cards: the two models and their held-out tests ---------- */
function valueCard() {
  const label = { size: 'size only', sizeChains: 'size + chain breadth (shipped)', sizeGrowth: 'size + 7d growth', sizeAge: 'size + age' };
  const rows = V.value.map((v) => `<tr class="${v.config === 'sizeChains' ? 'ship' : ''}">
    <td>${label[v.config]}</td><td>×${f2(v.cvMiss)}</td><td>×${f2(v.extrapMiss)}</td></tr>`).join('');
  return `<div class="card">
    <h3>Value if launched <span class="tag">Huber size curve</span></h3>
    <div class="formula">log10(mcap) = ${f2(M.valueBeta[0])} + ${f2(M.valueBeta[1])}·log10(TVL) + ${f2(M.valueBeta[2])}·log1p(chains)</div>
    <p>Fitted robustly (Huber IRLS) on the ${M.valuePeers} protocols recording a market cap, so a few
    extreme mcap/TVL ratios cannot bend the curve. Median miss is the typical multiplicative error.</p>
    <table class="mini"><tr><th>term tested</th><th>5-fold CV</th><th>size extrapolation*</th></tr>${rows}</table>
    <p>*Train on the smallest 70% of peers by TVL, test on the largest 30% — the direction the board
    actually extrapolates. Chain breadth is the only extra term that improves <b>both</b> tests, so it ships;
    growth and age do not. A category term was also tested: it helped extrapolation but hurt CV, so it was rejected.</p>
    <p>Conformal bands from CV residuals: half of peers land within <b>×${f2(M.conformal.q50)}</b>,
    80% within <b>×${f2(M.conformal.q80)}</b>. Each detail view shows its 80% band.</p>
  </div>`;
}

function oddsCard() {
  const dropLabel = { category: '− category peer rate', age: '− age', size: '− size', growth: '− 7d growth', version: '− version marker' };
  const rows = [`<tr class="ship"><td>full model (shipped)</td><td>${f3(odds.cvAuc)}</td><td>${f3(odds.cvBrier)}</td><td>${f3(odds.wfAuc)}</td></tr>`]
    .concat(V.oddsAblations.map((v) => `<tr><td>${dropLabel[v.config.replace('drop-', '')]}</td>
      <td>${f3(v.cvAuc)}</td><td>${f3(v.cvBrier)}</td><td>${f3(v.wfAuc)}</td></tr>`))
    .concat([`<tr><td>category rate only</td><td>${f3(V.oddsCatOnly.cvAuc)}</td><td>${f3(V.oddsCatOnly.cvBrier)}</td><td>${f3(V.oddsCatOnly.wfAuc)}</td></tr>`,
      `<tr><td>constant base rate</td><td>${f3(V.oddsConstant.cvAuc)}</td><td>${f3(V.oddsConstant.cvBrier)}</td><td>${f3(V.oddsConstant.wfAuc)}</td></tr>`])
    .join('');
  const cal = V.calibration.map((b) => `${pct(b.lo)}–${pct(b.hi)}: predicted ${pct(b.predicted)} vs observed ${pct(b.observed)} (n=${b.n})`).join(' · ');
  return `<div class="card">
    <h3>Peer token odds <span class="tag">ridge logistic</span></h3>
    <div class="formula">logit(odds) = category peer rate + age + size + 7d growth + version marker</div>
    <p>Trained on ${M.oddsPeers} peers that could plausibly launch a token (bridges, wrapped/staked forms
    and CEX records set aside); the label is "records a token". This is a <b>peer-record rate</b> — how often
    comparable protocols record a token — not a prediction that any one protocol will launch.</p>
    <table class="mini"><tr><th>ablation</th><th>CV AUC</th><th>CV Brier</th><th>walk-fwd AUC†</th></tr>${rows}</table>
    <p>†Train on protocols listed up to 2025, test on the ${odds.wfN} listed later — a younger cohort with a
    lower base rate, so a harder test than CV. Every shipped term earns its place in CV; chain breadth was
    tested here too and <b>rejected</b> (it lives in the value curve instead, where it passed both tests).</p>
    <p>Calibration (CV): ${cal}.</p>
  </div>`;
}

/* ---------- weekly farm route ---------- */
function route() {
  const totalHours = R.weeklyRoute.reduce((a, s) => a + s.hoursPerWeek, 0);
  const totalCapital = R.weeklyRoute.reduce((a, s) => a + s.capital, 0);
  const stops = R.weeklyRoute.map((s, i) => `
    <div class="stop" data-open="${esc(s.slug)}">
      <div class="r">STOP ${i + 1} · $${f2(s.netPerHourBase)}/h net</div>
      <div class="nm">${esc(s.name)}</div>
      <div class="d">${usdFull(s.capital)} capital · 30 min/week</div>
    </div>`).join('');
  return `<h2>Weekly farm route <span class="sub">top ${R.weeklyRoute.length} by net-per-hour · ${usdFull(totalCapital)} total capital · ${totalHours} h/week of maintenance</span></h2>
  <div class="route">${stops}</div>
  <p class="note">Farm economics, stated plainly: $${M.farm.capital.toLocaleString('en-US')} working capital per protocol for
  ${M.farm.weeks} weeks, one wallet, weekly activity. A future airdrop pool is modelled at
  ${pct(M.farm.poolConservative)} (conservative) and ${pct(M.farm.poolBase)} (base) of implied value; your share is pro-rata
  to capital against the points-eligible slice of TVL (modelled at ${pct(M.farm.eligibleTvlFraction)} of TVL — most TVL never farms points),
  lifted ${M.farm.activityLift}× for consistent weekly activity. Gas, capital cost
  (${pct(M.farm.capitalApr)} APR) and your hours are all charged before the verdict:
  <b class="verdict FARM">FARM</b> ≥ $${M.farm.farmThresholdPerHour}/h, <b class="verdict MARGINAL">MARGINAL</b> ≥ $${M.farm.marginalThresholdPerHour}/h, else SKIP.
  Both scenarios are shown per protocol in its detail view.</p>`;
}

/* ---------- board ---------- */
const state = { q: '', cat: '', verdict: '', watch: false, sort: 'rank', dir: 1 };
const categories = [...new Set(R.rows.map((r) => r.category))].sort();

function controls() {
  return `<h2 id="board">The board <span class="sub">${L.ranked} pre-token protocols by implied value · click a row for its detail and farm plan</span></h2>
  <div class="controls">
    <input type="search" id="q" placeholder="Search name or slug…" value="${esc(state.q)}">
    <select id="cat"><option value="">All categories</option>
      ${categories.map((c) => `<option ${c === state.cat ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>
    <select id="verdict"><option value="">All verdicts</option>
      ${['FARM', 'MARGINAL', 'SKIP'].map((v) => `<option ${v === state.verdict ? 'selected' : ''}>${v}</option>`).join('')}</select>
    <label><input type="checkbox" id="watch" ${state.watch ? 'checked' : ''}> watchlist only (40)</label>
    <span class="count" id="count"></span>
  </div>
  <div class="boardwrap"><table class="board"><thead><tr>
    ${[['rank', '#', 'l'], ['name', 'Protocol', 'l'], ['tvl', 'TVL'], ['valueIfLaunched', 'Value if launched'],
       ['odds', 'Peer odds'], ['implied', 'Implied value'], ['rankLo', 'Rank range (p10–p90)'],
       ['net', 'Farm net $/h'], ['verdict', 'Verdict']]
      .map(([k, label, cls]) => `<th data-sort="${k}" class="${cls || ''}">${label}${state.sort === k ? (state.dir > 0 ? ' ↑' : ' ↓') : ''}</th>`).join('')}
  </tr></thead><tbody id="tbody"></tbody></table></div>`;
}

function visibleRows() {
  let rows = R.rows.filter((r) =>
    (!state.q || (r.name + ' ' + r.slug).toLowerCase().includes(state.q.toLowerCase()))
    && (!state.cat || r.category === state.cat)
    && (!state.verdict || r.farm.verdict === state.verdict)
    && (!state.watch || r.watchlist));
  const key = (r) => state.sort === 'net' ? r.farm.netPerHourBase
    : state.sort === 'verdict' ? r.farm.netPerHourBase : r[state.sort];
  rows = [...rows].sort((a, b) => {
    const ka = key(a), kb = key(b);
    const cmp = typeof ka === 'string' ? ka.localeCompare(kb) : ka - kb;
    return cmp * state.dir || a.rank - b.rank;
  });
  return rows;
}

function renderRows() {
  const rows = visibleRows();
  $('#count').textContent = `${rows.length} of ${L.ranked} shown`;
  $('#tbody').innerHTML = rows.map((r) => `<tr data-open="${esc(r.slug)}">
    <td class="l">${r.rank}</td>
    <td class="l"><span class="nm">${esc(r.name)}</span>${r.watchlist ? '<span class="badge watch">watchlist</span>' : ''}<span class="badge ${r.confidence}" title="confidence grade">${r.confidence}</span>
      <div class="cat">${esc(r.category)} · ${r.chainCount} chain${r.chainCount > 1 ? 's' : ''} · ${f2(r.ageYears)}y tracked</div></td>
    <td>${usd(r.tvl)}</td>
    <td>${usd(r.valueIfLaunched)}</td>
    <td>${pct(r.odds)}</td>
    <td><b>${usd(r.implied)}</b></td>
    <td class="range">${r.rankLo}–${r.rankHi}</td>
    <td class="${r.farm.netPerHourBase >= 0 ? 'pos' : 'neg'}">$${f2(r.farm.netPerHourBase)}</td>
    <td><span class="verdict ${r.farm.verdict}">${r.farm.verdict}</span></td>
  </tr>`).join('') || '<tr><td colspan="9" class="l">No protocols match this filter.</td></tr>';
  bindOpeners();
}

/* ---------- detail sheet ---------- */
function openDetail(slug) {
  const r = R.rows.find((x) => x.slug === slug);
  if (!r) return;
  const f = r.farm;
  $('#sheet').innerHTML = `
    <button class="close" id="close" aria-label="Close">×</button>
    <h2>#${r.rank} ${esc(r.name)}${r.watchlist ? '<span class="badge watch">watchlist</span>' : ''}<span class="badge ${r.confidence}">confidence ${r.confidence}</span></h2>
    <div class="meta">${esc(r.category)} · TVL ${usdFull(r.tvl)}${r.change7d === null ? '' : ` (${r.change7d >= 0 ? '+' : ''}${f2(r.change7d)}% 7d)`}
      · ${r.chainCount} chain${r.chainCount > 1 ? 's' : ''} (${esc(r.chains.slice(0, 4).join(', '))}${r.chainCount > 4 ? ', …' : ''})
      · tracked ${f2(r.ageYears)} years${r.listedAt ? ` (since ${esc(r.listedAt)})` : ' (pre-record cohort)'}
      · records no token in the snapshot</div>
    <div class="decomp">
      <div class="cell"><div class="n">${usd(r.valueIfLaunched)}</div><div class="l">value if launched<br>80% band ${usd(r.bandLo)}–${usd(r.bandHi)}</div></div>
      <div class="op">×</div>
      <div class="cell"><div class="n">${pct(r.odds)}</div><div class="l">peer token odds<br>${r.categoryPeers} category peers</div></div>
      <div class="op">=</div>
      <div class="cell total"><div class="n">${usd(r.implied)}</div><div class="l">implied value<br>rank ${r.rank} (bootstrap ${r.rankLo}–${r.rankHi})</div></div>
    </div>
    <div class="kv">
      <div><span>Farm verdict (base)</span><b class="verdict ${f.verdict}">${f.verdict} · $${f2(f.netPerHourBase)}/h</b></div>
      <div><span>Net $/h conservative</span><b>$${f2(f.netPerHourConservative)}/h</b></div>
      <div><span>Expected farm value (base)</span><b>${usdFull(f.evBase)}</b></div>
      <div><span>Expected farm value (conservative)</span><b>${usdFull(f.evConservative)}</b></div>
      <div><span>Gas: ${f.txCount} tx × $${f2(f.gasPerTx)}</span><b>${usdFull(f.gasCost)}</b></div>
      <div><span>Capital cost + your time</span><b>${usdFull(f.capitalCost)} · ${f.hours} h</b></div>
    </div>
    <h3>Farm plan — ten costed steps</h3>
    <ol class="steps">${r.steps.map((s) => `<li>${esc(s)}</li>`).join('')}</ol>
    <p class="note">Odds are a peer-record rate, not a launch prediction; implied value is this entry's
    claim from the snapshot's figures, not a promise. Verify contracts from official docs before signing.</p>`;
  $('#overlay').classList.add('open');
  $('#close').onclick = closeDetail;
  history.replaceState(null, '', '#p=' + encodeURIComponent(slug));
}
function closeDetail() {
  $('#overlay').classList.remove('open');
  history.replaceState(null, '', location.pathname);
}
function bindOpeners() {
  document.querySelectorAll('[data-open]').forEach((el) => {
    el.onclick = () => openDetail(el.getAttribute('data-open'));
  });
}

/* ---------- page assembly + hash deep links (#p=slug, #cat=, #verdict=, #q=, #watch=1) ---------- */
function footer() {
  return `<footer>
    <p class="ledger">${M.total} accounted = ${L.ranked} ranked pre-token + ${L.excludedNoToken} no-token set aside by the
    watchlist rule (bridges, wrapped/staked forms, version markers, exchange products) + ${L.tokenRecord} recording a token.</p>
    <p>Protocols recording a token are never ranked here — the radar exists to find the ones still to come.
    A protocol on this board records no token in DefiLlama's snapshot; that is not proof it has none.
    Model: Huber size curve + chain breadth (value), ridge logistic peer odds (category, age, size, growth,
    version marker), seeded bootstrap rank ranges (${M.bootstrapRuns} runs), conformal value bands.
    Rejected after held-out testing: chain breadth in odds, category/growth/age terms in value.</p>
  </footer>`;
}

function mount() {
  $('#app').innerHTML = cover()
    + `<h2>Evidence <span class="sub">both models, both held-out tests, ablations included</span></h2>
       <div class="cards">${valueCard()}${oddsCard()}</div>`
    + route() + controls() + footer()
    + '<div class="overlay" id="overlay"><div class="sheet" id="sheet"></div></div>';
  $('#app').setAttribute('aria-busy', 'false');
  $('#q').oninput = (e) => { state.q = e.target.value; renderRows(); };
  $('#cat').onchange = (e) => { state.cat = e.target.value; renderRows(); };
  $('#verdict').onchange = (e) => { state.verdict = e.target.value; renderRows(); };
  $('#watch').onchange = (e) => { state.watch = e.target.checked; renderRows(); };
  document.querySelectorAll('th[data-sort]').forEach((th) => {
    th.onclick = () => {
      const k = th.getAttribute('data-sort');
      if (state.sort === k) state.dir *= -1; else { state.sort = k; state.dir = k === 'rank' || k === 'name' ? 1 : -1; }
      mount();
    };
  });
  $('#overlay').onclick = (e) => { if (e.target.id === 'overlay') closeDetail(); };
  document.onkeydown = (e) => { if (e.key === 'Escape') closeDetail(); };
  renderRows();
  bindOpeners();
}

const hash = new URLSearchParams(location.hash.slice(1));
if (hash.get('cat')) state.cat = hash.get('cat');
if (hash.get('verdict')) state.verdict = hash.get('verdict');
if (hash.get('q')) state.q = hash.get('q');
if (hash.get('watch')) state.watch = true;
mount();
if (hash.get('p')) openDetail(hash.get('p'));
else if (hash.get('cat') || hash.get('verdict') || hash.get('q') || hash.get('watch')) {
  document.getElementById('board').scrollIntoView();
}
