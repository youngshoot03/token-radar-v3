# token-radar-v3

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/youngshoot03/token-radar-v3/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/youngshoot03/token-radar-v3/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Token Launch Radar v3 — every protocol in the sealed snapshot accounted for (758),
the 198 pre-token protocols that pass the watchlist rule ranked by
**implied value = value-if-launched × peer token odds**.

- **Value if launched**: Huber-robust size curve, `log10(mcap)` on `log10(TVL)` +
  chain breadth, fitted on the 128 protocols recording a market cap.
  Held-out median miss ×3.48 (5-fold CV), ×3.55 (size extrapolation).
- **Peer token odds**: ridge logistic peer-record model (category rate, age, size,
  7-day growth, version marker) over 518 peers. Held-out AUC 0.813 / Brier 0.172
  (5-fold CV), walk-forward AUC 0.670.
- Every term survived two held-out tests; rejected terms (chain breadth in odds,
  category/growth/age in value) are reported on the dashboard, not hidden.
- Bootstrap rank ranges (240 seeded runs), conformal value bands, confidence
  grades, costed 10-step farm plans with net-per-hour verdicts under two pool
  scenarios, and a weekly farm route.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Node 22.18+ (TypeScript runs as-is), standard library only, no network.
Writes `out/board.json`, `out/data.js`, `out/dashboard/`, `out/screenshots/`
and `out/dossier.json`. Open `out/dashboard/index.html` in a browser.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
