# Archie

Archie is a two-part system that runs in Docker on a home server.

- The **data service** collects market-wide data, labels news, and detects cross-source confluence.
- The **bot** is a money manager. Claude reads that data one time each trading day and gives a buy, sell, or hold call for each name. Code sets the size of each order and applies the limits. The bot trades a paper account, or a cash-only Public.com account.

## What the data service collects

| Source | Data | Cadence |
|---|---|---|
| SEC EDGAR | Form 4 insider transactions, market-wide | Daily, 06:30 ET |
| SEC EDGAR | 8-K material events | Daily, 06:30 ET |
| Yahoo Finance | Daily OHLCV for insider-active names | Daily, 06:30 ET |
| Senate eFD | Senate trade disclosures | Daily, 06:30 ET |
| House Clerk | House trade disclosures (electronic filings only) | Daily, 06:40 ET |
| SEC | Fails-to-deliver balances of universe members | Daily, 06:45 ET |
| SEC | Institutional 13F totals for each universe member, one time each quarter | Daily check, 05:45 ET |
| FINRA API | Daily short sale volume, and short interest two times a month | Daily, 06:50 ET |
| Public.com | Option summary for each holding and candidate (bot service) | Weekdays, 15:45 ET |
| RSS | Market-wide headlines with cashtags | Hourly |
| Wikipedia | S&P 500 and Nasdaq-100 membership | Sunday, 05:00 ET |
| Yahoo Finance | Fundamentals for the stalest universe members, 150 per run | Daily, 05:30 ET |

The service sends at most 5 requests per second to the SEC, which is half of the permitted rate. It downloads the Form 4 filings of each day one time. The first run reads 7 trading days and takes about 15 minutes.

The House trades go into the confluence detector with the Senate trades. The 13F, fails, short volume, short interest, and option data are only stored. They have no effect on a score or on the briefing.

A new 13F quarter arrives about 11 weeks after the quarter ends. The load needs about 1 GB of memory and 100 MB of temporary disk.

The FINRA sources need a free API credential. Without it, the service skips them. FINRA permits non-commercial use only. To do a check of the credential, run `scripts/check_finra_api.py`. To do a check of the option data, run `scripts/check_options_shape.py` in market hours.

Immediately before the decision, the bot also fetches this data from Yahoo Finance:

- The headlines of each name in the briefing.
- The market indicators: WTI crude, natural gas, gold, copper, the 3-month and 10-year Treasury yields, the US dollar index, the VIX, and the S&P 500.

The bot does not store the indicators. If an indicator has no value from the last five days, the bot leaves it out of the briefing.

After the daily collection, the service labels new headlines bullish, bearish, or neutral, runs the confluence detector, and scores every universe member from stored data. Scores are numeric and deterministic: five factors mapped through fixed bands, then a weighted mean. Retention runs on Sunday at 04:00 ET.

## Install

1. Install Docker and Docker Compose on the server.
2. Clone the repository: `git clone https://github.com/dashpes/Archie.git`.
3. Copy `.env.example` to `.env` and set the values you need.
4. Copy `config/robo.yaml.example` to `config/robo.yaml` and `config/research.yaml.example` to `config/research.yaml`.
5. Build and start the data service:

```bash
docker compose build
docker compose up -d data
```

6. Set `ANTHROPIC_API_KEY` in `.env`. Then start the bot:

```bash
docker compose up -d bot
```

The `data/` directory must be on a local disk. SQLite in WAL mode is not safe on NFS, SMB, or CIFS.

### Optional: local LLM

The sentiment labeler uses Ollama. To run Ollama in the same compose project:

1. Set `OLLAMA_HOST=http://ollama:11434` in `.env`.
2. Start the profile: `docker compose --profile ollama up -d`.
3. Pull a model: `docker compose exec ollama ollama pull phi3:mini`.

Without Ollama, the `label` job leaves sentiment empty and the rest of the pipeline continues.

## Operate

Run a job by hand inside the container:

```bash
docker compose exec data investment-data collect --days-back 3
docker compose exec data investment-data label
docker compose exec data investment-data insights
docker compose exec data investment-data universe
docker compose exec data investment-data fundamentals
docker compose exec data investment-data score
docker compose exec data investment-data research top
docker compose exec data investment-data prune
```

Check the service:

```bash
docker compose ps                      # healthy = heartbeat under 5 minutes old
docker compose logs -f data
docker compose exec data investment-data health data 300
```

Research commands (discovery, top candidates, simulations) sit under `investment-data research --help`.

## How the scheduler works

- One process per container runs a loop with a 60 second tick.
- Each job is a CLI subcommand run as a subprocess with a timeout. A hung fetch is killed. A crash cannot stop the loop.
- Jobs run one at a time, in list order.
- Every attempt is recorded in the `job_runs` table. A job is due when no success exists since its most recent slot, so a missed slot is caught up at the next tick.
- After three consecutive failures of one job, the service sends an email.

## Configuration

Secrets and environment settings live in `.env`. See `.env.example` for each key.

| Key | Purpose |
|---|---|
| `SMTP_*`, `EMAIL_FROM`, `EMAIL_TO` | Email for trade confirmations and failures. Gmail needs an App Password. |
| `SEC_CONTACT_EMAIL` | Contact in the SEC EDGAR User-Agent. Set it to your email. |
| `FINRA_CLIENT_ID`, `FINRA_CLIENT_SECRET` | FINRA API credential. Blank skips short volume and short interest. |
| `OLLAMA_HOST` | Ollama endpoint for the sentiment labeler. |
| `PUBLIC_API_TOKEN` | Public.com API secret for the bot. |
| `ROBO_FORCE_DRY_RUN` | Kill switch. Keep `true` until you go live. |
| `RETENTION_*_DAYS` | Rows older than these windows are pruned. `0` keeps everything. |

Non-secret settings live in `config/robo.yaml` and `config/research.yaml`.

## The money manager

### The goal

The goal is to make as much money as possible in 12 months, after trading costs. The owner accepts a high risk and the loss of all the money in the account. The measure is SPY with dividends.

The goal is in `src/investment_monitor/manager/goal.py`. The bot cannot change this file. If the guidance or a rule disagrees with the goal, the prompt tells Claude to follow the goal.

### The daily decision

The bot runs at 10:30 ET on each trading day. If that run fails, it tries again at 11:30 and at 12:30.

1. The bot calculates the account from its own orders (paper) or reads it from Public.com (live).
2. It selects candidates from the S&P 500 and the Nasdaq-100 by a weighted factor score.
3. It sends one briefing to Claude: the holdings, the candidates, the scores, the fundamentals, the market indicators, the news, the filings, and its own earlier reasons.
4. Claude gives a call for each holding and for each candidate that it wants to buy.
5. Code drops each call that breaks a limit. Then the guardrail gate examines each order.
6. The bot puts idle cash in SGOV, or takes it out, to reach the percentage that Claude gave.
7. The bot records each call, its reason, and its result.

A sell closes the full position. A buy opens a new position. There are no partial sells and no additions to a position. This rule prevents the daily weight changes that caused too many trades in the earlier version.

A buy is 20% of the account at the start. The manager can change this between 5% and 20%. Public.com refuses an order below $5 for part of a share, so the account must have at least $25 for a buy of 20%.

The bot can take a profit at any time after a gain of 10%. Below that gain, it must hold a position for 30 days, unless the loss is 10% or more.

### Idle cash

SGOV is a fund of US Treasury bills with a maturity of three months or less. It pays a monthly dividend. The bot uses it as follows:

- SGOV counts as cash. It uses no weekly buy, and the 30-day hold does not apply.
- The size limits for one stock do not apply. The settled-cash limit and the daily order limit apply.
- Cash from a sale of SGOV settles on the next trading day. Then it can buy a stock.
- The bot ignores a change of less than 2% of the account, or less than $5.
- To stop new buys of SGOV, add it to `blocklist` in `config/robo.yaml`.

### Self-improvement

A review runs on Wednesday at 18:00 ET and on Saturday at 10:00 ET. It compares the earlier calls with the results and with SPY. It can then change one of these parts:

- the guidance text in the prompt of the manager
- the rules
- the settings of the decision engine: factor weights, candidate count, minimum score, position size, cash reserve, and the hold, take-profit, early-exit, and re-entry settings

These rules apply to the changes:

- There are at most two changes in a calendar week.
- A change takes effect immediately. The bot sends an email with the reason and the undo command.
- Each change is under test until a review gives it a verdict: kept or rolled back. The same target cannot change again during the test.
- A review starts only when at least 5 buy or sell calls are 7 days old or older.

The manager cannot change the goal, the limits in `config/robo.yaml`, the drawdown stop, the fixed part of the prompt, or the code.

### Bot commands

```bash
docker compose exec bot investment-robo status              # recent runs
docker compose exec bot investment-robo playbook            # prompt, settings, and rules in force
docker compose exec bot investment-robo changes             # change log with dates and verdicts
docker compose exec bot investment-robo playbook-undo 7     # undo change 7 and keep the others
docker compose exec bot investment-robo playbook-rollback 3 # put all of version 3 back in force
docker compose exec bot investment-robo close-paper XYZ 41.50 # close a delisted paper holding
docker compose exec bot investment-robo spend               # Claude spend this month
docker compose exec bot investment-robo pause               # stop all trades; resume starts them
docker compose exec bot investment-robo resume-buying       # lift the drawdown stop
docker compose exec bot investment-robo check-safety        # examine the Public.com account
```

### Go live

CAUTION: Public.com has no sandbox. After these steps, the orders use real money.

1. Set `PUBLIC_API_TOKEN` in `.env`.
2. Run `docker compose run --rm bot investment-robo check-safety`. Make sure that it reports a cash-only account.
3. Set `dry_run: false` in `config/robo.yaml`.
4. Set `ROBO_FORCE_DRY_RUN=false` in `.env`.
5. Run `docker compose up -d bot`.

A withdrawal of 25% or more of the account value sets off the drawdown stop. Run `resume-buying` after a large deposit or withdrawal.

The live bot sells only the positions that it bought. The paper positions do not move to the live account.

### Limits of the paper account

- The paper account fills each order at the Yahoo quote, with 0.05% slippage.
- It adds each dividend on the ex-date. A real account gets the cash some days later.

## Safety guarantees

These hold in code, not in configuration:

1. The bot refuses to run unless the account is a cash account with no margin.
2. The bot never moves money. No deposit, withdrawal, or transfer is wrapped.
3. The bot is long-only. A sell is capped at the held quantity.
4. Every order sends `useMargin=false`. Stop, option, and crypto order shapes are rejected.
5. A buy can never exceed settled cash. Sale proceeds are not reused in the same run.
6. Every order passes the guardrail gate, then the broker preflight, before placement.
7. Dry-run is the default, and `ROBO_FORCE_DRY_RUN` is an independent kill switch.
8. A fall of 25% from the peak stops all buys until the operator runs `resume-buying`. The bot keeps the holdings.
9. Claude calls stop when the monthly spend at list price reaches `monthly_api_budget_usd`. The news labels are not in this total.
10. Every proposal, gate decision, preflight, and placement is appended to `logs/robo_audit.jsonl`.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[ai,robo,dev]"
pytest -q
ruff check src tests
```

## License

MIT. See [LICENSE](LICENSE).
