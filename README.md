# Trade Margin & Dispatch Analyst

A Lumen AI ExplorerUI app on Panel for Gauteng plumbing, electrical, HVAC and
backup-water contractors. It answers the question a job-card system never does:
which work made money after parts, labour and fuel, and which only looked busy.

Built from PRD 2 in his 31 Dec 2026 brief. Sample data is synthetic.

**Status:** the data layer, the three guardrail views, the export mapper and
their tests are in and passing (8 tests). The Panel/Lumen `app.py` - the branded
explorer, the four starter questions, the KPI cards, the upload box and the
phone layout - is the next step and is not in this repo yet.

## What it does

- Four starter questions answered from the app's own DuckDB views, no model call.
- A typed question goes to a free model, which writes one SELECT; the app runs it
  and narrates the rows. Guarded so the model cannot invent a column.
- CSV upload of a Sage / Xero / Excel job card export, with a column map showing
  which source column fed which field.
- Phone layout: one column at 390px, rows stacked with their column names.

## The three views that carry the guardrails

- `v_suburb_profitability` - jobs, invoiced value, cost, true net profit and the
  count of jobs whose parts cost was never recorded. Those jobs' money is counted
  but their margin is not, so an unverified cost can never read as profit.
- `v_channel_roas_vs_margin` - spend, leads, revenue and net profit per channel,
  with `0_tracked_leads` on a channel that spent money and produced no enquiry
  (the estate flyers). Do not cancel it until it has been tested with its own
  tracking number: a channel with no tracking is a measurement gap, not a bad
  channel.
- `v_stalled_quotes` - quotes still pending after five days, biggest first.

## Run it

```
python scripts/generate_trades_data.py --end-date 2026-12-31
python db/init_duckdb.py
pytest tests/
```

## The free ceiling, plainly

The chat runs on free tiers, and a free tier is a small daily allowance:

- Google AI Studio: about 20 requests a day per flash model on this key
  (gemini-3.8-flash and gemini-3.7-flash share one allowance);
  gemini-3.1-flash-lite is the model that answers today.
- Groq: 100 requests a day per model.
- OpenRouter: no free call on the current key, so it sits last in the chain.

One typed question costs two to five model calls, so this demo supports a handful
of questions a day, not a queue of clients. Nothing here is paid and no card is
on file. The four starter questions cost no model calls at all.
