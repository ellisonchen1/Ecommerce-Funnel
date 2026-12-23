# E-Commerce Funnel & Repurchase Analysis (Cosmetics Shop)

Five months (Oct 2019 – Feb 2020) of event data from one online cosmetics shop: 20.7 million view, cart, remove and purchase events. Two questions:

1. **How do shoppers move from viewing to buying?** Counted as sessions, products and users, with explicit ordering, instead of raw event ratios.
2. **How soon do customers buy again?** Time to next purchase, using Kaplan-Meier survival analysis to handle customers whose next purchase falls after the data ends.

## Key findings

**Funnel** (single-user sessions, events in order):

| Stage | Sessions | Share of previous stage |
| --- | ---: | ---: |
| Viewed a product | 4,280,436 | |
| Added to cart after viewing | 724,907 | 16.9% |
| Purchased after carting | 100,930 | 13.9% |

2.4% of viewing sessions follow the full view, cart, purchase path. Over the whole window, 6.6% of users who viewed anything also carted and purchased. A quarter of purchase sessions (39,204 of 155,595) contain no view, so the ordered session funnel undercounts purchases; this caveat is quantified in notebook 1.

**Repurchase timing** (Kaplan-Meier, share with a next purchase):

| Days since purchase | Every purchase occasion | Each customer once (first observed purchase) |
| ---: | ---: | ---: |
| 30 | 20.8% | 13.5% |
| 60 | 29.8% | 20.3% |
| 90 | 34.2% | 24.2% |

The two columns answer different questions. Occasion-level estimates are higher because frequent buyers contribute many short intervals. Their 95% intervals come from a bootstrap that resamples whole customers, and are within about ±0.4 percentage points. The median time to repurchase is **not reached** in either curve, so it cannot be estimated from five months of data.

Not claimed: any commercial impact. A natural follow-up is a randomized post-purchase reminder for first-time buyers, measured on 60-day customer repurchase against a holdout.

## Data

Source: [eCommerce Events History in Cosmetics Shop](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop) (Kaggle, REES46 / Michael Kechinov). Download these five files into `data/raw/`:

```
2019-Oct.csv  2019-Nov.csv  2019-Dec.csv  2020-Jan.csv  2020-Feb.csv
```

`data/` is not tracked in git.

### Data quality decisions

| Issue | Count | Decision |
| --- | --- | --- |
| Negative prices | 131 events (126 purchases) | Flagged `suspected_refund`; refunds are not documented by the source. Excluding them changes no estimate. |
| Zero-price purchase | 1 row | Flagged `zero_price`, kept (its session is no longer deleted). |
| Exact duplicate rows | 905 in purchases, ~1.1M in cart/remove events | Flagged `duplicate_copy`, kept: they may be logging repeats or identical items. They do not change occasion timestamps. |
| Missing `category_code` / `brand` | 98.3% / 42.3% of events | Brand and category charts state their coverage. |
| Missing session id | 4,598 events, none of them purchases | Excluded from session funnels only. |
| Sessions shared by 2+ users | 272 | Excluded from session funnels. |

## Setup and reproduction

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# from the project root:
python -m src.ingestion          # data/raw/*.csv -> data/processed/master_events.parquet (+ validation)
python -m src.purchases          # -> data/processed/purchases.parquet (flags, nothing deleted)
pytest                           # unit tests

# notebooks (run in order; each also works on its own once the parquet files exist)
jupyter lab notebooks/01_exploration.ipynb
jupyter lab notebooks/02_time_to_next_purchase.ipynb
```

Commands must be run from the project root (`python -m src.…`); module paths resolve relative to the repository, so the output directory is created automatically.

## Project structure

```
ecommerce_funnel/
├── data/                          # not tracked
│   ├── raw/                       # five monthly CSVs
│   └── processed/                 # master_events.parquet, purchases.parquet
├── notebooks/
│   ├── 01_exploration.ipynb       # data quality, activity ratios, session/product/user funnels
│   └── 02_time_to_next_purchase.ipynb  # occasion vs customer KM, cluster bootstrap, cohorts
├── src/
│   ├── ingestion.py               # CSV -> parquet, schema/date/event-type validation
│   ├── purchases.py               # purchase table + data-quality audit
│   ├── funnel.py                  # funnels with defined units and ordering
│   └── survival.py                # occasions, censoring, KM, cluster bootstrap
└── tests/
```

## Known limitations

- **Censoring.** Only five months are observed; later cohorts have less follow-up (numbers at risk are shown in notebook 2). Kaplan-Meier assumes censoring is unrelated to repurchase timing.
- **Left truncation.** A customer's first observed purchase may not be their first ever, which also makes entry-month cohorts hard to compare.
- **Session ids.** Browsing and checkout are sometimes logged under different sessions, so session funnels miss some purchases.
- **Split checkouts.** 783 observed repurchases (1.7% of observed repurchases, 0.5% of all occasions) happen within 30 minutes and may be one checkout split in two; they are kept.
- **One shop, one period.** Results describe this store over Oct 2019 – Feb 2020, including the holiday season.
