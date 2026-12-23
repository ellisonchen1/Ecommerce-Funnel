"""
Builds data/processed/purchases.parquet from master_events.parquet and reports
the data-quality checks behind each cleaning policy.

Policy (nothing is deleted; questionable rows are flagged so each analysis can
choose, and sensitivity can be reported):
- suspected_refund: price < 0. Negative purchase prices look like refunds, but
  the source does not document them, so they are "suspected", not confirmed.
- zero_price: price = 0 on a purchase row (a single row in this dataset).
- duplicate_copy: 1 for the 2nd, 3rd, ... copy of an exact-duplicate row. These
  may be repeated logging or genuinely identical items bought together; the
  source does not say, so they are flagged rather than dropped. Duplicates do
  not change an occasion's timestamp, only its item count.

Run from the project root:
    python -m src.purchases
"""

from pathlib import Path

import pandas as pd

from src.ingestion import MASTER_PATH, PROJECT_ROOT, connect

PURCHASES_PATH = PROJECT_ROOT / "data/processed/purchases.parquet"

ALL_COLUMNS = (
    "event_time, event_type, product_id, category_id, category_code, "
    "brand, price, user_id, user_session"
)


def build_purchases(master_path: Path = MASTER_PATH) -> pd.DataFrame:
    conn = connect()
    purchases = conn.sql(f"""
        SELECT
            event_time, product_id, category_id, category_code, brand, price,
            user_id, user_session,
            (price < 0)::INTEGER AS suspected_refund,
            (price = 0)::INTEGER AS zero_price,
            (ROW_NUMBER() OVER (PARTITION BY {ALL_COLUMNS} ORDER BY event_time) > 1)::INTEGER
                AS duplicate_copy
        FROM '{Path(master_path).as_posix()}'
        WHERE event_type = 'purchase'
        ORDER BY event_time, user_session, product_id
    """).df()
    return purchases


def quality_audit(master_path: Path = MASTER_PATH) -> dict[str, pd.DataFrame]:
    """Every check runs over all rows (no price filter before counting nulls)."""
    conn = connect()
    source = f"'{Path(master_path).as_posix()}'"
    nulls = ", ".join(
        f"ROUND(AVG(({c} IS NULL)::INTEGER) * 100, 2) AS {c}"
        for c in [c.strip() for c in ALL_COLUMNS.split(",")]
    )
    return {
        "coverage": conn.sql(
            f"SELECT COUNT(*) AS events, MIN(event_time) AS first_event, "
            f"MAX(event_time) AS last_event FROM {source}"
        ).df(),
        "pct_missing_by_column": conn.sql(f"SELECT {nulls} FROM {source}").df(),
        "by_event_type": conn.sql(f"""
            SELECT event_type,
                   COUNT(*) AS events,
                   SUM((user_session IS NULL)::INTEGER) AS missing_session,
                   SUM((price < 0)::INTEGER) AS negative_price,
                   SUM((price = 0)::INTEGER) AS zero_price,
                   ROUND(AVG((brand IS NULL)::INTEGER) * 100, 1) AS pct_missing_brand,
                   ROUND(AVG((category_code IS NULL)::INTEGER) * 100, 1) AS pct_missing_category
            FROM {source} GROUP BY 1 ORDER BY events DESC
        """).df(),
        "exact_duplicates": conn.sql(f"""
            SELECT event_type, SUM(n - 1) AS duplicate_copies
            FROM (SELECT {ALL_COLUMNS}, COUNT(*) AS n FROM {source}
                  GROUP BY ALL HAVING COUNT(*) > 1)
            GROUP BY 1 ORDER BY 2 DESC
        """).df(),
        "sessions_shared_by_users": conn.sql(f"""
            SELECT COUNT(*) AS sessions_with_more_than_one_user FROM (
                SELECT user_session FROM {source} WHERE user_session IS NOT NULL
                GROUP BY 1 HAVING COUNT(DISTINCT user_id) > 1)
        """).df(),
    }


def main():
    purchases = build_purchases()
    PURCHASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    purchases.to_parquet(PURCHASES_PATH, index=False)
    print(f"Saved {PURCHASES_PATH}: {len(purchases):,} purchase rows")
    for flag in ["suspected_refund", "zero_price", "duplicate_copy"]:
        print(f"  {flag}: {int(purchases[flag].sum()):,}")


if __name__ == "__main__":
    main()
