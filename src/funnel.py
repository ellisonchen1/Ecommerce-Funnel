"""
Conversion funnels with explicit units, ordering and denominators.

Event-count ratios (cart events / view events) are activity ratios, not
conversion rates: one session can produce many views, repeated cart clicks and
several purchased items. The funnels here count *units* instead.

Session funnel (primary)
    Unit: a non-null user_session belonging to exactly one user_id.
    Stage 1  viewed:            session has at least one view.
    Stage 2  carted after view: a cart event at or after the session's first view.
    Stage 3  purchased after cart: a purchase at or after that first post-view cart.
    Same-second events count as in order (event_time has 1-second resolution).

Product funnel (same session, same product)
    Unit: a (session, product) pair that was viewed; then carted at or after its
    first view; then purchased at or after that cart.

User funnel (whole Oct 2019 - Feb 2020 window, order not required)
    Unit: user_id. Of users with any view, share with any cart / any purchase.

Observation window: events from 2019-10-01 to 2020-02-29. Sessions are not
followed beyond the window.
"""

from pathlib import Path

import duckdb
import pandas as pd

from src.ingestion import MASTER_PATH, connect


def _connect(master_path: Path) -> duckdb.DuckDBPyConnection:
    conn = connect()
    conn.execute(f"CREATE VIEW events AS SELECT * FROM '{Path(master_path).as_posix()}'")
    conn.execute("""
        CREATE VIEW single_user_sessions AS
        SELECT user_session FROM events
        WHERE user_session IS NOT NULL
        GROUP BY 1 HAVING COUNT(DISTINCT user_id) = 1
    """)
    return conn


def _stages(counts: dict[str, int]) -> pd.DataFrame:
    df = pd.DataFrame({"stage": list(counts), "units": list(counts.values())})
    df["share_of_previous"] = df["units"] / df["units"].shift(1)
    df["share_of_first"] = df["units"] / df["units"].iloc[0]
    return df


def session_funnel(master_path: Path = MASTER_PATH) -> pd.DataFrame:
    conn = _connect(master_path)
    viewed, carted, purchased = conn.sql("""
        WITH e AS (
            SELECT user_session, event_type, event_time FROM events
            JOIN single_user_sessions USING (user_session)
        ),
        first_view AS (
            SELECT user_session, MIN(event_time) AS fv FROM e
            WHERE event_type = 'view' GROUP BY 1
        ),
        first_cart AS (
            SELECT e.user_session, MIN(e.event_time) AS fc
            FROM e JOIN first_view v USING (user_session)
            WHERE e.event_type = 'cart' AND e.event_time >= v.fv GROUP BY 1
        ),
        purchased AS (
            SELECT DISTINCT e.user_session
            FROM e JOIN first_cart c USING (user_session)
            WHERE e.event_type = 'purchase' AND e.event_time >= c.fc
        )
        SELECT (SELECT COUNT(*) FROM first_view),
               (SELECT COUNT(*) FROM first_cart),
               (SELECT COUNT(*) FROM purchased)
    """).fetchone()
    return _stages({
        "Viewed": viewed,
        "Carted after viewing": carted,
        "Purchased after carting": purchased,
    })


def product_funnel(master_path: Path = MASTER_PATH) -> pd.DataFrame:
    conn = _connect(master_path)
    viewed, carted, purchased = conn.sql("""
        WITH e AS (
            SELECT user_session, product_id, event_type, event_time FROM events
            JOIN single_user_sessions USING (user_session)
        ),
        firsts AS (
            SELECT user_session, product_id,
                   MIN(event_time) FILTER (WHERE event_type = 'view') AS fv
            FROM e GROUP BY 1, 2
        ),
        first_cart AS (
            SELECT e.user_session, e.product_id, MIN(e.event_time) AS fc
            FROM e JOIN firsts f USING (user_session, product_id)
            WHERE f.fv IS NOT NULL AND e.event_type = 'cart' AND e.event_time >= f.fv
            GROUP BY 1, 2
        ),
        purchased AS (
            SELECT DISTINCT e.user_session, e.product_id
            FROM e JOIN first_cart c USING (user_session, product_id)
            WHERE e.event_type = 'purchase' AND e.event_time >= c.fc
        )
        SELECT (SELECT COUNT(*) FROM firsts WHERE fv IS NOT NULL),
               (SELECT COUNT(*) FROM first_cart),
               (SELECT COUNT(*) FROM purchased)
    """).fetchone()
    return _stages({
        "Product viewed": viewed,
        "Same product carted after view": carted,
        "Same product purchased after cart": purchased,
    })


def user_funnel(master_path: Path = MASTER_PATH) -> pd.DataFrame:
    conn = _connect(master_path)
    viewed, carted, purchased = conn.sql("""
        WITH u AS (
            SELECT user_id,
                   BOOL_OR(event_type = 'view') AS v,
                   BOOL_OR(event_type = 'cart') AS c,
                   BOOL_OR(event_type = 'purchase') AS p
            FROM events GROUP BY 1
        )
        SELECT COUNT(*) FILTER (WHERE v),
               COUNT(*) FILTER (WHERE v AND c),
               COUNT(*) FILTER (WHERE v AND c AND p)
        FROM u
    """).fetchone()
    return _stages({
        "Users who viewed": viewed,
        "...and carted (any time)": carted,
        "...and purchased (any time)": purchased,
    })


def purchase_session_coverage(master_path: Path = MASTER_PATH) -> pd.DataFrame:
    """How many purchase sessions the ordered session funnel can see."""
    conn = _connect(master_path)
    return conn.sql("""
        WITH s AS (
            SELECT user_session,
                   BOOL_OR(event_type = 'view') AS has_view,
                   BOOL_OR(event_type = 'cart') AS has_cart
            FROM events JOIN single_user_sessions USING (user_session)
            GROUP BY 1
            HAVING BOOL_OR(event_type = 'purchase')
        )
        SELECT COUNT(*) AS purchase_sessions,
               COUNT(*) FILTER (WHERE NOT has_view) AS without_view,
               COUNT(*) FILTER (WHERE NOT has_cart) AS without_cart
        FROM s
    """).df()


def activity_ratios(master_path: Path = MASTER_PATH) -> pd.DataFrame:
    """Event-count ratios, selected by event label (not row position)."""
    conn = _connect(master_path)
    counts = {"view": 0, "cart": 0, "remove_from_cart": 0, "purchase": 0}
    counts.update(conn.sql("SELECT event_type, COUNT(*) FROM events GROUP BY 1").fetchall())
    return pd.DataFrame({
        "ratio": ["cart events per view event", "remove events per cart event",
                  "purchased items per cart event", "purchased items per view event"],
        "value": [counts["cart"] / counts["view"], counts["remove_from_cart"] / counts["cart"],
                  counts["purchase"] / counts["cart"], counts["purchase"] / counts["view"]],
    })
