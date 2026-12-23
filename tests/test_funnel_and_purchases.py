import pandas as pd
import pytest

from src.funnel import activity_ratios, product_funnel, session_funnel, user_funnel
from src.purchases import build_purchases


def event(t, event_type, product, user, session, price=1.0):
    return {
        "event_time": pd.Timestamp(t), "event_type": event_type, "product_id": product,
        "category_id": 1, "category_code": None, "brand": None, "price": price,
        "user_id": user, "user_session": session,
    }


@pytest.fixture
def master(tmp_path):
    rows = [
        # s1: view -> cart -> purchase, same product
        event("2020-01-01 10:00", "view", 1, 10, "s1"),
        event("2020-01-01 10:01", "cart", 1, 10, "s1"),
        event("2020-01-01 10:05", "purchase", 1, 10, "s1"),
        event("2020-01-01 10:05", "purchase", 1, 10, "s1"),  # exact duplicate
        # s2: cart BEFORE view, never carted after -> stops at stage 1
        event("2020-01-02 09:00", "cart", 2, 20, "s2"),
        event("2020-01-02 09:01", "view", 2, 20, "s2"),
        # s3: view product 3, cart product 4, purchase product 4 (session yes, product no)
        event("2020-01-03 09:00", "view", 3, 30, "s3"),
        event("2020-01-03 09:01", "cart", 4, 30, "s3"),
        event("2020-01-03 09:02", "purchase", 4, 30, "s3", price=-5.0),
        # s4: purchase with no view in the session
        event("2020-01-04 09:00", "purchase", 5, 40, "s4", price=0.0),
        # s5: shared by two users -> excluded from session funnels
        event("2020-01-05 09:00", "view", 6, 50, "s5"),
        event("2020-01-05 09:01", "view", 6, 51, "s5"),
    ]
    path = tmp_path / "master.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def units(df):
    return df["units"].tolist()


def test_session_funnel_respects_order_and_excludes_shared_sessions(master):
    assert units(session_funnel(master)) == [3, 2, 2]


def test_product_funnel_requires_same_product(master):
    # viewed pairs: (s1,1) (s2,2) (s3,3); only (s1,1) is carted and purchased after viewing
    assert units(product_funnel(master)) == [3, 1, 1]


def test_user_funnel_ignores_order(master):
    # viewers: 10, 20, 30, 50, 51; carted: 10, 20, 30; purchased too: 10, 30
    assert units(user_funnel(master)) == [5, 3, 2]


def test_activity_ratios_selected_by_label(master):
    ratios = activity_ratios(master).set_index("ratio")["value"]
    assert ratios["cart events per view event"] == pytest.approx(3 / 5)


def test_purchase_flags(master):
    purchases = build_purchases(master)
    assert len(purchases) == 4  # nothing deleted
    assert purchases["suspected_refund"].sum() == 1
    assert purchases["zero_price"].sum() == 1
    assert purchases["duplicate_copy"].sum() == 1
