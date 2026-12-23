import pandas as pd
import numpy as np
import pytest 

from src.survival import (
    assign_censoring, cluster_bootstrap_km, collapse_to_occurrences,
    first_interval_per_customer, km_at,
)

def test_collapse_to_occurrences():
    df = pd.DataFrame({
        "user_id" : [1, 2, 2, 3, 3],
        "user_session" : ["111", "222", "222", "333", "333"],
        "event_time" : pd.to_datetime(["2019-11-25 03:07:56", "2019-11-25 05:07:13", "2019-11-25 05:07:13", "2019-11-27 02:10:13", "2019-11-30 06:07:01"]),
        "is_refund" : [1, 0, 0, 0, 0]
    })

    expected_result = pd.DataFrame({
        "user_id" : [1, 2, 3],
        "user_session" : ["111", "222", "333"],
        "occasion_time" : pd.to_datetime(["2019-11-25 03:07:56", "2019-11-25 05:07:13", "2019-11-27 02:10:13"]),
        "has_refund" : [1, 0, 0],
        "n_items" : [1, 2, 2]
    })

    result = collapse_to_occurrences(df)
    assert result["user_id"].to_list() == expected_result["user_id"].to_list()
    assert result["user_session"].to_list() == expected_result["user_session"].to_list()
    assert result["occasion_time"].to_list() == expected_result["occasion_time"].to_list()
    assert result["has_refund"].to_list() == expected_result["has_refund"].to_list()


def test_assign_censoring_properly_labels():
    df = pd.DataFrame({
            "user_id" : [1, 1, 2],
            "user_session" : ["111", "222", "333"],
            "occasion_time" : pd.to_datetime(["2019-11-25 03:00", "2019-11-26 03:00", "2019-11-27 02:00"]),
            "has_refund" : [1, 0, 0],
            "n_items" : [1, 2, 2]
        })
    
    dataset_end = pd.to_datetime("2019 11-30 03:00")
    result = assign_censoring(df, dataset_end)


    
    assert result["next_occasion_time"].to_list() == [pd.to_datetime("2019 11-26 03:00"), pd.NaT, pd.NaT]
    assert result["censored"].to_list() == [0, 1, 1]
    assert result["duration_days"].to_list() == [1.0, 4.0, 3.0416666666666665]


def test_km_at_matches_lifelines():
    from lifelines import KaplanMeierFitter

    rng = np.random.default_rng(0)
    durations = rng.exponential(30, 500).round(1)  # rounding creates ties
    events = rng.integers(0, 2, 500)
    times = [5, 20, 60]

    kmf = KaplanMeierFitter().fit(durations, events)
    expected = [1 - kmf.survival_function_at_times(t).values[0] for t in times]
    assert km_at(durations, events, times) == pytest.approx(expected)


def test_km_at_weights_equal_duplicated_rows():
    durations = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 0, 1, 1])
    weighted = km_at(durations, events, [3.5], weights=[2, 1, 1, 3])
    duplicated = km_at(np.repeat(durations, [2, 1, 1, 3]), np.repeat(events, [2, 1, 1, 3]), [3.5])
    assert weighted == pytest.approx(duplicated)


def test_first_interval_per_customer_keeps_one_row_each():
    occasions = assign_censoring(pd.DataFrame({
        "user_id": [1, 1, 1, 2],
        "user_session": ["a", "b", "c", "d"],
        "occasion_time": pd.to_datetime(["2019-11-01", "2019-11-03", "2019-11-10", "2019-11-05"]),
        "has_refund": [0, 0, 0, 0],
        "n_items": [1, 1, 1, 1],
    }), pd.Timestamp("2019-11-30"))

    first = first_interval_per_customer(occasions).set_index("user_id")
    assert len(first) == 2
    assert first.loc[1, "duration_days"] == 2.0 and first.loc[1, "censored"] == 0
    assert first.loc[2, "censored"] == 1


def test_cluster_bootstrap_brackets_estimate():
    occasions = pd.DataFrame({
        "user_id": np.repeat(np.arange(200), 2),
        "duration_days": np.tile([5.0, 40.0], 200),
        "censored": np.tile([0, 1], 200),
    })
    result = cluster_bootstrap_km(occasions, [10, 50], n_resamples=50, seed=1)
    assert (result["ci_low"] <= result["repurchased"]).all()
    assert (result["repurchased"] <= result["ci_high"]).all()


     