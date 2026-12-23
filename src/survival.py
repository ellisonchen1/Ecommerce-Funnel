import numpy as np
import pandas as pd


def collapse_to_occurrences(df : pd.DataFrame) -> pd.DataFrame:
    """One row per purchase occasion: a (user_session, user_id) checkout."""

    df = df.copy()
    if 'is_refund' not in df.columns and 'suspected_refund' in df.columns:
        df['is_refund'] = df['suspected_refund']

    occasions = (
       df.groupby(
            ['user_session', 'user_id']
       ).agg(
           occasion_time = ('event_time', 'min'),
           has_refund = ('is_refund', 'max'),
           n_items = ('event_time', 'size')
       )
       .reset_index()
    )

    return occasions


def assign_censoring(occasions : pd.DataFrame, dataset_end : pd.Timestamp) -> pd.DataFrame:
    """
    For every occasion, the time to the same customer's next occasion.
    The customer's last occasion has no observed next purchase and is censored
    at dataset_end (follow-up time, not time to next purchase).
    """

    occasions = occasions.copy()
    occasions = occasions.sort_values(['user_id', 'occasion_time'])
    occasions['next_occasion_time'] = (
        occasions.groupby('user_id')['occasion_time'].shift(-1)
    )

    occasions['days_to_next_purchase'] = (
        occasions['next_occasion_time'] - occasions['occasion_time']
    ).dt.total_seconds() / 86400

    occasions['censored'] = occasions['next_occasion_time'].isna().astype(int)

    occasions['duration_days'] = np.where(
        occasions['censored'] == 1,
        (dataset_end - occasions['occasion_time']).dt.total_seconds() / 86400,
        occasions['days_to_next_purchase'],
    )

    return occasions


def first_interval_per_customer(occasions: pd.DataFrame) -> pd.DataFrame:
    """
    Customer-level unit: each customer's first *observed* occasion and the time
    to their next one. (First observed is not necessarily first ever: the
    data starts on 2019-10-01.)
    """
    return (
        occasions.sort_values(['user_id', 'occasion_time'])
        .groupby('user_id', as_index=False)
        .first()
    )


def km_at(durations, events, times, weights=None) -> np.ndarray:
    """
    Kaplan-Meier repurchase probability, 1 - S(t), at each of `times`.
    `weights` lets a cluster bootstrap reuse one sort for every resample.
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=float)
    weights = np.ones_like(durations) if weights is None else np.asarray(weights, dtype=float)

    unique_times, inverse = np.unique(durations, return_inverse=True)
    exits = np.bincount(inverse, weights=weights, minlength=len(unique_times))
    deaths = np.bincount(inverse, weights=weights * events, minlength=len(unique_times))
    at_risk = exits[::-1].cumsum()[::-1]

    with np.errstate(divide='ignore', invalid='ignore'):
        step = np.where(at_risk > 0, 1 - deaths / at_risk, 1.0)
    log_survival = np.cumsum(np.log(np.clip(step, 1e-300, None)))

    idx = np.searchsorted(unique_times, np.asarray(times, dtype=float), side='right') - 1
    survival = np.where(idx >= 0, np.exp(log_survival[np.maximum(idx, 0)]), 1.0)
    return 1 - survival


def cluster_bootstrap_km(
    occasions: pd.DataFrame,
    times,
    n_resamples: int = 500,
    confidence_level: float = 0.95,
    seed: int = 2026,
    cluster_col: str = 'user_id',
) -> pd.DataFrame:
    """
    Percentile intervals for occasion-level KM estimates that resample whole
    customers, so repeat purchasers' correlated intervals move together.
    """
    rng = np.random.default_rng(seed)
    codes, n_clusters = pd.factorize(occasions[cluster_col])
    n_clusters = len(n_clusters)
    durations = occasions['duration_days'].to_numpy()
    events = 1 - occasions['censored'].to_numpy()

    estimate = km_at(durations, events, times)
    draws = np.empty((n_resamples, len(times)))
    for b in range(n_resamples):
        cluster_weights = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
        draws[b] = km_at(durations, events, times, weights=cluster_weights[codes])

    alpha = 1 - confidence_level
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    return pd.DataFrame({'days': list(times), 'repurchased': estimate, 'ci_low': low, 'ci_high': high})


def numbers_at_risk(durations, times) -> pd.DataFrame:
    durations = np.asarray(durations, dtype=float)
    return pd.DataFrame({'days': list(times), 'at_risk': [(durations >= t).sum() for t in times]})
