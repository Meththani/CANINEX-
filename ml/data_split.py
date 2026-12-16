"""
Session-aware data splitting utilities for CANINEX.

Repeated measurements from one simulated or experimental acquisition session
must never be split across both training/validation and untouched holdout test
sets — otherwise models can memorize session-specific sensor drift or baseline
offsets rather than generalizable chemical pattern structure.
"""
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, StratifiedShuffleSplit


def session_train_test_split(
    X,
    y,
    groups,
    test_size: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) such that no session_id appears in both."""
    unique_groups = pd.Series(groups).nunique()
    if unique_groups >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        return train_idx, test_idx

    # Fallback only if dataset lacks >= 2 sessions
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y))
    return train_idx, test_idx


def session_group_kfold(n_splits: int = 4) -> GroupKFold:
    return GroupKFold(n_splits=n_splits)


def choose_cv_splitter(groups, y, max_splits: int = 4, seed: int = 42):
    """Select GroupKFold when >= 2 sessions exist in train_val, else StratifiedKFold."""
    n_groups = pd.Series(groups).nunique()
    if n_groups >= 2:
        n_splits = max(2, min(max_splits, int(n_groups)))
        return GroupKFold(n_splits=n_splits), True
    min_class_count = int(pd.Series(y).value_counts().min())
    n_splits = max(2, min(max_splits, min_class_count))
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed), False


def assert_no_session_leakage(groups, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """Verify zero session overlap between training/validation and test splits."""
    train_sessions = set(pd.Series(groups).iloc[train_idx].astype(str))
    test_sessions = set(pd.Series(groups).iloc[test_idx].astype(str))
    overlap = train_sessions & test_sessions
    if overlap:
        raise AssertionError(f"Session leakage detected across train/test split: {sorted(overlap)}")
