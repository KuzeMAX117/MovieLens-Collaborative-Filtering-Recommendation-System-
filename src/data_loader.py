"""Data loading utilities for MovieLens-100k."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    ratings: pd.DataFrame
    users: pd.DataFrame
    items: pd.DataFrame
    users_array: np.ndarray
    items_array: np.ndarray
    user_to_index: dict[int, int]
    item_to_index: dict[int, int]
    item_titles: dict[int, str]


@dataclass
class MatrixBundle:
    matrix: np.ndarray
    mask: np.ndarray
    global_mean: float
    user_means: np.ndarray
    item_means: np.ndarray


def load_movielens(ratings_file: Path, items_file: Path, users_file: Path) -> DatasetBundle:
    """Load MovieLens-100k ratings, movies, and users."""
    _require_file(ratings_file)
    _require_file(items_file)
    _require_file(users_file)

    ratings = pd.read_csv(
        ratings_file,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )

    item_columns = [
        "item_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
    ] + [f"genre_{i}" for i in range(19)]
    items = pd.read_csv(items_file, sep="|", names=item_columns, encoding="latin-1")

    users = pd.read_csv(
        users_file,
        sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
        encoding="latin-1",
    )

    users_array = np.sort(ratings["user_id"].unique())
    items_array = np.sort(ratings["item_id"].unique())
    user_to_index = {int(user_id): idx for idx, user_id in enumerate(users_array)}
    item_to_index = {int(item_id): idx for idx, item_id in enumerate(items_array)}
    item_titles = items.set_index("item_id")["title"].to_dict()

    return DatasetBundle(
        ratings=ratings,
        users=users,
        items=items,
        users_array=users_array,
        items_array=items_array,
        user_to_index=user_to_index,
        item_to_index=item_to_index,
        item_titles=item_titles,
    )


def train_test_split(
    ratings: pd.DataFrame, test_size: float, random_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a reproducible random train/test split."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    rng = np.random.default_rng(random_seed)
    indices = np.arange(len(ratings))
    rng.shuffle(indices)
    split_at = int(len(indices) * (1 - test_size))

    train = ratings.iloc[indices[:split_at]].reset_index(drop=True)
    test = ratings.iloc[indices[split_at:]].reset_index(drop=True)
    return train, test


def build_rating_matrix(train: pd.DataFrame, dataset: DatasetBundle) -> MatrixBundle:
    """Build a dense user-item matrix with NaN for missing ratings."""
    matrix = np.full(
        (len(dataset.users_array), len(dataset.items_array)),
        np.nan,
        dtype=float,
    )

    for row in train.itertuples(index=False):
        user_idx = dataset.user_to_index[int(row.user_id)]
        item_idx = dataset.item_to_index[int(row.item_id)]
        matrix[user_idx, item_idx] = float(row.rating)

    mask = ~np.isnan(matrix)
    global_mean = float(train["rating"].mean())

    user_counts = mask.sum(axis=1)
    item_counts = mask.sum(axis=0)
    user_sums = np.where(mask, matrix, 0.0).sum(axis=1)
    item_sums = np.where(mask, matrix, 0.0).sum(axis=0)

    user_means = np.divide(
        user_sums,
        user_counts,
        out=np.full(len(user_counts), global_mean, dtype=float),
        where=user_counts > 0,
    )
    item_means = np.divide(
        item_sums,
        item_counts,
        out=np.full(len(item_counts), global_mean, dtype=float),
        where=item_counts > 0,
    )

    return MatrixBundle(
        matrix=matrix,
        mask=mask,
        global_mean=global_mean,
        user_means=user_means,
        item_means=item_means,
    )


def dataset_summary(dataset: DatasetBundle) -> dict[str, float | int]:
    """Return core descriptive statistics for the loaded data."""
    rating_count = len(dataset.ratings)
    user_count = int(dataset.ratings["user_id"].nunique())
    item_count = int(dataset.ratings["item_id"].nunique())
    density = rating_count / (user_count * item_count)
    return {
        "rating_count": rating_count,
        "user_count": user_count,
        "item_count": item_count,
        "min_rating": int(dataset.ratings["rating"].min()),
        "max_rating": int(dataset.ratings["rating"].max()),
        "mean_rating": float(dataset.ratings["rating"].mean()),
        "density": float(density),
    }


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required data file was not found: {path}")
