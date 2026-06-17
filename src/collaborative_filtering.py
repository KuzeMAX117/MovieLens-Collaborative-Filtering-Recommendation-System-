"""User-based and item-based collaborative filtering recommenders."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_loader import DatasetBundle, MatrixBundle


@dataclass
class Recommendation:
    rank: int
    item_id: int
    title: str
    predicted_rating: float


class CollaborativeFiltering:
    """Collaborative filtering model with user-based and item-based modes."""

    def __init__(
        self,
        dataset: DatasetBundle,
        matrix_bundle: MatrixBundle,
        neighbor_count: int = 30,
    ) -> None:
        self.dataset = dataset
        self.matrix = matrix_bundle.matrix
        self.mask = matrix_bundle.mask
        self.global_mean = matrix_bundle.global_mean
        self.user_means = matrix_bundle.user_means
        self.item_means = matrix_bundle.item_means
        self.neighbor_count = neighbor_count
        self.user_similarity: np.ndarray | None = None
        self.item_similarity: np.ndarray | None = None
        self.centered_by_user = np.where(
            self.mask,
            self.matrix - self.user_means[:, None],
            0.0,
        )

    def fit_user_based(self) -> None:
        """Compute user-user cosine similarity."""
        self.user_similarity = _cosine_similarity_rows(self.centered_by_user)
        np.fill_diagonal(self.user_similarity, 0.0)

    def fit_item_based(self) -> None:
        """Compute item-item cosine similarity."""
        self.item_similarity = _cosine_similarity_rows(self.centered_by_user.T)
        np.fill_diagonal(self.item_similarity, 0.0)

    def predict_user_based(self, user_id: int, item_id: int) -> float:
        """Predict a user's rating for one movie with user-based CF."""
        if self.user_similarity is None:
            raise RuntimeError("Call fit_user_based() before prediction.")

        user_idx = self._user_index(user_id)
        item_idx = self._item_index(item_id)
        rated_target_item = self.mask[:, item_idx]

        similarities = self.user_similarity[user_idx].copy()
        similarities[~rated_target_item] = 0.0

        neighbor_indices = _top_k_nonzero(similarities, self.neighbor_count)
        if neighbor_indices.size == 0:
            return self._clip_rating(self.item_means[item_idx])

        denominator = np.sum(np.abs(similarities[neighbor_indices]))
        if denominator == 0:
            return self._clip_rating(self.item_means[item_idx])

        neighbor_deviations = (
            self.matrix[neighbor_indices, item_idx] - self.user_means[neighbor_indices]
        )
        prediction = self.user_means[user_idx] + (
            np.sum(similarities[neighbor_indices] * neighbor_deviations) / denominator
        )
        return self._clip_rating(prediction)

    def predict_item_based(self, user_id: int, item_id: int) -> float:
        """Predict a user's rating for one movie with item-based CF."""
        if self.item_similarity is None:
            raise RuntimeError("Call fit_item_based() before prediction.")

        user_idx = self._user_index(user_id)
        item_idx = self._item_index(item_id)
        user_rated_items = self.mask[user_idx, :]

        similarities = self.item_similarity[item_idx].copy()
        similarities[~user_rated_items] = 0.0

        neighbor_indices = _top_k_nonzero(similarities, self.neighbor_count)
        if neighbor_indices.size == 0:
            return self._clip_rating(self.user_means[user_idx])

        denominator = np.sum(np.abs(similarities[neighbor_indices]))
        if denominator == 0:
            return self._clip_rating(self.user_means[user_idx])

        user_deviations = self.matrix[user_idx, neighbor_indices] - self.user_means[user_idx]
        prediction = self.user_means[user_idx] + (
            np.sum(similarities[neighbor_indices] * user_deviations) / denominator
        )
        return self._clip_rating(prediction)

    def predict_many(self, test: pd.DataFrame, method: str) -> np.ndarray:
        """Predict all rows in a test ratings DataFrame."""
        predictor = self._predictor_for(method)
        return np.array(
            [
                predictor(int(row.user_id), int(row.item_id))
                for row in test.itertuples(index=False)
            ],
            dtype=float,
        )

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        method: str = "item",
    ) -> list[Recommendation]:
        """Recommend Top-N unseen movies for the selected user."""
        if user_id not in self.dataset.user_to_index:
            raise ValueError(f"Unknown user_id: {user_id}")

        predictor = self._predictor_for(method)
        seen_item_ids = {
            int(item_id)
            for item_id in self.dataset.ratings.loc[
                self.dataset.ratings["user_id"] == user_id,
                "item_id",
            ]
        }

        candidates: list[tuple[int, float]] = []
        for item_id in self.dataset.items_array:
            item_id = int(item_id)
            if item_id in seen_item_ids:
                continue
            candidates.append((item_id, predictor(user_id, item_id)))

        top_candidates = sorted(candidates, key=lambda pair: pair[1], reverse=True)[:top_n]
        return [
            Recommendation(
                rank=rank,
                item_id=item_id,
                title=str(self.dataset.item_titles.get(item_id, "")),
                predicted_rating=score,
            )
            for rank, (item_id, score) in enumerate(top_candidates, start=1)
        ]

    def _predictor_for(self, method: str):
        if method == "user":
            return self.predict_user_based
        if method == "item":
            return self.predict_item_based
        raise ValueError("method must be 'user' or 'item'.")

    def _user_index(self, user_id: int) -> int:
        return self.dataset.user_to_index[int(user_id)]

    def _item_index(self, item_id: int) -> int:
        return self.dataset.item_to_index[int(item_id)]

    @staticmethod
    def _clip_rating(value: float) -> float:
        if np.isnan(value):
            return 3.0
        return float(np.clip(value, 1.0, 5.0))


def _cosine_similarity_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1)
    denominator = norms[:, None] * norms[None, :]
    similarity = matrix @ matrix.T
    return np.divide(
        similarity,
        denominator,
        out=np.zeros_like(similarity),
        where=denominator > 0,
    )


def _top_k_nonzero(values: np.ndarray, k: int) -> np.ndarray:
    candidate_indices = np.flatnonzero(values != 0)
    if candidate_indices.size <= k:
        return candidate_indices
    sorted_candidates = candidate_indices[np.argsort(np.abs(values[candidate_indices]))]
    return sorted_candidates[-k:]
