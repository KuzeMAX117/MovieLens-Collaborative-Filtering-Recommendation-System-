"""PyCharm entry point for the MovieLens-100k collaborative filtering project."""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.collaborative_filtering import CollaborativeFiltering, Recommendation
from src.data_loader import (
    build_rating_matrix,
    dataset_summary,
    load_movielens,
    train_test_split,
)
from src.evaluation import evaluate_predictions, measure_time


def main() -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("MovieLens-100k Collaborative Filtering Recommendation System")
    print("=" * 72)
    print(f"Data directory: {config.DATA_DIR}")
    print(f"Results directory: {config.RESULTS_DIR}")
    print()

    dataset = load_movielens(
        ratings_file=config.RATINGS_FILE,
        items_file=config.ITEMS_FILE,
        users_file=config.USERS_FILE,
    )
    summary = dataset_summary(dataset)
    _print_dataset_summary(summary)

    train, test = train_test_split(
        dataset.ratings,
        test_size=config.TEST_SIZE,
        random_seed=config.RANDOM_SEED,
    )
    print(f"Train ratings: {len(train)}")
    print(f"Test ratings: {len(test)}")
    print(f"Random seed: {config.RANDOM_SEED}")
    print(f"Neighbor count K: {config.NEIGHBOR_COUNT}")
    print()

    matrix_bundle = build_rating_matrix(train, dataset)
    model = CollaborativeFiltering(
        dataset=dataset,
        matrix_bundle=matrix_bundle,
        neighbor_count=config.NEIGHBOR_COUNT,
    )

    metrics_rows = []

    with measure_time() as user_fit_time:
        model.fit_user_based()
    with measure_time() as user_predict_time:
        user_predictions = model.predict_many(test, method="user")
    metrics_rows.append(
        _build_metrics_row(
            algorithm="User-based CF",
            y_true=test["rating"].to_numpy(dtype=float),
            y_pred=user_predictions,
            similarity_seconds=user_fit_time.elapsed_seconds,
            prediction_seconds=user_predict_time.elapsed_seconds,
        )
    )

    with measure_time() as item_fit_time:
        model.fit_item_based()
    with measure_time() as item_predict_time:
        item_predictions = model.predict_many(test, method="item")
    metrics_rows.append(
        _build_metrics_row(
            algorithm="Item-based CF",
            y_true=test["rating"].to_numpy(dtype=float),
            y_pred=item_predictions,
            similarity_seconds=item_fit_time.elapsed_seconds,
            prediction_seconds=item_predict_time.elapsed_seconds,
        )
    )

    metrics_df = pd.DataFrame(metrics_rows)
    _print_metrics(metrics_df)

    recommendations = model.recommend_for_user(
        user_id=config.RECOMMEND_USER_ID,
        top_n=config.RECOMMEND_TOP_N,
        method="item",
    )
    _print_recommendations(config.RECOMMEND_USER_ID, recommendations)

    metrics_path = config.RESULTS_DIR / "metrics.csv"
    recommendations_path = (
        config.RESULTS_DIR / f"recommendations_user_{config.RECOMMEND_USER_ID}.csv"
    )
    summary_path = config.RESULTS_DIR / "run_summary.txt"

    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    _recommendations_to_frame(recommendations).to_csv(
        recommendations_path,
        index=False,
        encoding="utf-8-sig",
    )
    _write_run_summary(
        summary_path=summary_path,
        summary=summary,
        train_count=len(train),
        test_count=len(test),
        metrics_df=metrics_df,
        user_id=config.RECOMMEND_USER_ID,
        recommendations=recommendations,
    )

    print()
    print("Saved result files:")
    print(f"- {metrics_path}")
    print(f"- {recommendations_path}")
    print(f"- {summary_path}")


def _build_metrics_row(
    algorithm: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    similarity_seconds: float,
    prediction_seconds: float,
) -> dict[str, float | str]:
    metrics = evaluate_predictions(y_true, y_pred)
    return {
        "algorithm": algorithm,
        "rmse": round(metrics["rmse"], 4),
        "mae": round(metrics["mae"], 4),
        "similarity_seconds": round(similarity_seconds, 4),
        "prediction_seconds": round(prediction_seconds, 4),
    }


def _print_dataset_summary(summary: dict[str, float | int]) -> None:
    print("Dataset summary:")
    print(f"- Ratings: {summary['rating_count']}")
    print(f"- Users: {summary['user_count']}")
    print(f"- Movies: {summary['item_count']}")
    print(f"- Rating range: {summary['min_rating']} to {summary['max_rating']}")
    print(f"- Mean rating: {summary['mean_rating']:.4f}")
    print(f"- Matrix density: {summary['density']:.4%}")
    print()


def _print_metrics(metrics_df: pd.DataFrame) -> None:
    print("Evaluation metrics:")
    print(metrics_df.to_string(index=False))
    print()


def _print_recommendations(user_id: int, recommendations: list[Recommendation]) -> None:
    print(f"Top-{len(recommendations)} recommendations for user {user_id}:")
    for recommendation in recommendations:
        print(
            f"{recommendation.rank:>2}. "
            f"[{recommendation.item_id}] "
            f"{recommendation.title} "
            f"(predicted rating: {recommendation.predicted_rating:.3f})"
        )


def _recommendations_to_frame(recommendations: list[Recommendation]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "rank": rec.rank,
                "item_id": rec.item_id,
                "title": rec.title,
                "predicted_rating": round(rec.predicted_rating, 4),
            }
            for rec in recommendations
        ]
    )


def _write_run_summary(
    summary_path: Path,
    summary: dict[str, float | int],
    train_count: int,
    test_count: int,
    metrics_df: pd.DataFrame,
    user_id: int,
    recommendations: list[Recommendation],
) -> None:
    lines = [
        "MovieLens-100k Collaborative Filtering Recommendation System",
        "",
        "Dataset summary",
        f"Ratings: {summary['rating_count']}",
        f"Users: {summary['user_count']}",
        f"Movies: {summary['item_count']}",
        f"Rating range: {summary['min_rating']} to {summary['max_rating']}",
        f"Mean rating: {summary['mean_rating']:.4f}",
        f"Matrix density: {summary['density']:.4%}",
        "",
        "Experiment setting",
        f"Train ratings: {train_count}",
        f"Test ratings: {test_count}",
        f"Random seed: {config.RANDOM_SEED}",
        f"Neighbor count K: {config.NEIGHBOR_COUNT}",
        "",
        "Evaluation metrics",
        metrics_df.to_string(index=False),
        "",
        f"Top-{len(recommendations)} recommendations for user {user_id}",
    ]
    for rec in recommendations:
        lines.append(
            f"{rec.rank}. [{rec.item_id}] {rec.title} "
            f"(predicted rating: {rec.predicted_rating:.3f})"
        )
    summary_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
