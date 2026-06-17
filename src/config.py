"""Project configuration for the MovieLens-100k recommender."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DATA_DIR = PROJECT_ROOT / "ml-100k"
PARENT_DATA_DIR = PROJECT_ROOT.parent / "ml-100k"
DEFAULT_DATA_DIR = PROJECT_DATA_DIR if PROJECT_DATA_DIR.exists() else PARENT_DATA_DIR
DATA_DIR = Path(os.environ.get("MOVIELENS_DATA_DIR", DEFAULT_DATA_DIR))
RESULTS_DIR = PROJECT_ROOT / "results"

RATINGS_FILE = DATA_DIR / "u.data"
ITEMS_FILE = DATA_DIR / "u.item"
USERS_FILE = DATA_DIR / "u.user"

RANDOM_SEED = 42
TEST_SIZE = 0.2
NEIGHBOR_COUNT = 30
RECOMMEND_USER_ID = 1
RECOMMEND_TOP_N = 10
