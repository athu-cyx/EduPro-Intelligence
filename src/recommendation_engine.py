from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from src.clustering import load_features

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "recommendations"

WEIGHTS = {
    "ContentScore": 0.35,
    "ClusterScore": 0.30,
    "SimilarityScore": 0.20,
    "RatingScore": 0.15
}

NEIGHBOR_COUNT = 30

LEVELS = [
    "Beginner",
    "Intermediate",
    "Advanced"
]


class RecommendationEngine:

    def __init__(
        self,
        courses,
        merged,
        user_ids,
        X,
        feature_user_ids,
        labels
    ):

        self.courses = courses.copy()

        self.courses["CourseID"] = (
            self.courses["CourseID"].astype(str)
        )

        if "CourseName" not in self.courses.columns:
            self.courses["CourseName"] = (
                self.courses["CourseID"]
            )

        self.courses = (
            self.courses
            .sort_values("CourseID")
            .reset_index(drop=True)
        )

        self.user_ids = np.asarray(
            user_ids,
            dtype=str
        )

        self.feature_user_ids = np.asarray(
            feature_user_ids,
            dtype=str
        )

        self.labels = np.asarray(
            labels,
            dtype=int
        )

        self.X = np.asarray(
            X,
            dtype=float
        )

        if len(self.X) != len(self.feature_user_ids):
            raise ValueError("Feature ID count mismatch")

        if len(self.labels) != len(self.X):
            raise ValueError("Cluster label count mismatch")

        if len(set(self.user_ids)) != len(self.user_ids):
            raise ValueError("Duplicate learner IDs")

        if len(set(self.feature_user_ids)) != len(
            self.feature_user_ids
        ):
            raise ValueError("Duplicate feature IDs")

        if self.courses["CourseID"].duplicated().any():
            raise ValueError("Duplicate course IDs")

        if not np.isfinite(self.X).all():
            raise ValueError("Invalid learner features")

        self.user_index = {
            uid: i
            for i, uid in enumerate(self.user_ids)
        }

        self.course_index = {
            cid: i
            for i, cid in enumerate(
                self.courses["CourseID"]
            )
        }

        self.feature_index = {
            uid: i
            for i, uid in enumerate(
                self.feature_user_ids
            )
        }

        self.cluster_map = dict(
            zip(
                self.feature_user_ids,
                self.labels
            )
        )

        self.interactions = (
            self.build_interaction_matrix(merged)
        )

        active = self.interactions.sum(axis=1) > 0

        if not active.any():
            raise ValueError("No enrollment history")

        self.global_popularity = (
            self.interactions[active].mean(axis=0)
        )

        self.feature_rows = np.array([
            self.user_index[uid]
            for uid in self.feature_user_ids
        ], dtype=int)

        self.normalized_features = normalize(
            self.X
        )

        self.course_content = pd.get_dummies(
            self.courses[
                [
                    "CourseCategory",
                    "CourseType",
                    "CourseLevel"
                ]
            ],
            dtype=float
        ).to_numpy()

        self.cluster_popularity = (
            self.build_cluster_popularity()
        )

        ratings = pd.to_numeric(
            self.courses["CourseRating"],
            errors="raise"
        )

        if not ratings.between(0, 5).all():
            raise ValueError("Invalid course rating")

        self.rating_scores = (
            ratings.to_numpy() / 5
        )


    def build_interaction_matrix(self, merged):

        history = merged[
            ["UserID", "CourseID"]
        ].copy()

        history["UserID"] = (
            history["UserID"].astype(str)
        )

        history["CourseID"] = (
            history["CourseID"].astype(str)
        )

        history = history.drop_duplicates()

        rows = history["UserID"].map(
            self.user_index
        )

        columns = history["CourseID"].map(
            self.course_index
        )

        if rows.isna().any() or columns.isna().any():
            raise ValueError("Invalid enrollment IDs")

        matrix = np.zeros(
            (
                len(self.user_ids),
                len(self.courses)
            ),
            dtype=float
        )

        matrix[
            rows.to_numpy(dtype=int),
            columns.to_numpy(dtype=int)
        ] = 1.0

        return matrix


    def build_cluster_popularity(self):

        popularity = {}

        for label in np.unique(self.labels):

            if label < 0:
                continue

            members = self.feature_rows[
                self.labels == label
            ]

            popularity[int(label)] = (
                self.interactions[members]
                .mean(axis=0)
            )

        return popularity


    def content_scores(self, row):

        enrolled = self.interactions[row]

        if enrolled.sum() == 0:
            return self.global_popularity.copy()

        preference_vector = (
            enrolled @ self.course_content
        ).reshape(1, -1)

        scores = cosine_similarity(
            preference_vector,
            self.course_content
        ).ravel()

        return np.clip(scores, 0, 1)


    def similar_learner_scores(self, user_id):

        if user_id not in self.feature_index:
            return self.global_popularity.copy()

        feature_row = self.feature_index[user_id]

        similarity = (
            self.normalized_features
            @ self.normalized_features[feature_row]
        )

        similarity = np.maximum(
            similarity,
            0
        )

        # Exclude the selected learner.

        similarity[feature_row] = 0

        neighbors = np.argsort(
            -similarity,
            kind="stable"
        )[:NEIGHBOR_COUNT]

        neighbors = neighbors[
            similarity[neighbors] > 0
        ]

        if len(neighbors) == 0:
            return self.global_popularity.copy()

        weights = similarity[neighbors]

        neighbor_history = self.interactions[
            self.feature_rows[neighbors]
        ]

        scores = np.average(
            neighbor_history,
            axis=0,
            weights=weights
        )

        return np.clip(scores, 0, 1)


    def rank(self, user_id):

        user_id = str(user_id)

        if user_id not in self.user_index:
            raise ValueError(
                f"Unknown learner: {user_id}"
            )

        row = self.user_index[user_id]

        cluster = int(
            self.cluster_map.get(user_id, -1)
        )

        content = self.content_scores(row)

        cluster_scores = (
            self.cluster_popularity.get(
                cluster,
                self.global_popularity
            )
        )

        similar = (
            self.similar_learner_scores(user_id)
        )

        scores = (
            content * WEIGHTS["ContentScore"]
            + cluster_scores * WEIGHTS["ClusterScore"]
            + similar * WEIGHTS["SimilarityScore"]
            + self.rating_scores * WEIGHTS["RatingScore"]
        )

        result = self.courses[
            [
                "CourseID",
                "CourseName",
                "CourseCategory",
                "CourseType",
                "CourseLevel",
                "CourseRating"
            ]
        ].copy()

        result.insert(0, "UserID", user_id)

        result["Cluster"] = cluster
        result["ContentScore"] = content
        result["ClusterScore"] = cluster_scores
        result["SimilarityScore"] = similar
        result["RatingScore"] = self.rating_scores
        result["RecommendationScore"] = scores

        # Never recommend an already enrolled course.

        result = result.loc[
            self.interactions[row] == 0
        ].copy()

        result = result.sort_values(
            ["RecommendationScore", "CourseID"],
            ascending=[False, True]
        ).reset_index(drop=True)

        result.insert(
            1,
            "Rank",
            np.arange(1, len(result) + 1)
        )

        return result

