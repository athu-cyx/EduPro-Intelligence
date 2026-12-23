import json
import unittest
import pandas as pd
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score, silhouette_score
from components.validation import DATA, training_data, comparison, validate_profiles
from components.student_search import matches


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA / "segmented_learners.csv")
        cls.ids = sorted(cls.df.UserID)

    def test_search(self):
        self.assertEqual(matches(self.ids, "42")[0], "U00042")
        self.assertEqual(matches(self.ids, " u00042 "), ["U00042"])
        self.assertEqual(matches(self.ids, "99999"), [])
        self.assertEqual(matches(self.ids, ""), self.ids)

    def test_invalid_profiles(self):
        for frame in [self.df.drop(columns="Cluster"), self.df.iloc[:0],
                      self.df.assign(UserID="X"), self.df.assign(TotalCourses=-1)]:
            with self.assertRaises(ValueError):
                validate_profiles(frame)

    def test_cluster_metrics(self):
        X, y = training_data(self.df.iloc[::-1])
        self.assertEqual(X.shape, (1380, 22))
        self.assertAlmostEqual(silhouette_score(X, y), .37818, places=4)
        self.assertAlmostEqual(davies_bouldin_score(X, y), 1.05565, places=4)
        self.assertAlmostEqual(calinski_harabasz_score(X, y), 892.762, places=2)

    def test_holdout(self):
        path = DATA.parents[1] / "reports/evaluation/evaluation_metrics.json"
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = comparison(report)
        self.assertEqual([r["Change (pp)"] for r in rows], ["+0.25", "-0.05"])
        with self.assertRaises(ValueError):
            comparison(dict(report, baseline_hit_rate_at_5=2))
