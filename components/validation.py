import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def validate_profiles(frame):
    required = {"UserID", "TotalCourses", "Segment", "Cluster",
                "PreferredCategory", "PreferredLevel", "EligibleForTraining"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Empty profiles or incomplete learner records.")
    if not frame.UserID.is_unique or frame.UserID.astype(str).str.strip().eq("").any():
        raise ValueError("Blank or duplicate student IDs.")
    for name in ("TotalCourses", "Cluster"):
        values = frame[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values % 1).any():
            raise ValueError(f"Invalid values in {name}.")


def training_data(frame):
    validate_profiles(frame)
    with np.load(DATA / "preprocessed_features.npz", allow_pickle=False) as data:
        X = data["X"]
        ids = data["user_ids"].astype(str)
        mask = data["training_mask"].astype(bool)
    if len(set(ids)) != len(ids) or set(ids) != set(frame.UserID):
        raise ValueError("Profile IDs do not match model features.")
    aligned = frame.set_index("UserID").loc[ids]
    if X.ndim != 2 or len(X) != len(ids) or not np.isfinite(X).all():
        raise ValueError("Invalid feature matrix.")
    if not np.array_equal(mask, aligned.EligibleForTraining.to_numpy()):
        raise ValueError("Training membership mismatch.")
    y = aligned.Cluster.to_numpy()[mask]
    if not 1 < len(np.unique(y)) < len(y):
        raise ValueError("Invalid number of training clusters.")
    return X[mask], y


def comparison(report):
    rows = []
    for metric, label in (("hit_rate", "Hit rate@5"), ("precision", "Precision@5")):
        a, b = [float(report[f"{model}_{metric}_at_5"])
                for model in ("personalized", "baseline")]
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("Invalid evaluation rate.")
        rows.append({"Metric": label, "Personalized": f"{a:.2%}",
                     "Baseline": f"{b:.2%}", "Change (pp)": f"{100*(a-b):+.2f}"})
    return rows
