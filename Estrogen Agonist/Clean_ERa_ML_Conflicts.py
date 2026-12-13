
import pandas as pd
import numpy as np
from pathlib import Path

data = Path(
    r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data"
)

aligned = pd.read_csv(
    data / "ERa_ML_aligned_chemicals.csv",
    dtype={"dsstox_substance_id": str}
)

conflicts = pd.read_csv(
    data / "ERa_structure_label_conflicts.csv",
    dtype={"dsstox_substance_id": str}
)

X = np.load(data / "ERa_ML_X.npy")
y = np.load(data / "ERa_ML_y.npy")

assert len(aligned) == len(X) == len(y)

# Identify all chemicals in conflicting structure groups
conflict_ids = set(
    conflicts["dsstox_substance_id"].dropna()
)

# Keep chemicals without structure-level conflicts
keep = ~aligned["dsstox_substance_id"].isin(
    conflict_ids
)

cleaned = aligned.loc[keep].copy()

# Preserve the original row order
X_clean = X[keep.to_numpy()]
y_clean = y[keep.to_numpy()]

assert len(cleaned) == len(X_clean) == len(y_clean)

# Verify that no conflicting structure labels remain
remaining_conflicts = (
    cleaned.groupby("qsar_ready_smiles")["activity_label"]
    .nunique()
)

assert (remaining_conflicts <= 1).all(), (
    "Conflicting structure labels remain!"
)

# Save new files
np.save(data / "ERa_ML_X_clean.npy", X_clean)
np.save(data / "ERa_ML_y_clean.npy", y_clean)

cleaned.to_csv(
    data / "ERa_ML_cleaned_chemicals.csv",
    index=False
)

print("\n--- CLEANED ML DATASET ---")

print("Original chemicals:", len(aligned))
print("Excluded conflicting chemicals:", len(aligned) - len(cleaned))
print("Remaining chemicals:", len(cleaned))

print("\nFeature matrix:", X_clean.shape)
print("Labels:", y_clean.shape)

print("\nActive:", int(y_clean.sum()))
print("Inactive:", int((y_clean == 0).sum()))

print(
    "Unique standardized structures:",
    cleaned["qsar_ready_smiles"].nunique()
)

print("\nCleaned files saved successfully!")


# Review original assay fit codes
activity = pd.read_csv(
    data / "ERa_activity_EPA_structures.csv",
    dtype=str
)

print("\n--- ASSAY FIT CODE REVIEW ---")

print("\nFit code distribution:")
print(activity["fitc"].value_counts(dropna=False))

print("\nFit codes by activity classification:")
print(
    pd.crosstab(
        activity["fitc"],
        activity["activity_class"],
        dropna=False
    )
)

print("\n--- FITC 15 RECORDS ---")

fit15 = activity[activity["fitc"] == "15"].copy()

fit15["hitc_numeric"] = pd.to_numeric(
    fit15["hitc"], errors="coerce"
)

print("Total fitc 15 records:", len(fit15))

print(
    "Fitc 15 with hitc >= 0.5:",
    (fit15["hitc_numeric"] >= 0.5).sum()
)

print("\nReview finished!")



print("\n--- ACTIVITY THRESHOLD CHECK ---")

activity["hitc_numeric"] = pd.to_numeric(
    activity["hitc"], errors="coerce"
)

print("\nHit score distribution:")
print(activity["hitc_numeric"].describe())

print("\nClassification comparison:")

for cutoff in [0.5, 0.9]:
    active = (
        activity["hitc_numeric"] >= cutoff
    ).sum()

    print(f"\nCutoff: {cutoff}")
    print("Active records:", active)
    print("Below cutoff:", (
        activity["hitc_numeric"] < cutoff
    ).sum())

print("\nUnique hit scores:")
print(
    activity["hitc_numeric"]
    .value_counts()
    .head(15)
)

print("\nFinished!")
