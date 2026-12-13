
import pandas as pd
import numpy as np
from pathlib import Path

data = Path(
    r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data"
)

master = pd.read_csv(
    data / "ERa_master_chemical_dataset.csv",
    dtype={"dsstox_substance_id": str}
)

metadata = pd.read_csv(
    data / "ERa_Morgan_metadata.csv",
    dtype={"DTXSID": str}
)

fingerprints = np.load(
    data / "ERa_Morgan_fingerprints.npy"
)

print("\n--- PREPARING ML ARRAYS ---")

# Keep chemicals with consistent provisional labels
eligible = master[
    master["ml_eligible"] == True
].copy()

# Match chemical IDs to fingerprint row positions
metadata = metadata.copy()
metadata["fingerprint_index"] = np.arange(
    len(metadata)
)

aligned = eligible.merge(
    metadata[["DTXSID", "fingerprint_index"]],
    left_on="dsstox_substance_id",
    right_on="DTXSID",
    how="left",
    validate="one_to_one"
)

assert aligned["fingerprint_index"].notna().all(), (
    "Some chemicals are missing fingerprints!"
)

# Build X using the correct fingerprint rows
indices = aligned["fingerprint_index"].astype(int).to_numpy()

X = fingerprints[indices]

# Active = 1, Inactive = 0
label_map = {
    "Active": 1,
    "Inactive": 0
}

y = aligned["activity_label"].map(label_map)

assert y.notna().all(), "Unexpected activity label found!"

y = y.astype(int).to_numpy()

assert len(X) == len(y) == len(aligned)

# Save aligned data
np.save(data / "ERa_ML_X.npy", X)
np.save(data / "ERa_ML_y.npy", y)

aligned.to_csv(
    data / "ERa_ML_aligned_chemicals.csv",
    index=False
)

print("Feature matrix shape:", X.shape)
print("Label array shape:", y.shape)

print("\nActive chemicals:", int(y.sum()))
print("Inactive chemicals:", int((y == 0).sum()))

print("\nUnique chemicals:",
      aligned["dsstox_substance_id"].nunique())

print("\nFiles saved successfully!")
print("\nPreparation finished!")
