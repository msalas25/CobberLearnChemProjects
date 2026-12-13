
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

X = np.load(data / "ERa_Morgan_fingerprints.npy")

print("\n--- VERIFYING ML DATASET ---")

print("Master chemicals:", len(master))
print("Fingerprint metadata rows:", len(metadata))
print("Fingerprint matrix shape:", X.shape)

print("\n--- IDENTIFIER CHECK ---")

print(
    "Duplicate master DTXSIDs:",
    master["dsstox_substance_id"].duplicated().sum()
)

print(
    "Duplicate fingerprint DTXSIDs:",
    metadata["DTXSID"].duplicated().sum()
)

print(
    "Fingerprint rows match metadata:",
    len(X) == len(metadata)
)

eligible = master[
    master["ml_eligible"].astype(str).str.lower() == "true"
].copy()

fingerprint_ids = set(metadata["DTXSID"].dropna())

missing = eligible[
    ~eligible["dsstox_substance_id"].isin(fingerprint_ids)
]

print("\n--- ELIGIBILITY CHECK ---")

print("ML-eligible chemicals:", len(eligible))
print("Eligible chemicals missing fingerprints:", len(missing))

print("\nEligible activity labels:")
print(eligible["activity_label"].value_counts(dropna=False))

print("\n--- EXCLUDED CHEMICALS ---")

print(
    "Missing fingerprints:",
    (~master["has_morgan_fingerprint"].astype(str)
     .str.lower().eq("true")).sum()
)

print(
    "Missing consistent activity labels:",
    master["activity_label"].isna().sum()
)

print("\nVerification finished!")
