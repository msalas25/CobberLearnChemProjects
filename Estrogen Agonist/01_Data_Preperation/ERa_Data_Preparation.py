
import pandas as pd
from pathlib import Path

data = Path(
    r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data"
)

activity = pd.read_csv(
    data / "ERa_activity_EPA_structures.csv",
    dtype=str
)

print("\n--- UPDATING ERα ACTIVITY LABELS ---")

# Convert hit scores to numbers
activity["hitc_numeric"] = pd.to_numeric(
    activity["hitc"], errors="coerce"
)

# Apply the new provisional activity threshold
activity["updated_activity_class"] = "Inactive"

activity.loc[
    activity["hitc_numeric"] >= 0.90,
    "updated_activity_class"
] = "Active"

# Keep records with missing scores or unable-to-fit
# results separate from inactive records
activity.loc[
    activity["hitc_numeric"].isna()
    | activity["fitc"].eq("2"),
    "updated_activity_class"
] = "Unresolved"

print("\n--- RECORD-LEVEL RESULTS ---")
print(
    activity["updated_activity_class"].value_counts(
        dropna=False
    )
)

# Count unique activity labels for each chemical
key = "dsstox_substance_id"

mapped = activity.dropna(subset=[key]).copy()

label_counts = (
    mapped.groupby(key)["updated_activity_class"]
    .nunique()
)

conflicting_ids = set(
    label_counts[label_counts > 1].index
)

# Chemicals with one consistent, resolved label
consistent = (
    mapped[~mapped[key].isin(conflicting_ids)]
    .groupby(key, as_index=False)
    .agg(
        activity_label=("updated_activity_class", "first")
    )
)

consistent = consistent[
    consistent["activity_label"].isin(
        ["Active", "Inactive"]
    )
]

print("\n--- CHEMICAL-LEVEL RESULTS ---")
print("Unique mapped chemicals:", mapped[key].nunique())
print("Chemicals with conflicting labels:", len(conflicting_ids))
print("Chemicals with consistent resolved labels:", len(consistent))

print("\nLabel distribution:")
print(consistent["activity_label"].value_counts())

print("\nReview finished!")



# Save updated labels and conflict status

print("\n--- SAVING UPDATED LABELS ---")

master = pd.read_csv(
    data / "ERa_master_chemical_dataset.csv",
    dtype={"dsstox_substance_id": str}
)

# Preserve the previous master dataset
# and create a revised version.
master = master.drop(
    columns=["activity_label", "has_activity_label", "ml_eligible"],
    errors="ignore"
)

master = master.merge(
    consistent[[key, "activity_label"]],
    on=key,
    how="left",
    validate="one_to_one"
)

master["chemical_label_conflict"] = (
    master[key].isin(conflicting_ids)
)

master["has_activity_label"] = (
    master["activity_label"].notna()
)

master["ml_eligible_preliminary"] = (
    master["has_activity_label"]
    & master["has_morgan_fingerprint"]
)

output = data / "ERa_master_chemical_dataset_updated.csv"

master.to_csv(output, index=False)

print("Total chemicals:", len(master))
print("Unique DTXSIDs:", master[key].nunique())

print(
    "Chemicals with consistent labels:",
    master["has_activity_label"].sum()
)

print(
    "Chemicals with fingerprints and labels:",
    master["ml_eligible_preliminary"].sum()
)

print(
    "Chemicals with conflicting labels:",
    master["chemical_label_conflict"].sum()
)

print("\nSaved:", output)
print("\nFinished!")



print("\n--- UPDATED STRUCTURE CONFLICT CHECK ---")

# Keep chemicals with labels and valid fingerprints
eligible = master[
    master["ml_eligible_preliminary"]
].copy()

# Find standardized structures with different labels
structure_counts = (
    eligible.groupby("qsar_ready_smiles")["activity_label"]
    .nunique()
)

conflicting_smiles = set(
    structure_counts[structure_counts > 1].index
)

eligible["structure_label_conflict"] = (
    eligible["qsar_ready_smiles"].isin(
        conflicting_smiles
    )
)

cleaned = eligible[
    ~eligible["structure_label_conflict"]
].copy()

print("Preliminary eligible chemicals:", len(eligible))
print("Conflicting structure groups:", len(conflicting_smiles))

print(
    "Chemicals affected by structure conflicts:",
    eligible["structure_label_conflict"].sum()
)

print("Remaining chemicals:", len(cleaned))

print("\nFinal candidate label distribution:")
print(cleaned["activity_label"].value_counts())

print(
    "\nUnique standardized structures:",
    cleaned["qsar_ready_smiles"].nunique()
)

# Save updated conflict flags in the master dataset
master["structure_label_conflict"] = (
    master["qsar_ready_smiles"].isin(
        conflicting_smiles
    )
)

master["ml_eligible_final_candidate"] = (
    master["ml_eligible_preliminary"]
    & ~master["structure_label_conflict"]
)

master.to_csv(
    data / "ERa_master_chemical_dataset_updated.csv",
    index=False
)

print("\nUpdated master dataset saved!")
print("Finished!")



import numpy as np

print("\n--- CREATING UPDATED ML ARRAYS ---")

# Load the original fingerprint metadata and matrix
metadata = pd.read_csv(
    data / "ERa_Morgan_metadata.csv",
    dtype={"DTXSID": str}
)

fingerprints = np.load(
    data / "ERa_Morgan_fingerprints.npy"
)

assert len(metadata) == len(fingerprints)
assert metadata["DTXSID"].is_unique

# Map each chemical to its fingerprint row
metadata["fingerprint_index"] = np.arange(len(metadata))

aligned = cleaned.merge(
    metadata[["DTXSID", "fingerprint_index"]],
    left_on="dsstox_substance_id",
    right_on="DTXSID",
    how="left",
    validate="one_to_one"
)

assert aligned["fingerprint_index"].notna().all()

indices = aligned["fingerprint_index"].astype(int).to_numpy()

X = fingerprints[indices]

y = aligned["activity_label"].map({
    "Active": 1,
    "Inactive": 0
}).to_numpy(dtype=int)

assert len(X) == len(y) == len(aligned)

# Save updated arrays
np.save(data / "ERa_ML_X_final.npy", X)
np.save(data / "ERa_ML_y_final.npy", y)

aligned.to_csv(
    data / "ERa_ML_final_chemicals.csv",
    index=False
)

print("Feature matrix:", X.shape)
print("Label array:", y.shape)

print("Active:", int(y.sum()))
print("Inactive:", int((y == 0).sum()))

print(
    "Unique structures:",
    aligned["qsar_ready_smiles"].nunique()
)

print("\nUpdated ML files saved!")



# ==========================================
# EXPORT DATASET FOR RESEARCH PARTNERS
# ==========================================

import pandas as pd

print("\n--- EXPORTING PARTNER DATASET ---")

# Load the updated master chemical dataset
partner_data = pd.read_csv(
    data / "ERa_master_chemical_dataset_updated.csv",
    dtype={"dsstox_substance_id": str, "casn": str}
)

# Load original assay records
assay = pd.read_csv(
    data / "ERa_activity_EPA_structures.csv",
    dtype={"dsstox_substance_id": str}
)

assay["hitc"] = pd.to_numeric(
    assay["hitc"], errors="coerce"
)

# Summarize the measured agonist assay records
assay_summary = (
    assay.dropna(subset=["dsstox_substance_id"])
    .groupby("dsstox_substance_id", as_index=False)
    .agg(
        agonist_hitc_min=("hitc", "min"),
        agonist_hitc_max=("hitc", "max"),
        agonist_hitc_mean=("hitc", "mean"),
        agonist_measurement_count=("m4id", "count"),
        agonist_fit_codes=(
            "fitc",
            lambda x: "; ".join(
                sorted(set(x.dropna().astype(str)))
            )
        )
    )
)

partner_data = partner_data.merge(
    assay_summary,
    on="dsstox_substance_id",
    how="left",
    validate="one_to_one"
)

# Add assay information
partner_data["activity_assay"] = (
    "Tox21 ERa BLA Agonist Ratio"
)
partner_data["activity_aeid"] = 785
partner_data["viability_assay"] = (
    "ERa BLA Antagonist Viability"
)
partner_data["viability_aeid"] = 787

# Make missing or excluded labels clear
partner_data["activity_label"] = (
    partner_data["activity_label"].fillna("Unresolved")
)

# Keep the most useful columns
columns = [
    "dsstox_substance_id",
    "chemical_name",
    "casn",
    "original_smiles",
    "qsar_ready_smiles",
    "activity_assay",
    "activity_aeid",
    "activity_label",
    "agonist_hitc_min",
    "agonist_hitc_max",
    "agonist_hitc_mean",
    "agonist_fit_codes",
    "agonist_measurement_count",
    "viability_assay",
    "viability_aeid",
    "viability_record_count",
    "viability_hitc_mean",
    "viability_hitc_min",
    "viability_hitc_max",
    "has_morgan_fingerprint",
    "has_viability_record",
    "chemical_label_conflict",
    "structure_label_conflict",
    "ml_eligible_final_candidate"
]

# Check that required columns exist
missing = [
    col for col in columns
    if col not in partner_data.columns
]

if missing:
    raise ValueError(
        f"Missing expected columns: {missing}"
    )

partner_data = partner_data[columns].copy()

# Export one row per chemical
output = data / "ERa_Shared_Chemical_Dataset.csv"

partner_data.to_csv(
    output,
    index=False
)

print("Total chemicals:", len(partner_data))
print("Unique DTXSIDs:",
      partner_data["dsstox_substance_id"].nunique())

print("ML-eligible chemicals:",
      partner_data["ml_eligible_final_candidate"].sum())

print("Original SMILES available:",
      partner_data["original_smiles"].notna().sum())

print("QSAR-ready SMILES available:",
      partner_data["qsar_ready_smiles"].notna().sum())

print("\nSaved to:", output)
print("\nPartner dataset export complete!")
