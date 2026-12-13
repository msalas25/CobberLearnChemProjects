
import pandas as pd
from pathlib import Path

data = Path(
    r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data"
)

print("\n--- BUILDING ERα MASTER DATASET ---")

# Load datasets
activity = pd.read_csv(
    data / "ERa_activity_EPA_structures.csv",
    dtype=str
)

viability = pd.read_csv(
    data / "ERa_viability_chemical_mapping.csv",
    dtype=str
)

labels = pd.read_csv(
    data / "ERa_consistent_chemical_labels.csv",
    dtype=str
)

fingerprints = pd.read_csv(
    data / "ERa_Morgan_metadata.csv",
    dtype=str
)

key = "dsstox_substance_id"

# 1. Create one row per identified chemical
chemicals = activity.dropna(subset=[key]).copy()

chemicals = chemicals.groupby(key, as_index=False).agg(
    chemical_name=("chemical_name", "first"),
    casn=("casn", "first"),
    original_smiles=("SMILES", "first"),
    qsar_ready_smiles=("QSAR_READY_SMILES", "first"),
    activity_record_count=("m5id", "count")
)

print("Unique chemicals:", len(chemicals))

# 2. Summarize viability measurements
viability["hitc_numeric"] = pd.to_numeric(
    viability["hitc"], errors="coerce"
)

viability_summary = (
    viability.dropna(subset=[key])
    .groupby(key, as_index=False)
    .agg(
        viability_record_count=("m5id", "count"),
        viability_hitc_mean=("hitc_numeric", "mean"),
        viability_hitc_min=("hitc_numeric", "min"),
        viability_hitc_max=("hitc_numeric", "max")
    )
)

# 3. Attach consistent activity labels
labels = labels.rename(
    columns={"activity_class": "activity_label"}
)

master = chemicals.merge(
    labels[[key, "activity_label"]],
    on=key,
    how="left",
    validate="one_to_one"
)

# 4. Attach viability summary
master = master.merge(
    viability_summary,
    on=key,
    how="left",
    validate="one_to_one"
)

# 5. Check valid Morgan fingerprint availability
valid_fingerprints = set(
    fingerprints["DTXSID"].dropna()
)

master["has_morgan_fingerprint"] = (
    master[key].isin(valid_fingerprints)
)

# 6. Flag missing or unresolved information
master["has_viability_record"] = (
    master["viability_record_count"].notna()
)

master["has_activity_label"] = (
    master["activity_label"].notna()
)

master["has_qsar_ready_smiles"] = (
    master["qsar_ready_smiles"].notna()
)

master["ml_eligible"] = (
    master["has_morgan_fingerprint"]
    & master["has_activity_label"]
)

# 7. Save master dataset
output = data / "ERa_master_chemical_dataset.csv"

master.to_csv(output, index=False)

# 8. Report results
print("\n--- MASTER DATASET RESULTS ---")

print("Total chemicals:", len(master))

print(
    "Unique DTXSIDs:",
    master[key].nunique()
)

print(
    "Chemicals with viability records:",
    master["has_viability_record"].sum()
)

print(
    "Chemicals missing viability records:",
    (~master["has_viability_record"]).sum()
)

print(
    "Chemicals with fingerprints:",
    master["has_morgan_fingerprint"].sum()
)

print(
    "Chemicals with consistent activity labels:",
    master["has_activity_label"].sum()
)

print(
    "Chemicals eligible for ML:",
    master["ml_eligible"].sum()
)

print("\nActivity label distribution:")
print(master["activity_label"].value_counts(
    dropna=False
))

print("\nSaved to:")
print(output)

print("\nFinished!")
