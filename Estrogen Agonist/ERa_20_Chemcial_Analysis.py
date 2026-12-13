
from pathlib import Path
import pandas as pd
import joblib

# Project folders
project = Path.home() / "PycharmProjects" / "CobberLearnChemProjects"
data = project / "data"

# Load the 20 environmental chemicals
panel = pd.read_excel(
    data / "Environmental_candidate_panel.xlsx",
    sheet_name="Student panel"
)

identities = pd.read_excel(
    data / "Environmental_candidate_panel.xlsx",
    sheet_name="Identities"
)

# Load existing chemical datasets
master = pd.read_csv(
    data / "ERa_Shared_Chemical_Dataset.csv",
    low_memory=False
)

ml_chemicals = pd.read_csv(
    data / "ERa_ML_final_chemicals.csv"
)

# Load trained Random Forest model
saved_model = joblib.load(
    data / "ERa_Model_Reevaluation" / "ERa_Final_Model.joblib"
)

print("\n--- ENVIRONMENTAL CANDIDATES ---")
print(panel[["Candidate", "EPA DTXSID"]].to_string(index=False))
print("Total candidates:", len(panel))

print("\n--- MASTER DATASET COLUMNS ---")
print(master.columns.tolist())

print("\n--- ML DATASET COLUMNS ---")
print(ml_chemicals.columns.tolist())

print("\n--- STRUCTURE DATA COLUMNS ---")
print(identities.columns.tolist())

print("\n--- MODEL INFORMATION ---")
print("Model:", saved_model["model_name"])
print("Threshold:", saved_model["cutoff"])

print("\n--- AVAILABLE DATA FILES ---")
for file in data.iterdir():
    print(file.name)

print("\nAll files loaded successfully!")



# --------------------------------------------------
# CHECK THE 20 ENVIRONMENTAL CANDIDATES
# --------------------------------------------------

output = data / "ERa_Environmental_Candidate_Analysis"
output.mkdir(exist_ok=True)

panel["EPA DTXSID"] = panel["EPA DTXSID"].str.strip()

# Match candidates to our original agonist dataset
columns = [
    "dsstox_substance_id",
    "original_smiles",
    "qsar_ready_smiles",
    "activity_label",
    "agonist_hitc_min",
    "agonist_hitc_max",
    "agonist_hitc_mean",
    "agonist_measurement_count",
    "chemical_label_conflict"
]

candidate_results = panel.merge(
    master[columns],
    left_on="EPA DTXSID",
    right_on="dsstox_substance_id",
    how="left",
    validate="many_to_one"
)

# Check previous experimental testing
candidate_results["Previously tested in agonist assay"] = (
    candidate_results["dsstox_substance_id"].notna()
)

# Check overlap with the machine learning dataset
candidate_results["In original ML dataset"] = (
    candidate_results["EPA DTXSID"].isin(
        ml_chemicals["dsstox_substance_id"]
    )
)

# Check availability of QSAR-ready structures
candidate_results["QSAR-ready structure available"] = (
    candidate_results["qsar_ready_smiles"].notna()
)

# Check exact standardized structure overlap
candidate_results["Exact QSAR structure overlap"] = (
    candidate_results["qsar_ready_smiles"].notna()
    & candidate_results["qsar_ready_smiles"].isin(
        ml_chemicals["qsar_ready_smiles"].dropna()
    )
)

# Add thresholds
candidate_results["Experimental HITC threshold"] = 0.90
candidate_results["RF decision threshold"] = saved_model["cutoff"]

# Save preliminary results
candidate_results.to_csv(
    output / "20_Chemical_Preliminary_Check.csv",
    index=False
)

# Display results
print("\n--- CANDIDATE ELIGIBILITY CHECK ---")

display_columns = [
    "Candidate",
    "EPA DTXSID",
    "Previously tested in agonist assay",
    "In original ML dataset",
    "QSAR-ready structure available",
    "Exact QSAR structure overlap",
    "agonist_hitc_mean",
    "activity_label"
]

print(
    candidate_results[display_columns].to_string(index=False)
)

print("\n--- SUMMARY ---")
print("Total candidates:", len(candidate_results))

print(
    "Previously tested:",
    candidate_results[
        "Previously tested in agonist assay"
    ].sum()
)

print(
    "Not found in original agonist dataset:",
    (~candidate_results[
        "Previously tested in agonist assay"
    ]).sum()
)

print(
    "In original ML dataset:",
    candidate_results["In original ML dataset"].sum()
)

print(
    "QSAR-ready structures available:",
    candidate_results["QSAR-ready structure available"].sum()
)

print("\nResults saved to:", output)

# Inspect assay annotation workbook
print("\n--- ASSAY ANNOTATION SHEETS ---")

annotations = pd.ExcelFile(
    data / "assay_annotations_invitrodb_v4_3_AUG2025.xlsx"
)

print(annotations.sheet_names)

for sheet in annotations.sheet_names:
    preview = pd.read_excel(
        annotations,
        sheet_name=sheet,
        nrows=3
    )
    print("\nSheet:", sheet)
    print("Columns:", preview.columns.tolist())



# Export candidate identifiers for EPA batch search
panel["EPA DTXSID"].to_csv(
    output / "20_Candidate_DTXSIDs.txt",
    index=False,
    header=False
)

# Identify ER alpha agonist assay endpoints
assay_info = pd.read_excel(
    data / "assay_annotations_invitrodb_v4_3_AUG2025.xlsx",
    sheet_name="annotations_combined"
)

endpoint_names = assay_info[
    "assay_component_endpoint_name"
].astype(str)

mask = endpoint_names.str.contains(
    "ERa_BLA", case=False, na=False
)

era_endpoints = assay_info.loc[
    mask,
    [
        "aeid",
        "assay_component_endpoint_name",
        "cell_viability_assay"
    ]
].drop_duplicates()

print("\n--- ER ALPHA ASSAY ENDPOINTS ---")
print(era_endpoints.to_string(index=False))

print("\nDTXSID list saved to:")
print(output / "20_Candidate_DTXSIDs.txt")


# =====================================================
# FINAL ENVIRONMENTAL CANDIDATE ANALYSIS
# =====================================================

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
import numpy as np
import matplotlib.pyplot as plt

# Load EPA QSAR-ready structures
epa = pd.read_csv(
    data / "CCD-Batch-Search_2026-12-04_05_22_55.csv"
)

epa["DTXSID"] = epa["DTXSID"].str.strip()

results = candidate_results.merge(
    epa[["DTXSID", "PREFERRED_NAME", "CASRN",
         "SMILES", "QSAR_READY_SMILES"]],
    left_on="EPA DTXSID",
    right_on="DTXSID",
    how="left",
    validate="one_to_one"
)

# Use the same fingerprint settings as our original model
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=3,
    fpSize=2048
)

model = saved_model["model"]
cutoff = saved_model["cutoff"]

# Canonicalize structures for overlap checking
def canonical_smiles(smiles):
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)

known_structures = set(
    master["qsar_ready_smiles"]
    .dropna()
    .map(canonical_smiles)
    .dropna()
)

ml_structures = set(
    ml_chemicals["qsar_ready_smiles"]
    .dropna()
    .map(canonical_smiles)
    .dropna()
)

results["Canonical SMILES"] = (
    results["QSAR_READY_SMILES"].map(canonical_smiles)
)

results["QSAR-ready structure available"] = (
    results["Canonical SMILES"].notna()
)

results["Exact QSAR structure overlap"] = (
    results["Canonical SMILES"].isin(ml_structures)
)

results["Original assay structure overlap"] = (
    results["Canonical SMILES"].isin(known_structures)
)

# Determine candidate eligibility
results["Eligible"] = (
    ~results["Previously tested in agonist assay"]
    & ~results["In original ML dataset"]
    & ~results["Original assay structure overlap"]
    & ~results["Exact QSAR structure overlap"]
    & results["QSAR-ready structure available"]
)

# Prepare result columns
results["RF prediction score"] = np.nan
results["Predicted activity"] = "Not evaluated"
results["RF decision threshold"] = cutoff
results["Agonist viability"] = "Unavailable"

# Generate predictions
for index, row in results.iterrows():

    if not row["Eligible"]:
        continue

    mol = Chem.MolFromSmiles(
        row["QSAR_READY_SMILES"]
    )

    fingerprint = generator.GetFingerprint(mol)

    features = np.zeros(2048, dtype=np.int32)

    DataStructs.ConvertToNumpyArray(
        fingerprint, features
    )

    features = features.reshape(1, -1)

    active_index = list(model.classes_).index(1)

    score = model.predict_proba(
        features
    )[0, active_index]

    results.loc[index, "RF prediction score"] = score

    results.loc[index, "Predicted activity"] = (
        "Active" if score >= cutoff else "Inactive"
    )

# Rank all eligible chemicals
results = results.sort_values(
    "RF prediction score",
    ascending=False,
    na_position="last"
).reset_index(drop=True)

results["Rank"] = (
    results["RF prediction score"]
    .rank(method="first", ascending=False)
    .astype("Int64")
)

# Select the five highest-scoring distinct structures
eligible = results[
    results["Eligible"]
    & results["RF prediction score"].notna()
]

top5 = eligible.drop_duplicates(
    subset="Canonical SMILES"
).head(5).copy()

results["Recommended for testing"] = np.where(
    results["EPA DTXSID"].isin(top5["EPA DTXSID"]),
    "Yes",
    "No"
)

# Distinguish active predictions from exploratory candidates
results["Recommendation category"] = "Not selected"

selected = results["Recommended for testing"] == "Yes"

results.loc[
    selected & (results["RF prediction score"] >= cutoff),
    "Recommendation category"
] = "Predicted active candidate"

results.loc[
    selected & (results["RF prediction score"] < cutoff),
    "Recommendation category"
] = "Exploratory candidate below threshold"

# Select final table columns
final_columns = [
    "Rank",
    "Candidate",
    "EPA DTXSID",
    "CASRN",
    "QSAR_READY_SMILES",
    "Previously tested in agonist assay",
    "Exact QSAR structure overlap",
    "Original assay structure overlap",
    "Eligible",
    "agonist_hitc_mean",
    "Experimental HITC threshold",
    "Agonist viability",
    "RF prediction score",
    "RF decision threshold",
    "Predicted activity",
    "Recommended for testing",
    "Recommendation category"
]

final_table = results[final_columns]

top5_table = final_table[
    final_table["Recommended for testing"] == "Yes"
]

# Save complete results
final_table.to_csv(
    output / "20_Chemical_Analysis.csv",
    index=False
)

top5_table.to_csv(
    output / "Top_5_Candidates.csv",
    index=False
)

# =====================================================
# GRAPH 1: ALL 20 ENVIRONMENTAL CHEMICALS
# =====================================================

plot_data = results.iloc[::-1]

colors = [
    "#E67E22" if value == "Yes" else "#7895B2"
    for value in plot_data["Recommended for testing"]
]

fig, ax = plt.subplots(figsize=(11, 9))

ax.barh(
    plot_data["Candidate"],
    plot_data["RF prediction score"],
    color=colors
)

ax.axvline(
    cutoff,
    color="red",
    linestyle="--",
    label=f"Decision threshold = {cutoff:.2f}"
)

for i, score in enumerate(
    plot_data["RF prediction score"]
):
    if pd.notna(score):
        ax.text(
            score + 0.015, i,
            f"{score:.3f}",
            va="center", fontsize=9
        )
    else:
        ax.text(
            0.015, i, "Not evaluated",
            va="center", fontsize=9
        )

ax.set_xlim(0, 1.12)
ax.set_xlabel("Random Forest Prediction Score")
ax.set_title(
    "Predicted ERα Agonist Activity of\n"
    "20 Environmental Chemicals"
)
ax.legend()
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    output / "01_All_20_Candidate_Predictions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# GRAPH 2: TOP FIVE CANDIDATES
# =====================================================

if not top5_table.empty:

    top_plot = top5_table.iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        top_plot["Candidate"],
        top_plot["RF prediction score"],
        color="#E67E22"
    )

    ax.axvline(
        cutoff,
        color="red",
        linestyle="--",
        label=f"Decision threshold = {cutoff:.2f}"
    )

    for i, score in enumerate(
        top_plot["RF prediction score"]
    ):
        ax.text(
            score + 0.015, i,
            f"{score:.3f}",
            va="center"
        )

    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Random Forest Prediction Score")
    ax.set_title(
        "Highest-Priority Candidates for\n"
        "Future ERα Agonist Testing"
    )
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        output / "02_Top_5_Candidates.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# =====================================================
# PRINT FINAL RESULTS
# =====================================================

print("\n--- FINAL ENVIRONMENTAL CANDIDATE RESULTS ---")

print(results[[
    "Rank",
    "Candidate",
    "Eligible",
    "RF prediction score",
    "Predicted activity",
    "Recommended for testing"
]].to_string(index=False))

print("\n--- TOP FIVE RECOMMENDED CHEMICALS ---")

print(top5_table[[
    "Rank",
    "Candidate",
    "RF prediction score",
    "Predicted activity",
    "Recommendation category"
]].to_string(index=False))

print("\n--- FINAL SUMMARY ---")

print("Total chemicals:", len(results))
print("Eligible chemicals:", results["Eligible"].sum())
print("Predicted active:",
      (results["Predicted activity"] == "Active").sum())
print("Predicted inactive:",
      (results["Predicted activity"] == "Inactive").sum())
print("Not evaluated:",
      (results["Predicted activity"] == "Not evaluated").sum())
print("Recommended chemicals:", len(top5_table))
print("Decision threshold:", cutoff)

print("\nAll results saved to:", output)
