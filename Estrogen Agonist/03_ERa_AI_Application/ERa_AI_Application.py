
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
# ==========================================
# 1. LOAD RANDOM FOREST MODEL
# ==========================================

project = Path.home() / "PycharmProjects" / "CobberLearnChemProjects"
data = project / "data"

model_path = (
    data / "ERa_Model_Reevaluation"
    / "ERa_Final_Model.joblib"
)

print("Looking for trained ERα model...")

if not model_path.exists():
    raise FileNotFoundError(model_path)

saved = joblib.load(model_path)

model = saved["model"]
cutoff = saved["cutoff"]
model_name = saved["model_name"]
# Verified Morgan fingerprint settings
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=3,
    fpSize=2048
)
print("Model loaded successfully!")
print("Model:", model_name)
print("Decision cutoff:", cutoff)

# ==========================================
# 2. LOAD CHEMICAL DATA
# ==========================================

X = np.load(data / "ERa_ML_X_final.npy")

chemicals = pd.read_csv(
    data / "ERa_ML_final_chemicals.csv"
)

master = pd.read_csv(
    data / "ERa_Shared_Chemical_Dataset.csv"
)

assert len(X) == len(chemicals)

# Identify the DTXSID column in the ML dataset
if "DTXSID" in chemicals.columns:
    ml_id_column = "DTXSID"
elif "dsstox_substance_id" in chemicals.columns:
    ml_id_column = "dsstox_substance_id"
else:
    raise KeyError("DTXSID column not found.")

print("Complete chemical database:", len(master))
print("ML chemicals:", len(chemicals))
print("Fingerprint dimensions:", X.shape)

print("\nExperimental activity distribution:")
print(master["activity_label"].value_counts())

print("ML identifier column:", ml_id_column)

# ==========================================
# 3. CREATE APPLICATION WINDOW
# ==========================================

window = tk.Tk()
window.title("ERα AI Activity Predictor")
window.geometry("850x850")
window.configure(bg="#F4F7FA")

title = tk.Label(
    window,
    text="ERα AI Activity Predictor",
    font=("Arial", 22, "bold"),
    bg="#F4F7FA",
    fg="#17365D"
)
title.pack(pady=(25, 5))

subtitle = tk.Label(
    window,
    text="Estrogen Receptor Alpha Agonist Activity",
    font=("Arial", 12),
    bg="#F4F7FA"
)
subtitle.pack(pady=5)

model_label = tk.Label(
    window,
    text=f"Model: {model_name} | Threshold: {cutoff:.2f}",
    font=("Arial", 11),
    bg="#F4F7FA"
)
model_label.pack(pady=5)

database_label = tk.Label(
    window,
    text=f"Chemical database: {len(master):,} records",
    font=("Arial", 11),
    bg="#F4F7FA"
)
database_label.pack(pady=5)

# ==========================================
# 4. CHEMICAL SEARCH
# ==========================================

search_label = tk.Label(
    window,
    text="Enter chemical name, CAS number, or DTXSID:",
    font=("Arial", 12),
    bg="#F4F7FA"
)
search_label.pack(pady=(15, 5))

search_entry = tk.Entry(
    window,
    width=45,
    font=("Arial", 13)
)
search_entry.pack(pady=5)

result_label = tk.Label(
    window,
    text="Search for a chemical to begin.",
    font=("Arial", 12),
    justify="left",
    anchor="w",
    wraplength=700,
    bg="white",
    padx=20,
    pady=20
)

result_label.pack(
    pady=20,
    padx=30,
    fill="x"
)


def search_chemical():

    query = search_entry.get().strip()

    if not query:
        result_label.config(
            text="Please enter a chemical identifier.",
            fg="black"
        )
        return

    # Search all 8,305 chemical records
    columns = [
        "chemical_name",
        "casn",
        "dsstox_substance_id"
    ]

    exact = pd.Series(False, index=master.index)
    partial = pd.Series(False, index=master.index)

    for column in columns:

        values = (
            master[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        exact |= values.str.lower() == query.lower()

        partial |= values.str.contains(
            query,
            case=False,
            regex=False
        )

    found = master.loc[exact]

    if found.empty:
        found = master.loc[partial]

    if found.empty:
        result_label.config(
            text="Chemical not found in the database.",
            fg="black"
        )
        return

    if len(found) > 1:
        result_label.config(
            text=(
                f"{len(found)} matching chemicals found.\n"
                "Please enter a more specific identifier."
            ),
            fg="black"
        )
        return

    chemical = found.iloc[0]

    name = chemical["chemical_name"]
    cas = chemical["casn"]
    dtxsid = chemical["dsstox_substance_id"]
    experimental = chemical["activity_label"]

    information = (
        f"Chemical: {name}\n"
        f"CAS number: {cas}\n"
        f"DTXSID: {dtxsid}\n\n"
        f"Experimental ERα activity: {experimental}\n"
    )

    # Match the chemical to its saved fingerprint
    ml_match = chemicals[
        chemicals[ml_id_column]
        .astype(str)
        .str.strip()
        .str.upper()
        == str(dtxsid).strip().upper()
    ]

    if ml_match.empty:
        result_label.config(
            text=(
                information
                + "\nPredicted activity: Unavailable\n"
                + "Chemical is not in the final ML dataset."
            ),
            fg="#17365D"
        )
        return

    if len(ml_match) != 1:
        result_label.config(
            text=(
                information
                + "\nPrediction unavailable: ambiguous ML record."
            ),
            fg="#17365D"
        )
        return

    # Generate Random Forest prediction
    index = ml_match.index[0]
    fingerprint = X[index].reshape(1, -1)

    score = model.predict_proba(fingerprint)[0, 1]

    activity = (
        "Active" if score >= cutoff
        else "Inactive"
    )

    # Compare experimental and predicted activity
    if experimental not in ["Active", "Inactive"]:
        agreement = "Cannot evaluate"
    elif experimental == activity:
        agreement = "Agreement"
    else:
        agreement = "Disagreement"

    result_label.config(
        text=(
            information
            + f"\nPredicted ERα activity: {activity}\n"
            + f"Model activity score: {score:.4f}\n"
            + f"Decision threshold: {cutoff:.2f}\n"
            + f"Experimental vs. predicted: {agreement}"
        ),
        fg="#B22222" if activity == "Active"
        else "#17365D"
    )


search_button = tk.Button(
    window,
    text="Predict Chemical Activity",
    command=search_chemical,
    font=("Arial", 12, "bold"),
    bg="#17365D",
    fg="white",
    padx=20,
    pady=8
)
search_button.pack(pady=5)

search_entry.bind(
    "<Return>",
    lambda event: search_chemical()
)

# ==========================================
# SMILES PREDICTION FOR NEW CHEMICALS
# ==========================================

def predict_smiles():

    smiles = smiles_entry.get().strip()

    if not smiles:
        result_label.config(
            text="Please enter a QSAR-ready SMILES.",
            fg="black"
        )
        return

    # Convert SMILES into a molecular structure
    mol = Chem.MolFromSmiles(smiles)

    if mol is None or mol.GetNumAtoms() == 0:
        result_label.config(
            text="Invalid SMILES. Please check the structure.",
            fg="black"
        )
        return

    # Reject disconnected structures
    if len(Chem.GetMolFrags(mol)) > 1:
        result_label.config(
            text="Please enter a single standardized structure.",
            fg="black"
        )
        return

    # Generate verified Morgan fingerprint
    fingerprint = generator.GetFingerprint(mol)

    array = np.zeros(2048, dtype=np.uint8)

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        array
    )

    array = array.reshape(1, -1)

    # Generate Random Forest prediction
    score = model.predict_proba(array)[0, 1]

    activity = (
        "Active" if score >= cutoff
        else "Inactive"
    )

    canonical = Chem.MolToSmiles(mol)

    result_label.config(
        text=(
            f"SMILES: {canonical}\n\n"
            f"Experimental activity: Not evaluated here\n"
            f"Predicted ERα activity: {activity}\n"
            f"Model activity score: {score:.4f}\n"
            f"Decision threshold: {cutoff:.2f}\n\n"
            "Structure-based prediction only."
        ),
        fg="#B22222" if activity == "Active"
        else "#17365D"
    )


smiles_label = tk.Label(
    window,
    text="Or enter a QSAR-ready SMILES:",
    font=("Arial", 12, "bold"),
    bg="#F4F7FA"
)
smiles_label.pack(pady=(15, 5))

smiles_entry = tk.Entry(
    window,
    width=65,
    font=("Arial", 12)
)
smiles_entry.pack(pady=5)

smiles_button = tk.Button(
    window,
    text="Predict from SMILES",
    command=predict_smiles,
    font=("Arial", 12, "bold"),
    bg="#17365D",
    fg="white",
    padx=20,
    pady=8
)
smiles_button.pack(pady=5)

smiles_entry.bind(
    "<Return>",
    lambda event: predict_smiles()
)

# ==========================================
# 5. RESEARCH DISCLAIMER
# ==========================================

disclaimer = tk.Label(
    window,
    text=(
        "Research and screening purposes only.\n"
        "Predicted inactivity does not guarantee chemical safety.\n"
        "Predicted activity does not establish toxicity."
    ),
    font=("Arial", 10),
    fg="#555555",
    bg="#F4F7FA",
    wraplength=700
)
disclaimer.pack(pady=20)

# Start application
window.mainloop()
