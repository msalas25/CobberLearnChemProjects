
import pandas as pd
from pathlib import Path
from rdkit import Chem

DATA_FOLDER = Path(
    r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data"
)

file = DATA_FOLDER / "ERa_EPA_SMILES_comparison.csv"

df = pd.read_csv(file, dtype=str)

print("\n--- QSAR SMILES VALIDATION ---")

def validate_smiles(smiles):
    if pd.isna(smiles) or not str(smiles).strip():
        return "Missing"

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return "Invalid"

    return "Valid"


df["validation_status"] = (
    df["QSAR_READY_SMILES"].apply(validate_smiles)
)

print("\nValidation results:")
print(df["validation_status"].value_counts())

print("\nStructure comparison vs validation:")
print(
    pd.crosstab(
        df["structure_status"],
        df["validation_status"]
    )
)

valid_df = df[
    df["validation_status"] == "Valid"
].copy()

print("\nTotal chemicals:", len(df))
print("Valid QSAR structures:", len(valid_df))
print("Missing or invalid:", len(df) - len(valid_df))

df.to_csv(
    DATA_FOLDER / "ERa_QSAR_validation_results.csv",
    index=False
)

valid_df.to_csv(
    DATA_FOLDER / "ERa_valid_QSAR_chemicals.csv",
    index=False
)

print("\nFiles saved successfully!")
