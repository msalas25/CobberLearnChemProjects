
import pandas as pd
import numpy as np
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

DATA_FOLDER = Path(
    r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data"
)

file = DATA_FOLDER / "ERa_valid_QSAR_chemicals.csv"

df = pd.read_csv(file, dtype=str)

print("\n--- MORGAN FINGERPRINT GENERATION ---")

# Morgan fingerprint settings
generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=3,
    fpSize=2048
)

fingerprints = []
successful_rows = []
failed_rows = []

for index, row in df.iterrows():

    smiles = row["QSAR_READY_SMILES"]
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        failed_rows.append(index)
        continue

    fp = generator.GetFingerprintAsNumPy(mol)

    fingerprints.append(fp)
    successful_rows.append(index)

# Convert fingerprints into a NumPy array
X = np.array(fingerprints, dtype=np.uint8)

print("Input chemicals:", len(df))
print("Successful fingerprints:", len(successful_rows))
print("Failed fingerprints:", len(failed_rows))
print("Fingerprint dimensions:", X.shape)

# Save fingerprint array
np.save(
    DATA_FOLDER / "ERa_Morgan_fingerprints.npy",
    X
)

# Save chemical identifiers in the same order
metadata = df.loc[successful_rows].reset_index(drop=True)

metadata.to_csv(
    DATA_FOLDER / "ERa_Morgan_metadata.csv",
    index=False
)

# Save failures
df.loc[failed_rows].to_csv(
    DATA_FOLDER / "ERa_Morgan_failures.csv",
    index=False
)

print("\nFiles saved successfully!")
print("Morgan fingerprint generation complete!")
