
from pathlib import Path
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

# ==========================================
# 1. LOAD EXISTING DATA
# ==========================================

project = Path.home() / "PycharmProjects" / "CobberLearnChemProjects"
data = project / "data"

X = np.load(data / "ERa_ML_X_final.npy")

chemicals = pd.read_csv(
    data / "ERa_ML_final_chemicals.csv"
)

assert len(X) == len(chemicals)
assert X.shape[1] == 2048

print("\n--- MORGAN FINGERPRINT VERIFICATION ---")

print("Total chemicals:", len(chemicals))
print("Fingerprint dimensions:", X.shape)

# ==========================================
# 2. CREATE MORGAN FINGERPRINT GENERATOR
# ==========================================

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=3,
    fpSize=2048
)

print("\nFingerprint radius: 3")
print("Fingerprint size: 2048")

# ==========================================
# 3. COMPARE ALL SAVED FINGERPRINTS
# ==========================================

matches = 0
mismatches = 0
invalid = 0

for index, chemical in chemicals.iterrows():

    smiles = chemical["qsar_ready_smiles"]

    if pd.isna(smiles):
        invalid += 1
        continue

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        invalid += 1
        continue

    fingerprint = generator.GetFingerprint(mol)

    new_array = np.zeros(2048, dtype=np.uint8)

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        new_array
    )

    original_array = X[index]

    if np.array_equal(new_array, original_array):
        matches += 1
    else:
        mismatches += 1

        if mismatches <= 5:
            print(
                "Mismatch:",
                chemical["chemical_name"]
            )

# ==========================================
# 4. REPORT VERIFICATION RESULTS
# ==========================================

total = len(chemicals)

print("\n--- VERIFICATION RESULTS ---")

print("Total chemicals:", total)
print("Exact fingerprint matches:", matches)
print("Fingerprint mismatches:", mismatches)
print("Invalid structures:", invalid)

print(
    f"Exact match percentage: "
    f"{100 * matches / total:.2f}%"
)

if matches == total:
    print("\nSUCCESS!")
    print("All saved fingerprints reproduced exactly.")
else:
    print("\nFurther verification required.")
    print("Do not use these settings for new predictions yet.")

print("\nVerification complete.")
