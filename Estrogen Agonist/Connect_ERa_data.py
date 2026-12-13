
from pathlib import Path
import pandas as pd

# ==========================================
# STEP 1: FILE LOCATIONS
# ==========================================

# Change this path to your existing data folder.
DATA_FOLDER = Path(r"C:\Users\Maryl\PycharmProjects\CobberLearnChemProjects\data")

ACTIVITY_FILE = DATA_FOLDER / "ERa_BLA_Agonist_ratio_extracted.csv"
CHEMICAL_FILE = DATA_FOLDER / "ERa_chemical_mapping.csv"
SMILES_FILE = DATA_FOLDER / "ERa_SMILES_by_CAS.csv"

# Optional: Add your viability CSV filename here.
# Leave as None if it is not ready yet.
VIABILITY_FILE = None

OUTPUT_FOLDER = DATA_FOLDER / "ERa_connected_analysis"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# ==========================================
# STEP 2: LOAD AND INSPECT DATA
# ==========================================

def load_csv(path):
    if path is None:
        return None

    if not path.exists():
        print(f"File not found: {path.name}")
        return None

    df = pd.read_csv(path, dtype=str, low_memory=False)
    df.columns = df.columns.str.strip().str.lower()

    print(f"\nFILE: {path.name}")
    print(f"Rows: {len(df):,}")
    print("Columns:", list(df.columns))

    return df


activity = load_csv(ACTIVITY_FILE)
chemical = load_csv(CHEMICAL_FILE)
smiles = load_csv(SMILES_FILE)
viability = load_csv(VIABILITY_FILE)

if activity is None:
    raise FileNotFoundError("The activity dataset is required.")

if chemical is None:
    raise FileNotFoundError("The chemical mapping dataset is required.")


# ==========================================
# STEP 3: IDENTIFY MATCHING COLUMNS
# ==========================================

def find_column(df, choices):
    for name in choices:
        if name in df.columns:
            return name
    return None


def clean_ids(df, column):
    df = df.copy()
    df[column] = df[column].astype("string").str.strip()
    df[column] = df[column].replace("", pd.NA)
    return df


def save_csv(df, filename):
    path = OUTPUT_FOLDER / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path.name}")


def count_unique(df, column):
    return df[column].nunique(dropna=True)


# Prefer the assay sample ID to link activity records.
activity_key = find_column(
    activity, ["m4id", "sample_id", "spid"]
)

chemical_key = find_column(
    chemical, ["m4id", "sample_id", "spid"]
)

if activity_key is None or chemical_key is None:
    raise ValueError(
        "Cannot identify the activity-to-chemical join columns. "
        "Check the printed column names before continuing."
    )

if activity_key != chemical_key:
    raise ValueError(
        f"Join columns differ: {activity_key} and {chemical_key}. "
        "Verify that they represent the same identifier."
    )

activity = clean_ids(activity, activity_key)
chemical = clean_ids(chemical, chemical_key)

# Keep one chemical mapping per assay sample.
# Stop if conflicting mappings exist.
chemical_id = find_column(
    chemical, ["chid", "dtxsid", "casn", "cas"]
)

if chemical_id is None:
    raise ValueError("No chemical identifier found in mapping file.")

conflicts = (
    chemical.groupby(chemical_key)[chemical_id]
    .nunique(dropna=True)
)

if (conflicts > 1).any():
    raise ValueError(
        "Some assay samples map to multiple chemical IDs. "
        "Resolve these conflicts before merging."
    )

chemical = chemical.drop_duplicates(subset=[chemical_key])

# ==========================================
# STEP 4: CONNECT ACTIVITY TO CHEMICALS
# ==========================================

connected = activity.merge(
    chemical,
    on=activity_key,
    how="left",
    suffixes=("", "_chemical"),
    validate="many_to_one",
    indicator="chemical_match"
)

# Determine the chemical ID in the merged data.
chemical_id = find_column(
    connected, ["chid", "dtxsid", "casn", "cas"]
)

connected = clean_ids(connected, chemical_id)

connected["chemical_found"] = connected[chemical_id].notna()

print("\n--- ACTIVITY + CHEMICAL MAPPING ---")
print("Original assay records:", len(activity))
print("Matched records:", connected["chemical_found"].sum())
print("Unmatched records:", (~connected["chemical_found"]).sum())
print("Unique mapped chemicals:", count_unique(connected, chemical_id))


# ==========================================
# STEP 5: CLASSIFY ACTIVITY
# ==========================================

# Based on the earlier extraction's hitc rule.
# Verify this rule against the assay documentation.

hitc_column = find_column(connected, ["hitc"])
fitc_column = find_column(connected, ["fitc"])

if hitc_column is None:
    raise ValueError("Missing hitc column. Cannot classify activity.")

hitc = pd.to_numeric(connected[hitc_column], errors="coerce")

connected["activity_class"] = "Unclassified"
connected.loc[hitc < 0.5, "activity_class"] = "Inactive"
connected.loc[hitc >= 0.5, "activity_class"] = "Active"

if fitc_column is not None:
    fitc = pd.to_numeric(connected[fitc_column], errors="coerce")
    connected.loc[fitc == 2, "activity_class"] = "Unable to fit"

print("\n--- ACTIVITY CLASSIFICATION (RECORDS) ---")
print(connected["activity_class"].value_counts(dropna=False))


# ==========================================
# STEP 6: CONNECT AVAILABLE SMILES
# ==========================================

if smiles is not None:

    # Find a common chemical identifier.
    possible_keys = [
        "dtxsid", "casn", "cas", "chid"
    ]

    smiles_key = next(
        (
            key for key in possible_keys
            if key in connected.columns and key in smiles.columns
        ),
        None
    )

    if smiles_key is None:
        print("\nSMILES not merged: no shared chemical ID.")

    else:
        connected = clean_ids(connected, smiles_key)
        smiles = clean_ids(smiles, smiles_key)

        # Do not silently choose among conflicting structures.
        structure_columns = [
            c for c in smiles.columns
            if "smiles" in c
        ]

        for col in structure_columns:
            conflicts = (
                smiles.groupby(smiles_key)[col]
                .nunique(dropna=True)
            )
            if (conflicts > 1).any():
                raise ValueError(
                    f"Conflicting {col} values for some {smiles_key} IDs."
                )

        smiles = smiles.drop_duplicates(subset=[smiles_key])

        connected = connected.merge(
            smiles,
            on=smiles_key,
            how="left",
            suffixes=("", "_structure"),
            validate="many_to_one"
        )

        print("\n--- STRUCTURE MATCHING ---")

        for col in structure_columns:
            if col in connected.columns:
                valid = connected[col].notna() & (
                    connected[col].astype(str).str.strip() != ""
                )

                print(
                    f"{col}: {connected.loc[valid, chemical_id].nunique()} "
                    "unique chemicals with a value"
                )


# ==========================================
# STEP 7: VIABILITY MATCHING (OPTIONAL)
# ==========================================

if viability is not None:

    # Only merge after verifying the endpoint and ID.
    possible_keys = ["m4id", "sample_id", "spid", "dtxsid", "chid"]

    viability_key = next(
        (
            key for key in possible_keys
            if key in connected.columns
            and key in viability.columns
        ),
        None
    )

    if viability_key is None:
        print("\nViability not merged: no common identifier.")

    else:
        print(f"\nPossible viability join key: {viability_key}")
        print(
            "Viability rows:", len(viability),
            "| Unique IDs:", viability[viability_key].nunique()
        )

        # Preserve all original viability rows separately.
        save_csv(viability, "viability_original.csv")

        print(
            "Viability merge paused intentionally. "
            "Confirm the assay endpoint, measurement meaning, "
            "and whether multiple records exist per chemical."
        )


# ==========================================
# STEP 8: SAVE RESULTS AND SUMMARY
# ==========================================

save_csv(connected, "ERa_connected_records.csv")

# A chemical can have multiple assay records.
# Save the record-level counts per chemical.
chemical_summary = (
    connected.dropna(subset=[chemical_id])
    .groupby([chemical_id, "activity_class"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

save_csv(chemical_summary, "ERa_chemical_activity_summary.csv")

summary = pd.DataFrame([
    {
        "Stage": "Original activity records",
        "Count": len(activity)
    },
    {
        "Stage": "Records with chemical mapping",
        "Count": int(connected["chemical_found"].sum())
    },
    {
        "Stage": "Records without chemical mapping",
        "Count": int((~connected["chemical_found"]).sum())
    },
    {
        "Stage": "Unique mapped chemicals",
        "Count": connected[chemical_id].nunique()
    },
    {
        "Stage": "Active assay records",
        "Count": int((connected["activity_class"] == "Active").sum())
    },
    {
        "Stage": "Inactive assay records",
        "Count": int((connected["activity_class"] == "Inactive").sum())
    },
    {
        "Stage": "Unclassified/unable-to-fit records",
        "Count": int(
            connected["activity_class"].isin(
                ["Unclassified", "Unable to fit"]
            ).sum()
        )
    }
])

save_csv(summary, "ERa_tracking_summary.csv")

print("\n--- FINAL TRACKING SUMMARY ---")
print(summary.to_string(index=False))
print("\nFinished! Check the ERa_connected_analysis folder.")


# ==========================================
# CHECK ACTIVITY CLASSIFICATION
# ==========================================

hitc = pd.to_numeric(connected["hitc"], errors="coerce")
fitc = pd.to_numeric(connected["fitc"], errors="coerce")

print("\n--- CHECK ACTIVITY CLASSIFICATION ---")

print("\nHitc values:")
print(hitc.value_counts(dropna=False).head(20))

print("\nFitc values:")
print(fitc.value_counts(dropna=False))

print("\nRecords with hitc >= 0.5:")
print((hitc >= 0.5).sum())

print("\nRecords with hitc >= 0.5 and fitc != 13:")
print(((hitc >= 0.5) & (fitc != 13)).sum())

print("\nRecords with fitc == 2:")
print((fitc == 2).sum())

print("\nCross-tabulation of fitc and activity:")
print(
    pd.crosstab(
        connected["fitc"],
        connected["activity_class"]
    )
)

# Save records for closer inspection.
review = connected.loc[
    (hitc >= 0.5) | (fitc == 2),
    ["m4id", "hitc", "fitc", "activity_class"]
]

review.to_csv(
    OUTPUT_FOLDER / "ERa_activity_classification_review.csv",
    index=False
)

print("\nActivity classification review saved!")



# ==========================================
# REVIEW THE 32 DIFFERENT RECORDS
# ==========================================

special_records = connected.loc[
    (pd.to_numeric(connected["fitc"], errors="coerce") == 15)
    &
    (pd.to_numeric(connected["hitc"], errors="coerce") >= 0.5)
].copy()

print("\n--- RECORDS REQUIRING REVIEW ---")
print("Number of records:", len(special_records))

print("\nChemical identifiers:")
print(
    special_records[
        ["m4id", "chid", "casn", "hitc", "fitc"]
    ].head(10).to_string(index=False)
)

special_records.to_csv(
    OUTPUT_FOLDER / "ERa_32_records_for_review.csv",
    index=False
)

print("\nSaved: ERa_32_records_for_review.csv")
