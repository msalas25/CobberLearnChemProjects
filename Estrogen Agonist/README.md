# Predicting Estrogen Receptor Alpha (ERα) Agonist Activity Using Machine Learning and Chemical Structure

## Authors

- Marylyn Salas
- Ashia Tukes
- Mansi Patil

Roosevelt University
December 2026

## Research Overview

This research investigates whether machine learning models can predict estrogen receptor alpha (ERα) agonist activity based on chemical structure using experimental data from the Toxicology in the 21st Century (Tox21) program.

The objective is to evaluate machine learning as a complementary tool for chemical screening and experimental prioritization.

## Research Question

Can machine learning models predict estrogen receptor alpha agonist activity based on chemical structure using Tox21 assay data?

## Data Sources

- EPA ToxCast/Tox21 invitroDB v4.3
- ERα BLA agonist ratio assay (AEID 785)
- EPA CompTox Chemicals Dashboard
- QSAR-ready SMILES

EPA ToxCast:
https://www.epa.gov/comptox-tools/exploring-toxcast-data

CompTox Chemicals Dashboard:
https://comptox.epa.gov/dashboard/

The original large invitroDB archives are not included because of their file sizes. They can be obtained from the original data provider.

## Methodology

1. Extract ERα agonist activity records.
2. Match chemicals using DSSTox Substance Identifiers (DTXSIDs).
3. Classify experimental activity using a HITC threshold of 0.90.
4. Retrieve and validate QSAR-ready SMILES.
5. Generate Morgan fingerprints using RDKit.
6. Remove conflicting activity classifications.
7. Prepare the final machine learning dataset.
8. Perform an approximately 80/20 stratified group split.
9. Compare models using five-fold cross-validation.
10. Investigate class weighting and class imbalance.
11. Optimize classification thresholds using F1 score.
12. Evaluate the selected Random Forest model.
13. Develop and verify a chemical activity prediction application.
14. Screen 20 additional environmental chemicals.

## Final Dataset

| Description | Value |
|---|---:|
| Original assay records | 10,499 |
| Unique matched chemicals | 8,305 |
| QSAR-ready SMILES | 7,595 |
| Final dataset | 7,469 |
| Active chemicals | 309 |
| Inactive chemicals | 7,160 |
| Training chemicals | 5,975 |
| Testing chemicals | 1,494 |
| Morgan fingerprint radius | 3 |
| Fingerprint length | 2,048 bits |

## Machine Learning Models

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine
- Random Forest
- Histogram Gradient Boosting
- XGBoost
- Majority-class baseline

XGBoost was evaluated using unweighted, moderately weighted, and fully weighted configurations.

## Final Model

Random Forest was selected because it achieved the highest optimized cross-validation F1 score among the evaluated configurations.

- Number of trees: 150
- Class weighting: Balanced
- Optimized cross-validation F1: 0.4866
- Decision threshold: 0.46

## Final Test Results

| Performance Metric | Result |
|---|---:|
| Accuracy | 96.32% |
| Precision | 56.60% |
| Recall | 48.39% |
| F1 Score | 0.5217 |
| ROC-AUC | 0.8761 |
| Average Precision | 0.5345 |
| False Positive Rate | 1.61% |
| False Negative Rate | 51.61% |

### Confusion Matrix

| Actual / Predicted | Inactive | Active |
|---|---:|---:|
| Inactive | 1409 | 23 |
| Active | 32 | 30 |

## Environmental Chemical Screening

Twenty additional environmental chemicals were evaluated using the trained Random Forest model.

All twenty chemicals received prediction scores below the optimized decision threshold of 0.46.

The five highest-scoring exploratory candidates were:

| Chemical | Prediction Score |
|---|---:|
| O-Desmethylvenlafaxine | 14.67% |
| ADONA | 10.00% |
| PFMBA | 9.33% |
| 6PPD-quinone | 9.33% |
| N-Desmethylcitalopram | 8.67% |

These candidates were identified for exploratory investigation and were not classified as active.

If experimental resources are limited, expanding the screening panel to identify stronger candidates is recommended.

## Prediction Application

A graphical user interface was developed to predict ERα agonist activity using chemical identifiers and QSAR-ready SMILES.

The application supports:

- Chemical name searches
- CAS Registry Number searches
- DTXSID searches
- Direct QSAR-ready SMILES input
- Predicted activity classification
- Model prediction scores
- Comparison with available experimental classifications

Fingerprint verification demonstrated 100% agreement across all 7,469 final dataset chemicals. This confirms fingerprint reproducibility, not prediction accuracy.

## Repository Organization

The research scripts are located in the Estrogen Agonist directory.

The datasets, trained model, evaluation results, and research figures are located in the data directory.

Key scripts:

- 01_Data_Preperation/ERa_Data_Preparation.py
- 02_Machine_Learning/Era_Model_Reevaluation.py
- 02_Machine_Learning/ERa_Research_Visualizations.py
- 03_ERa_AI_Application/ERa_AI_Application.py
- 03_ERa_AI_Application/Era_Fingerprint_Verification.py
- ERa_20_Chemcial_Analysis.py

Final model and evaluation results:

- data/ERa_Model_Reevaluation/

Environmental screening results:

- data/ERa_Environmental_Candidate_Analysis/

## Installation

From the repository root, install the required packages:

```bash
pip install -r "Estrogen Agonist/requirements.txt"
```

## Running the Prediction Application

```bash
python "Estrogen Agonist/03_ERa_AI_Application/ERa_AI_Application.py"
```

## Repeating Model Evaluation

```bash
python "Estrogen Agonist/02_Machine_Learning/Era_Model_Reevaluation.py"
```

Some scripts may require adjustment of local file paths before execution on another computer.

Only load serialized model files from trusted sources.

## Limitations

- Significant class imbalance.
- High false-negative rate.
- Lack of agonist-specific cell viability data.
- Limited investigation of model hyperparameters.
- No formally established applicability domain.
- Lack of independent experimental validation.

Predicted inactivity does not establish chemical safety. Prediction scores should not be interpreted as calibrated probabilities of toxicity.

## Conclusion

Machine learning demonstrates potential as a complementary tool for chemical screening and experimental prioritization. However, additional model optimization and experimental validation are necessary before the predictions can be used reliably.

## Author Contributions

Marylyn Salas contributed to the introduction, conclusion, and results.

Ashia Tukes contributed to the methodology.

Mansi Patil contributed to the results and discussion.

## Disclaimer

This project was developed for academic research purposes. The model is not intended to replace experimental testing or regulatory chemical safety assessments.
