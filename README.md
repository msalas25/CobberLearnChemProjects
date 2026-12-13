In the Alkane Boiling Point (chapter 3) folder, the purpose of this activity is to use Python and Matplotlib to create a scatterplot showing how the boiling point of the first ten straight-chain alkanes changes as the number of carbon atoms increases. The activity also helps practice using chemical data, creating graphs, and checking whether the observed trend makes scientific sense.

In PubChemFetcher (Chapter 5), the purpose of this activity is to use Python and the PubChemPy library to retrieve chemical information directly from the PubChem database. This includes properties such as molecular weight, molecular formula, and SMILES strings. This helps us understand how to access, extract, and organize chemical data using Python without manually searching through databases.

In Molecule Explorer (Chapter 6) the purpose of this activity is to use Python and RDKit to analyze molecular structures from SMILES strings and calculate chemical properties such as molecular weight, hydrogen bond donors, and TPSA. This helps us understand how molecular structures relate to their chemical properties without relying on pre-built datasets.

In MakingDataWhole (Chapter 7), the purpose of this activity is to use Python and machine learning techniques such as mean imputation, KNN, and Random Forest to predict missing age values in the Titanic dataset. This helps us understand how different imputation methods handle missing data and how to evaluate their accuracy using Mean Absolute Error (MAE).

In the Error Metrics (Chapter 8) folder, the purpose of this activity is to evaluate how accurately a model makes predictions by comparing the actual and predicted values. The error metrics and graphs help show how well the model performs and identify where the largest prediction errors occur.

In DecisionTreeClassifier (Chapter 9), the purpose of this activity is to use Python, pandas, and scikit-learn to build a decision tree model that predicts whether a molecule is water-soluble based on its molecular weight, hydrogen bond donors, and hydrogen bond acceptors. This helps us understand how machine learning uses chemical properties to classify molecules and visualize the decision-making process.

In ElementClustering (Chapter 10), the purpose of this activity is to use Python, pandas, Matplotlib, and K-Means clustering to analyze periodic trends among alkali metals. By comparing atomic radius and first ionization energy, we can visualize relationships between elements and group them based on similarities in their chemical properties. This helps us understand how machine learning can identify patterns in the periodic table without predefined classifications.

In the Gradient Descent (Chapter 11) folder, the purpose of this activity is to use Python, NumPy, and scikit-learn to fit a linear regression model to noisy data. The model predicts the slope and intercept, while Mean Squared Error (MSE) measures how accurately the line fits the data. The best-fit line achieved an MSE of 3.3006, and the loss landscape helps visualize how different slope and intercept values affect prediction error.

In the Weasel Program (Chapter 12) folder, the purpose of this activity is to use Python to demonstrate how evolutionary algorithms work through mutation and selection. The program starts with a random string and gradually evolves it into the target phrase by selecting the best offspring from each generation. The final phrase was successfully achieved in 84 generations with a perfect fitness score of 28/28. The fitness graph shows how the program improves over time.

In the Artificial Neural Network (Chapter 13) folder, the purpose of this activity is to use Python, scikit-learn, and Matplotlib to compare linear regression and neural networks for predicting boiling points from molecular weight. The models were evaluated using MAE, MSE, and R², and their predictions were compared using graphs. The neural network performed slightly better on the training data, while linear regression predicted the unseen Butane sample more accurately. Different neural network architectures were also tested to understand how model complexity affects performance.

In the Convolution (Chapter 14) folder, the purpose of this activity is to use Python, NumPy, SciPy, and Matplotlib to apply convolution filters to a 5 × 5 black-and-white image. Horizontal and vertical edge detectors were used to generate feature maps that identify changes in pixel patterns. The results showed positive and negative values where the filters detected edges, demonstrating how convolutional neural networks use filters to recognize visual features in images.

In the Q-Learning (Chapter 15) folder, the purpose of this activity is to use Python and Gymnasium to train an AI agent to navigate the FrozenLake environment through trial and error. The agent uses a Q-table to learn which actions lead to the best rewards and improve its decision-making over time. After 100,000 training episodes, the agent achieved a 72% success rate, demonstrating how reinforcement learning allows AI to learn from experience.

In the California Housing Regression (Chapter 16) folder, the purpose of this activity is to use Python and scikit-learn to predict housing prices using different regression models. The activity also uses graphs and R² scores to compare model performance, identify important housing features, and understand how factors such as income, house age, and location affect predicted housing prices.


In the Clustering (Chapter 17) folder, the purpose of this activity is to use Python, pandas, scikit-learn, and Matplotlib to apply K-means clustering to the Iris dataset. The algorithm grouped 150 flowers into three clusters based on four measurements without using species labels. The original model achieved 89.33% cluster purity, while standardizing the features reduced purity to 83.33%. This demonstrates how unsupervised learning can identify patterns in data and how feature scaling can influence clustering results, similar to identifying molecular patterns in chemical datasets.


In the CartPole Reinforcement Learning (Chapter 18) folder, the purpose of this activity is to use Python, Gymnasium, and Q-learning to train an agent to balance a pole by selecting actions and receiving rewards. We first tested random actions and then trained the agent for 5,000 episodes to compare performance. The random agent achieved an average reward of 28.30, while the trained agent achieved 381.00. This demonstrates how reinforcement learning can improve decision-making through experience, similar to how an agent can learn to make adjustments during a chemical titration.

In ImageClassifier (Chapter 19), the purpose of this activity is to use Python and the pre-trained VGG16 convolutional neural network (CNN) to identify and classify images. This includes processing images, displaying the top five predictions with their confidence scores, and applying a 70% confidence threshold. This helps us understand how neural networks recognize patterns and how similar techniques can be applied in chemistry to identify unknown compounds and analyze scientific data.

## Repository Structure and File Descriptions

This repository contains the Python scripts, chemical datasets, molecular fingerprints, trained machine learning model, evaluation results, and visualizations developed for the prediction of estrogen receptor alpha (ERα) agonist activity.

### 1. Data Preparation

| File | Description |
|---|---|
| `ERa_Data_Preparation.py` | Extracts and prepares ERα agonist assay data for subsequent chemical analysis. |
| `Build_ERa_Master_Datasets.py` | Constructs the master chemical datasets used throughout the research project. |
| `Connect_ERa_data.py` | Connects experimental assay results with chemical identifiers and molecular structures. |
| `Clean_ERa_ML_Conflicts.py` | Identifies and resolves conflicting activity classifications by excluding inconsistent records from the machine learning dataset. |
| `Validate_QSAR_SMILES.py` | Validates QSAR-ready SMILES representations to ensure that molecular structures can be processed computationally. |
| `Generate_Morgan_Fingerprints.py` | Converts molecular structures into 2,048-bit Morgan fingerprints using a radius of 3. |
| `Prepare_ERa_ML_Arrays.py` | Prepares the molecular feature matrix and activity labels for machine learning. |
| `Verify_ERa_ML_Dataset.py` | Performs verification checks on the final machine learning dataset. |

### 2. Machine Learning

| File | Description |
|---|---|
| `Era_Model_Reevaluation.py` | Trains, compares, and evaluates machine learning models for ERα agonist activity prediction, including class weighting and decision threshold optimization. |
| `ERa_Research_Visualizations.py` | Generates research figures illustrating class imbalance, model performance, classification errors, and evaluation metrics. |

### 3. ERα Activity Prediction Application

| File | Description |
|---|---|
| `ERa_AI_Application.py` | Provides a graphical user interface for predicting ERα agonist activity using the selected Random Forest model. |
| `Era_Fingerprint_Verification.py` | Verifies that regenerated molecular fingerprints match the fingerprints used in the final machine learning dataset. |

### 4. Environmental Chemical Screening

| File | Description |
|---|---|
| `ERa_20_Chemcial_Analysis.py` | Evaluates 20 environmental chemical candidates using the trained Random Forest model and ranks candidates for potential experimental investigation. |

### 5. Chemical Datasets

The `data` directory contains the experimental and computational datasets generated or used during the research process.

| File | Description |
|---|---|
| `ERa_BLA_Agonist_ratio_extracted.csv` | Extracted experimental records from the Tox21 ERα beta-lactamase agonist ratio assay. |
| `ERa_Shared_Chemical_Dataset.csv` | Master dataset containing mapped chemicals and associated experimental activity information. |
| `ERa_activity_EPA_structures.csv` | Experimental ERα activity records associated with chemical structure information obtained from EPA resources. |
| `ERa_chemical_mapping.csv` | Mapping information connecting experimental records with chemical identifiers. |
| `ERa_consistent_chemical_labels.csv` | Chemical records with consistent experimental activity classifications. |
| `ERa_conflicting_activity_records.csv` | Records identified as having conflicting or unresolved experimental activity classifications. |
| `ERa_structure_label_conflicts.csv` | Records associated with identical standardized molecular structures but conflicting activity labels. |
| `ERa_QSAR_validation_results.csv` | Results of molecular structure validation, including QSAR-ready SMILES processing. |
| `ERa_valid_QSAR_chemicals.csv` | Chemical records containing valid QSAR-ready molecular structures. |
| `ERa_ML_final_chemicals.csv` | Final machine learning dataset containing 7,469 chemical records and their corresponding activity classifications. |
| `CCD-Batch-Search_2026-11-06_04_30_52.csv` | Chemical identifiers and molecular structure information retrieved from the EPA CompTox Chemicals Dashboard for the primary research dataset. |
| `CCD-Batch-Search_2026-12-04_05_22_55.csv` | Chemical information retrieved from the EPA CompTox Chemicals Dashboard for the 20 environmental candidates. |
| `assay_annotations_invitrodb_v4_3_AUG2025.xlsx` | EPA assay annotation workbook containing information about assay endpoints and their associated biological targets. |

### 6. Molecular Fingerprints and Machine Learning Arrays

| File | Description |
|---|---|
| `ERa_Morgan_fingerprints.npy` | Molecular fingerprints generated from validated chemical structures. |
| `ERa_Morgan_metadata.csv` | Chemical identifiers and molecular information associated with the generated fingerprints. |
| `ERa_ML_X_final.npy` | Final feature matrix containing 7,469 chemical records represented by 2,048 molecular fingerprint features. |
| `ERa_ML_y_final.npy` | Corresponding binary experimental activity labels, where 1 represents active and 0 represents inactive. |

### 7. Model Evaluation and Results

The `data/ERa_Model_Reevaluation` directory contains the trained model and performance evaluation results.

| File | Description |
|---|---|
| `ERa_Final_Model.joblib` | Saved Random Forest model selected for ERα agonist activity prediction. |
| `ERa_All_Model_Comparison.csv` | Comparison of machine learning model performance using default classification thresholds. |
| `ERa_All_Model_CV_Folds.csv` | Individual cross-validation fold results for the evaluated models. |
| `ERa_Model_CV_Standard_Deviations.csv` | Standard deviations of cross-validation metrics, providing information about variability in model performance. |
| `ERa_Optimized_Model_Comparison.csv` | Comparison of model performance following decision threshold optimization. |
| `ERa_Final_Test_Results.csv` | Final held-out test set performance results for the selected model and baseline classifier. |
| `ERa_Final_Test_Predictions.npz` | Stored predictions and associated evaluation arrays from the final test set. |
| `ERa_OOF_Labels.npy` | Experimental activity labels associated with out-of-fold cross-validation predictions. |
| `ERa_OOF_Scores.npz` | Stored out-of-fold prediction scores used for model comparison and decision threshold optimization. |

### 8. Research Figures

The `data/ERa_Model_Reevaluation/Figures` directory contains visualizations generated during model development and evaluation.

| File | Description |
|---|---|
| `01_Class_Imbalance.png` | Illustrates the distribution of active and inactive chemicals in the machine learning dataset. |
| `02_Model_Performance.png` | Compares the performance of the evaluated machine learning models. |
| `03_XGBoost_Class_Weighting.png` | Illustrates the effect of different class weighting strategies on XGBoost performance. |
| `04_Optimized_F1_Comparison.png` | Compares F1-scores following decision threshold optimization. |
| `05_Confusion_Matrix_Percentages.png` | Displays the final model's classification outcomes as percentages. |
| `06_ROC_Curve.png` | Receiver operating characteristic curve illustrating the model's ability to distinguish active from inactive chemicals. |
| `07_Precision_Recall_Curve.png` | Illustrates the relationship between precision and recall, which is particularly relevant for imbalanced datasets. |
| `08_False_Positive_Negative_Rates.png` | Illustrates false-positive and false-negative rates for model evaluation. |

### 9. Environmental Candidate Analysis Results

The `data/ERa_Environmental_Candidate_Analysis` directory contains the results of exploratory environmental chemical screening.

| File | Description |
|---|---|
| `20_Candidate_DTXSIDs.txt` | List of EPA Distributed Structure-Searchable Toxicity Substance Identifiers for the 20 environmental candidates. |
| `20_Chemical_Analysis.csv` | Screening results for all 20 environmental candidates, including eligibility, prediction scores, classifications, and rankings. |
| `Top_5_Candidates.csv` | The five highest-scoring eligible environmental candidates identified for potential experimental investigation. |
| `01_All_20_Candidate_Predictions.png` | Visualization of prediction scores for all 20 environmental candidates relative to the selected classification threshold. |
| `02_Top_5_Candidates.png` | Visualization of the five highest-scoring environmental candidates. |

### 10. Supporting Documentation

| File | Description |
|---|---|
| `README.md` | Provides an overview of the research project, methodology, repository structure, and instructions for using the available resources. |
| `requirements.txt` | Lists the Python packages and dependencies used in the research project. |
| `Python_Version.txt` | Documents the Python version used during project development. |
| `.gitignore` | Specifies files and directories that should be excluded from Git version control. |

### Research Disclaimer

This project was developed for academic research and exploratory chemical screening. The machine learning model predicts potential ERα agonist activity based on molecular fingerprints and available experimental data.

A predicted inactive classification does not establish that a chemical is safe, and a predicted active classification does not independently establish toxicity or adverse health effects. Predictions and environmental candidate rankings should be interpreted alongside experimental evidence and require further validation.







I downloaded the ToxCast/Tox21 dataset and started looking at data related to estrogen receptors.
I used Python to separate the data into three files: ERα, ERβ, and ERβ viability. I also checked whether the files had missing information or duplicate rows.One problem I ran into was figuring out how the database connects the test results to the actual chemical names. I am still working on that part.My next step is to identify which chemicals were tested and understand how to compare the results between the estrogen receptors and the cell viability data. (estrogen agonist folder) 


Descriptive statistics were calculated for the TOX21_ERa_BLA_Agonist_ratio dataset (AEID 785), which contained 10,499 assay records. The dataset had no duplicate rows or missing values in the analyzed columns. Using a provisional activity threshold of 0.90, 592 records (5.64%) were classified as active, 9,905 (94.34%) as inactive, and 2 (0.02%) as unable to fit. The most frequent model type was poly1 (4,144 records), followed by exp4 (2,576 records). These results describe the distribution of assay records; the activity labels and number of unique chemicals require further validation. 


Under the Data folder(ERa estradol similarity graph) I used Morgan fingerprints and Tanimoto similarity to compare estradiol with 7,826 other chemicals in the ERα BLA assay dataset. The closest matches included estriol, estrone, and several estradiol derivatives. All 10 top matches were provisionally classified as active. The analysis also showed that fingerprints without chirality cannot distinguish certain stereoisomers.


For the ERa estrogen solubility graph, it compares the water solubility of estradiol, estriol, and estrone using reported experimental data from PubChem. 

For ERa logP Vs. solubility graph compares LogP and water solubility in three estrogens to explore how lipophilicity relates to water solubility.

For ERa descriptor activity graph compares average molecular weight, LogP, and TPSA between active and inactive chemicals in the ERα assay dataset.

For ERa descriptor Box plots comparing molecular weight, LogP, and TPSA distributions between active and inactive ERα assay chemicals.

 For ERa similarities vs activity graph shows the percentage of active ERα assay chemicals across different structural similarity ranges to estradiol. 

 For Era similarity group counts graph shows how many chemicals fall into each structural similarity range compared with estradiol.
