
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

# Project folders
project = Path.home() / "PycharmProjects" / "CobberLearnChemProjects"
data = project / "data"

# Separate folder for our new evaluation results
output = data / "ERa_Model_Reevaluation"
output.mkdir(parents=True, exist_ok=True)

# Load the existing dataset
X = np.load(data / "ERa_ML_X_final.npy")
y = np.load(data / "ERa_ML_y_final.npy")

chemicals = pd.read_csv(
    data / "ERa_ML_final_chemicals.csv"
)

groups = chemicals["qsar_ready_smiles"].to_numpy()

assert len(X) == len(y) == len(groups)

# Preserve our original training and testing split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

train_groups = groups[train_idx]
test_groups = groups[test_idx]

assert set(train_groups).isdisjoint(set(test_groups))

# Calculate class imbalance
active = int((y_train == 1).sum())
inactive = int((y_train == 0).sum())
ratio = inactive / active

print("\n--- DATASET VERIFICATION ---")
print("Total chemicals:", len(X))
print("Training chemicals:", len(X_train))
print("Testing chemicals:", len(X_test))
print("Training active:", active)
print("Training inactive:", inactive)
print("Class imbalance ratio:", round(ratio, 2))
print("Shared structures:", len(
    set(train_groups) & set(test_groups)
))
print("New results folder:", output)
print("\nDataset ready for model reevaluation!")


from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# Define the original models
models = {
    "Majority Baseline": DummyClassifier(
        strategy="prior"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        class_weight="balanced",
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        n_jobs=-1
    ),

    "Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100,
        random_state=42
    )
}

# Add three XGBoost configurations
for name in [
    "XGBoost Unweighted",
    "XGBoost Moderate",
    "XGBoost Full"
]:
    models[name] = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )


# Calculate class weights using training labels only
def prepare_model(name, model, labels):
    fitted = clone(model)

    positive = int((labels == 1).sum())
    negative = int((labels == 0).sum())

    imbalance_ratio = negative / positive

    if name == "XGBoost Unweighted":
        fitted.set_params(scale_pos_weight=1.0)

    elif name == "XGBoost Moderate":
        fitted.set_params(
            scale_pos_weight=np.sqrt(imbalance_ratio)
        )

    elif name == "XGBoost Full":
        fitted.set_params(
            scale_pos_weight=imbalance_ratio
        )

    return fitted


print("\n--- MODELS READY ---")

for name in models:
    print(name)

print("\nTotal configurations:", len(models))


from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# Function to calculate performance metrics
def evaluate(name, actual, predicted, scores):

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predicted),
        "Balanced Accuracy": balanced_accuracy_score(
            actual, predicted
        ),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(
            actual, predicted, zero_division=0
        ),
        "ROC AUC": roc_auc_score(actual, scores),
        "Average Precision": average_precision_score(
            actual, scores
        ),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "False Positive Rate (%)": 100 * fp / (fp + tn),
        "False Negative Rate (%)": 100 * fn / (fn + tp)
    }


# Create the same five training folds
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=123
)

folds = list(
    cv.split(X_train, y_train, train_groups)
)

results = []
oof_predictions = {}

print("\n--- MODEL REEVALUATION ---")

for name, model in models.items():

    print(f"\nTraining: {name}", flush=True)

    oof_scores = np.full(len(y_train), np.nan)

    for fold_number, (fit_idx, val_idx) in enumerate(
        folds, start=1
    ):

        # Calculate class weights from this fold only
        fitted = prepare_model(
            name, model, y_train[fit_idx]
        )

        fitted.fit(
            X_train[fit_idx],
            y_train[fit_idx]
        )

        X_val = X_train[val_idx]
        y_val = y_train[val_idx]

        # Obtain continuous prediction scores
        if hasattr(fitted, "predict_proba"):
            scores = fitted.predict_proba(X_val)[:, 1]
        else:
            scores = fitted.decision_function(X_val)

        predictions = fitted.predict(X_val)

        oof_scores[val_idx] = scores

        metrics = evaluate(
            name, y_val, predictions, scores
        )

        metrics["Fold"] = fold_number
        results.append(metrics)

        print(
            f"  Fold {fold_number} complete | "
            f"F1: {metrics['F1']:.4f} | "
            f"Recall: {metrics['Recall']:.4f}",
            flush=True
        )

    assert np.isfinite(oof_scores).all()
    oof_predictions[name] = oof_scores


# Save individual fold results
results_df = pd.DataFrame(results)

results_df.to_csv(
    output / "ERa_All_Model_CV_Folds.csv",
    index=False
)

# Calculate average performance across folds
summary = (
    results_df
    .drop(columns=["Fold"])
    .groupby("Model", as_index=False)
    .mean(numeric_only=True)
    .sort_values("F1", ascending=False)
)

summary.to_csv(
    output / "ERa_All_Model_Comparison.csv",
    index=False
)

# Save variability across folds
variability = (
    results_df
    .drop(columns=["Fold"])
    .groupby("Model")
    .std(numeric_only=True)
)

variability.to_csv(
    output / "ERa_Model_CV_Standard_Deviations.csv"
)

# Save out-of-fold scores for threshold analysis
np.savez_compressed(
    output / "ERa_OOF_Scores.npz",
    **oof_predictions
)

np.save(
    output / "ERa_OOF_Labels.npy",
    y_train
)

print("\n--- COMPLETE MODEL COMPARISON ---")

display_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC AUC",
    "Average Precision",
    "FP",
    "FN"
]

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nAll reevaluation results saved to:")
print(output)


from sklearn.metrics import precision_recall_curve

threshold_results = []

print("\n--- THRESHOLD OPTIMIZATION ---")

for name, scores in oof_predictions.items():

    # Exclude the majority baseline
    if name == "Majority Baseline":
        continue

    precision, recall, thresholds = precision_recall_curve(
        y_train, scores
    )

    # Calculate F1 for every available threshold
    p = precision[:-1]
    r = recall[:-1]

    f1_values = np.divide(
        2 * p * r,
        p + r,
        out=np.zeros_like(p),
        where=(p + r) != 0
    )

    # Select threshold with highest F1
    best_idx = np.argmax(f1_values)
    best_threshold = thresholds[best_idx]

    predictions = (
        scores >= best_threshold
    ).astype(int)

    metrics = evaluate(
        name,
        y_train,
        predictions,
        scores
    )

    metrics["Optimized Threshold"] = best_threshold

    threshold_results.append(metrics)

    print(f"\n{name}")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall: {metrics['Recall']:.4f}")
    print(f"F1-score: {metrics['F1']:.4f}")
    print(f"False positives: {metrics['FP']}")
    print(f"False negatives: {metrics['FN']}")


# Compare optimized models
optimized_df = pd.DataFrame(
    threshold_results
).sort_values(
    ["F1", "Recall"],
    ascending=False
)

optimized_df.to_csv(
    output / "ERa_Optimized_Model_Comparison.csv",
    index=False
)

print("\n--- OPTIMIZED MODEL COMPARISON ---")

print(
    optimized_df[
        [
            "Model",
            "Optimized Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC AUC",
            "Average Precision",
            "FP",
            "FN"
        ]
    ].round(4).to_string(index=False)
)

print("\nLeading candidate:")
print(optimized_df.iloc[0]["Model"])

print("\nThreshold optimization complete!")


import joblib

print("\n--- FINAL TEST SET EVALUATION ---")

# Select the best model based on optimized F1
best_row = optimized_df.iloc[0]

best_name = best_row["Model"]
best_threshold = float(
    best_row["Optimized Threshold"]
)

print("Selected model:", best_name)
print("Selected threshold:", best_threshold)

# Train selected model using all training chemicals
final_model = prepare_model(
    best_name,
    models[best_name],
    y_train
)

final_model.fit(X_train, y_train)

# Predict testing chemicals
if hasattr(final_model, "predict_proba"):
    test_scores = final_model.predict_proba(
        X_test
    )[:, 1]
    score_type = "predict_proba"
else:
    test_scores = final_model.decision_function(
        X_test
    )
    score_type = "decision_function"

test_predictions = (
    test_scores >= best_threshold
).astype(int)

# Evaluate selected model
final_metrics = evaluate(
    best_name,
    y_test,
    test_predictions,
    test_scores
)

# Evaluate majority baseline
baseline = clone(models["Majority Baseline"])
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)
baseline_scores = baseline.predict_proba(X_test)[:, 1]

baseline_metrics = evaluate(
    "Majority Baseline",
    y_test,
    baseline_predictions,
    baseline_scores
)

# Save final test results
final_results = pd.DataFrame([
    final_metrics,
    baseline_metrics
])

final_results.to_csv(
    output / "ERa_Final_Test_Results.csv",
    index=False
)

# Save selected trained model
joblib.dump(
    {
        "model": final_model,
        "model_name": best_name,
        "cutoff": best_threshold,
        "score_type": score_type
    },
    output / "ERa_Final_Model.joblib"
)

# Save testing predictions for graphs
np.savez_compressed(
    output / "ERa_Final_Test_Predictions.npz",
    actual=y_test,
    predicted=test_predictions,
    scores=test_scores
)

print("\n--- FINAL RESULTS ---")

print(
    final_results.round(4).to_string(index=False)
)

# Confusion matrix counts and percentages
cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

cm_percent = (
    cm / cm.sum(axis=1, keepdims=True)
) * 100

print("\nConfusion matrix (counts):")
print(cm)

print("\nConfusion matrix (percentages):")
print(np.round(cm_percent, 2))

print("\nFinal model and results saved!")
print(output)
