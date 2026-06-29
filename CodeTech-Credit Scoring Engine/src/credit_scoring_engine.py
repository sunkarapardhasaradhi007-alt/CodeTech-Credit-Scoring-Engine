"""
Credit Scoring Engine

This project predicts whether a customer has
Good Credit or Bad Credit using Machine Learning.

Algorithm : Random Forest Classifier
Domain : Artificial Intelligence
"""
# Import required libraries

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

from sklearn.metrics import classification_report

from sklearn.metrics import confusion_matrix

from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
# Load the dataset

print("Loading credit dataset...\n")

data = pd.read_csv("../data/credit_data.csv")

print("Dataset loaded successfully.\n")
# Display dataset information

print("First five records:\n")

print(data.head())

print("\nTotal Records :", len(data))

print("\nDataset Information:\n")

data.info()

print("\nMissing Values:\n")
# Fill missing values

data = data.fillna("Unknown")

print("\nMissing values handled successfully.")
print(data.isnull().sum())
# Remove unnecessary column

data = data.drop(columns=["Unnamed: 0"])

# Convert categorical values into numbers

categorical_columns = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
    "Risk"
]

encoder = LabelEncoder()

for column in categorical_columns:
    data[column] = encoder.fit_transform(data[column])

print("\nCategorical data converted successfully.")

print(data.head())
# Separate features and target

X = data.drop("Risk", axis=1)

y = data["Risk"]

print("\nFeatures and target separated successfully.")
# Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records :", len(X_train))

print("Testing Records :", len(X_test))
# Train the Random Forest model

print("\nTraining the model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model trained successfully.")
# Predict the test data

predictions = model.predict(X_test)

print("\nPrediction completed.")
# Calculate model accuracy

accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy : {accuracy * 100:.2f}%")

with open("../outputs/model_accuracy.txt", "w") as file:
    file.write(f"Model Accuracy : {accuracy * 100:.2f}%")
# Display and save classification report

report = classification_report(y_test, predictions)

print("\nClassification Report\n")

print(report)

with open("../outputs/classification_report.txt", "w") as file:
    file.write(report)
    
 # Create confusion matrix

cm = confusion_matrix(y_test, predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bad", "Good"]
)

display.plot(cmap="Blues")

plt.title("Credit Scoring Confusion Matrix")

plt.savefig("../outputs/confusion_matrix.png")

plt.show()
# Save prediction results

results = X_test.copy()

results["Actual"] = y_test.values

results["Predicted"] = predictions

results.to_csv("../outputs/predictions.csv", index=False)

print("\nPrediction results saved successfully.")
print("\nProgram completed successfully.")




