import argparse
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

parser = argparse.ArgumentParser(description="Train a decision tree on the Iris dataset.")
parser.add_argument("--test-size", type=float, default=0.2, help="Proportion of data to use for testing")
parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
args = parser.parse_args()

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=args.test_size, random_state=args.random_state
)

model = DecisionTreeClassifier(random_state=args.random_state)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print(cm)

os.makedirs("outputs", exist_ok=True)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
disp.plot()
plt.savefig("outputs/confusion_matrix.png")

joblib.dump(model, "outputs/model.joblib")
print("Model and confusion matrix saved to outputs/")