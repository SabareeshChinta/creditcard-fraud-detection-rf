import pandas as pd
data = pd.read_csv("creditcard.csv")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
x = data.drop("Class", axis=1)
y = data["Class"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42,stratify=y)
rf=RandomForestClassifier(
    n_estimators=25, random_state=42
)
print("Training the model...")
rf.fit(x_train, y_train)
print("Evaluating the model...")
y_pred=rf.predict(x_test)
print("Actual frauds:", sum(y_test))
print("Predicted frauds:", sum(y_pred))
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))