import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Load the dataset locally from your folder
df = pd.read_csv('placement-dataset.csv')

# Drop the index column if it's there
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

# 2. Split into features and target (Matches your app.py columns exactly)
X = df[['cgpa', 'iq']]
y = df['placement']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train the model using your laptop's Python version
clf = LogisticRegression()
clf.fit(X_train, y_train)

# 4. Overwrite the old pickle file
joblib.dump(clf, 'classifier_model.pkl')
print("✅ Success! Model trained locally from your CSV file!")