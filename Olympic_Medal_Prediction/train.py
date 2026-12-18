"""Olympic Medal Prediction — Rakshith Reddy Bellibatlu Chandrashekarareddy."""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
RUN = Path("reproduced_results")
RUN.mkdir(exist_ok=True)


# Original cell 0
# Data manipulation
import pandas as pd
import numpy as np

# Data visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Display settings
pd.set_option('display.max_columns', None)

# Ignore unnecessary warnings
import warnings
warnings.filterwarnings('ignore')

# Original cell 1
data_path = Path(os.environ.get("OLYMPIC_DATA", "data/athlete_events.csv"))
if not data_path.is_file():
    raise FileNotFoundError("Place athlete_events.csv in data/ or set OLYMPIC_DATA.")
df = pd.read_csv(data_path, engine="python")

# Original cell 2
df.head()

# Original cell 3
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Original cell 4
df.info()

# Original cell 5
df.describe()

# Original cell 6
df.describe(include='object')

# Original cell 7
#check missing values
missing = pd.DataFrame({
    'Missing Values': df.isnull().sum(),
    'Percentage': (df.isnull().sum() / len(df)) * 100
})

missing.sort_values(
    by='Missing Values',
    ascending=False
)

# Original cell 8
#check duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# Original cell 9
# EDA
print(df.shape)

# Original cell 10
df.info()

# Original cell 11
df.describe()

# Original cell 12
#How many athletes won medals
df['Medal'].value_counts()

# Original cell 13
print(df['Medal'].value_counts(normalize=True) * 100)

# Original cell 14
#Visualise medals won
df['Medal_Status'] = df['Medal'].fillna('No Medal')

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x='Medal_Status',
    order=['No Medal', 'Gold', 'Silver', 'Bronze']
)

plt.title('Medal vs No Medal Distribution')
plt.xlabel('Medal Status')
plt.ylabel('Number of Records')
plt.savefig(RUN / "medal_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 15
# medal distribution by gender
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x='Sex', hue='Medal')

plt.title('Medal Distribution by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Athletes')

plt.savefig(RUN / "medals_by_gender.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 16
#which countries won most medals
medal_winners = df[df['Medal'].notna()]

top_countries = (
    medal_winners['NOC']
    .value_counts()
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_countries.index,
    y=top_countries.values
)

plt.title('Top 10 Countries by Olympic Medal Entries')
plt.xlabel('Country (NOC)')
plt.ylabel('Number of Medal Entries')

plt.savefig(RUN / "top_nocs.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 17
#which sport has most medals
top_sports = (
    medal_winners['Sport']
    .value_counts()
    .head(10)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_sports.values,
    y=top_sports.index
)

plt.title('Top 10 Sports by Medal Entries')
plt.xlabel('Number of Medal Entries')
plt.ylabel('Sport')

plt.savefig(RUN / "top_sports.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 18
#Age distribution among medal winners
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x='Age',
    hue='Medal_Status',
    bins=30,
    element='step',
    stat='density',
    common_norm=False
)

plt.title('Age Distribution: Medal vs No Medal')
plt.xlabel('Age')
plt.ylabel('Density')

plt.savefig(RUN / "age_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 19
#height and weight analysis
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x='Medal_Status',
    y='Height',
    order=['No Medal', 'Gold', 'Silver', 'Bronze']
)

plt.title('Height Distribution by Medal Status')
plt.xlabel('Medal Status')
plt.ylabel('Height (cm)')

plt.savefig(RUN / "height_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 20
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x='Medal_Status',
    y='Weight',
    order=['No Medal', 'Gold', 'Silver', 'Bronze']
)

plt.title('Weight Distribution by Medal Status')
plt.xlabel('Medal Status')
plt.ylabel('Weight (kg)')

plt.savefig(RUN / "weight_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 21
#Step 3 – Data Cleaning and Preprocessing

# Original cell 22
#working Copy
df_clean = df.copy()

print("Original dataset:", df.shape)
print("Working dataset:", df_clean.shape)

# Original cell 23
#creating Target Variable
df_clean['Medal_Won'] = df_clean['Medal'].notna().astype(int)

df_clean[['Name', 'Sport', 'Medal', 'Medal_Won']].head(10)

# Original cell 24
print(df_clean['Medal_Won'].value_counts())

print("\nPercentage distribution:")
print(df_clean['Medal_Won'].value_counts(normalize=True) * 100)

# Original cell 25
#Deleting DUplicate records
print("Duplicates before:", df_clean.duplicated().sum())

df_clean = df_clean.drop_duplicates()

print("Duplicates after:", df_clean.duplicated().sum())

print("New dataset shape:", df_clean.shape)

# Original cell 26
#Analyzing missing values
missing_by_sport = df_clean.groupby('Sport')[
    ['Age', 'Height', 'Weight']
].apply(lambda x: x.isnull().mean() * 100)

missing_by_sport.sort_values(
    by='Height',
    ascending=False
).head(15)

# Original cell 27
#missing values by medal outcome
df_clean.groupby('Medal_Won')[
    ['Age', 'Height', 'Weight']
].apply(lambda x: x.isnull().mean() * 100)

# Original cell 28
#target distribution after duplicate removal
print("Target distribution after removing duplicates:")

print(df_clean['Medal_Won'].value_counts())

print("\nPercentage distribution:")

print(df_clean['Medal_Won'].value_counts(normalize=True) * 100)

# Original cell 29
#Feature selection

# Original cell 30
df_clean.columns.tolist()

# Original cell 31
#initial feature list
features = [
    'Sex',
    'Age',
    'Height',
    'Weight',
    'NOC',
    'Year',
    'Season',
    'Sport',
    'Event'
]

target = 'Medal_Won'

X = df_clean[features]
y = df_clean[target]

print("Feature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

X.head()

# Original cell 32
# Check missing values in each feature

missing_values = X.isnull().sum()

missing_percentage = (X.isnull().mean() * 100).round(2)

missing_summary = pd.DataFrame({
    'Missing Values': missing_values,
    'Missing Percentage': missing_percentage
})

print(missing_summary)

# Original cell 33
# Chronological train-test split

train_mask = X['Year'] <= 2008
test_mask = X['Year'] > 2008

X_train = X[train_mask].copy()
X_test = X[test_mask].copy()

y_train = y[train_mask].copy()
y_test = y[test_mask].copy()

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining years:")
print(X_train['Year'].min(), "-", X_train['Year'].max())

print("\nTesting years:")
print(X_test['Year'].min(), "-", X_test['Year'].max())

# Original cell 34
print("Training target distribution:")
print(y_train.value_counts())
print("\nTraining percentages:")
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\nTesting target distribution:")
print(y_test.value_counts())
print("\nTesting percentages:")
print((y_test.value_counts(normalize=True) * 100).round(2))

# Original cell 35
#preprocessing pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Numerical and categorical features
numerical_features = ['Age', 'Height', 'Weight', 'Year']

categorical_features = [
    'Sex', 'NOC', 'Season', 'Sport', 'Event'
]

# Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine both pipelines
preprocessor = ColumnTransformer(transformers=[
    ('num', numerical_pipeline, numerical_features),
    ('cat', categorical_pipeline, categorical_features)
])

print("Preprocessing pipeline created successfully!")

# Original cell 36
# Fit preprocessing ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same preprocessing to testing data
X_test_processed = preprocessor.transform(X_test)

print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)

# Original cell 37
#Training Model - Logistic Regression
from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression(
    max_iter=500,
    class_weight='balanced',
    random_state=42
)

# Train model
model.fit(X_train_processed, y_train)

print("Model training completed!")

# Original cell 38
#Predictions
# Predict medal outcomes
y_pred = model.predict(X_test_processed)

# Prediction probabilities
y_prob = model.predict_proba(X_test_processed)[:, 1]

print("Predictions completed!")

# Original cell 39
#Model Evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Original cell 40
#Visualise the confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Medal', 'Medal'],
    yticklabels=['No Medal', 'Medal']
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Logistic Regression')
plt.savefig(RUN / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 41
#Comparing against baseline model
from sklearn.dummy import DummyClassifier

dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train_processed, y_train)

dummy_pred = dummy.predict(X_test_processed)

print("Baseline Accuracy:", accuracy_score(y_test, dummy_pred))
print("Baseline Medal Recall:", recall_score(y_test, dummy_pred, zero_division=0))

# Original cell 42
#Identifying important Features
feature_names = preprocessor.get_feature_names_out()

coefficients = model.coef_[0]

importance = pd.Series(
    abs(coefficients),
    index=feature_names
).sort_values(ascending=False).head(15)

importance.sort_values().plot(kind='barh', figsize=(9, 6))

plt.title('Top 15 Important Features')
plt.xlabel('Absolute Coefficient')
plt.savefig(RUN / "feature_coefficients.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 43
#ROC curve
from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, y_prob):.3f})')
plt.plot([0, 1], [0, 1], linestyle='--', label='Random Classifier')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Logistic Regression')
plt.legend()
plt.savefig(RUN / "roc_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# Original cell 44
#Decision Tree
from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    max_depth=15,
    class_weight='balanced',
    random_state=42
)

dt_model.fit(X_train_processed, y_train)

dt_pred = dt_model.predict(X_test_processed)
dt_prob = dt_model.predict_proba(X_test_processed)[:, 1]

# Original cell 45
#Random Forest
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

rf_pred = rf_model.predict(X_test_processed)
rf_prob = rf_model.predict_proba(X_test_processed)[:, 1]


# Original cell 46
results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest'],
    'Accuracy': [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred)
    ],
    'Precision': [
        precision_score(y_test, y_pred),
        precision_score(y_test, dt_pred),
        precision_score(y_test, rf_pred)
    ],
    'Recall': [
        recall_score(y_test, y_pred),
        recall_score(y_test, dt_pred),
        recall_score(y_test, rf_pred)
    ],
    'F1 Score': [
        f1_score(y_test, y_pred),
        f1_score(y_test, dt_pred),
        f1_score(y_test, rf_pred)
    ],
    'ROC-AUC': [
        roc_auc_score(y_test, y_prob),
        roc_auc_score(y_test, dt_prob),
        roc_auc_score(y_test, rf_prob)
    ]
})

print(results)

# Original cell 47
#Model Comparision Chart
results_melted = results.melt(
    id_vars='Model',
    var_name='Metric',
    value_name='Score'
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=results_melted,
    x='Metric',
    y='Score',
    hue='Model'
)

plt.ylim(0, 1)
plt.title('Model Performance Comparison')
plt.ylabel('Score')
plt.xlabel('Evaluation Metric')
plt.legend(title='Model')
plt.savefig(RUN / "model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

results.to_csv(RUN / "model_metrics.csv", index=False)
print(results.to_string(index=False))
