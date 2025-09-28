# Core AI / ML Cheat Sheet

This README contains a comprehensive guide to machine learning for core AI engineers, including pipeline steps, preprocessing, feature selection, regularization, evaluation, and examples with code syntax.

## 1. ML Pipeline Steps (Flexible per use-case)

| Step                               | Purpose                                                         | Notes                                  |
| ---------------------------------- | --------------------------------------------------------------- | -------------------------------------- |
| 1. Data Collection                 | Gather data from CSV, DB, API, sensors                          | Ensure data quality                    |
| 2. Exploratory Data Analysis (EDA) | Understand distributions, correlations, class balance, outliers | Use visualizations, summary statistics |
| 3. Data Preprocessing              | Clean, scale, encode, handle missing values                     | Prepares data for modeling             |
| 4. Feature Engineering & Selection | Create new features, reduce redundancy                          | Improves model performance             |
| 5. Data Balancing                  | Handle class imbalance in classification                        | Oversampling, undersampling, SMOTE     |
| 6. Model Training                  | Train algorithms with regularization & hyperparameters          | Include cross-validation               |
| 7. Evaluation                      | Metrics: accuracy, precision, recall, F1, RMSE, AUC             | Use validation/test sets               |
| 8. Deployment & Monitoring         | Serve model, track performance, detect drift                    | Pipelines, MLflow, logging             |

## 2. Data Preprocessing

### 2.1 Handling Missing Values

| Method                                            | Use Case                           | Python Function                                       | Code Example                                               |
| ------------------------------------------------- | ---------------------------------- | ----------------------------------------------------- | ---------------------------------------------------------- |
| Drop rows/columns                                 | Low missing %, data not critical   | `df.dropna()`                                         | `df.dropna(subset=['age', 'income'], inplace=True)`        |
| Mean/Median/Mode                                  | Numerical & categorical            | `SimpleImputer(strategy='mean/median/most_frequent')` | `from sklearn.impute import SimpleImputer                  |
| imputer = SimpleImputer(strategy='median')        |                                    |                                                       |                                                            |
| df['age'] = imputer.fit_transform(df[['age']])`   |                                    |                                                       |                                                            |
| KNN Imputer                                       | Predict missing using neighbors    | `KNNImputer()`                                        | `from sklearn.impute import KNNImputer                     |
| imputer = KNNImputer(n_neighbors=5)               |                                    |                                                       |                                                            |
| df_imputed = imputer.fit_transform(df)`           |                                    |                                                       |                                                            |
| Regression Imputer                                | Predict using regression           | Custom model                                          | `# Use linear regression to predict missing 'income'       |
| from sklearn.linear_model import LinearRegression |                                    |                                                       |                                                            |
| model = LinearRegression()                        |                                    |                                                       |                                                            |
| model.fit(X_train_known, y_train_known)           |                                    |                                                       |                                                            |
| df_missing['income'] = model.predict(X_missing)`  |                                    |                                                       |                                                            |
| Flagging                                          | When missing itself is informative | `df['col_missing'] = df['col'].isnull().astype(int)`  | `df['income_missing'] = df['income'].isnull().astype(int)` |

### 2.2 Scaling & Normalization

| Method                                                             | Formula                   | Use Case           | sklearn Function   | Code Example                                      |   |                 |                |                                               |
| ------------------------------------------------------------------ | ------------------------- | ------------------ | ------------------ | ------------------------------------------------- | - | --------------- | -------------- | --------------------------------------------- |
| Standardization                                                    | z = (x - mean)/std        | Most ML models     | `StandardScaler()` | `from sklearn.preprocessing import StandardScaler |   |                 |                |                                               |
| scaler = StandardScaler()                                          |                           |                    |                    |                                                   |   |                 |                |                                               |
| df[['age','income']] = scaler.fit_transform(df[['age','income']])` |                           |                    |                    |                                                   |   |                 |                |                                               |
| Min-Max Scaling                                                    | z = (x - min)/(max - min) | Neural nets        | `MinMaxScaler()`   | `from sklearn.preprocessing import MinMaxScaler   |   |                 |                |                                               |
| scaler = MinMaxScaler()                                            |                           |                    |                    |                                                   |   |                 |                |                                               |
| df[['income']] = scaler.fit_transform(df[['income']])`             |                           |                    |                    |                                                   |   |                 |                |                                               |
| Robust Scaling                                                     | z = (x - median)/IQR      | Outlier-heavy data | `RobustScaler()`   | `from sklearn.preprocessing import RobustScaler   |   |                 |                |                                               |
| scaler = RobustScaler()                                            |                           |                    |                    |                                                   |   |                 |                |                                               |
| df[['age']] = scaler.fit_transform(df[['age']])`                   |                           |                    |                    |                                                   |   |                 |                |                                               |
| Normalization                                                      | x /                       |                    | x                  |                                                   |   | Text embeddings | `Normalizer()` | `from sklearn.preprocessing import Normalizer |
| scaler = Normalizer()                                              |                           |                    |                    |                                                   |   |                 |                |                                               |
| df_normalized = scaler.fit_transform(df[['feature1','feature2']])` |                           |                    |                    |                                                   |   |                 |                |                                               |

### 2.3 Encoding Categorical Variables

| Method                                                        | Use Case                  | sklearn/pandas     | Code Example                                      |
| ------------------------------------------------------------- | ------------------------- | ------------------ | ------------------------------------------------- |
| One-Hot Encoding                                              | Low cardinality           | `pd.get_dummies()` | `df = pd.get_dummies(df, columns=['color'])`      |
| Ordinal Encoding                                              | Ordered categories        | `OrdinalEncoder()` | `from sklearn.preprocessing import OrdinalEncoder |
| encoder = OrdinalEncoder()                                    |                           |                    |                                                   |
| df['size'] = encoder.fit_transform(df[['size']])`             |                           |                    |                                                   |
| Frequency/Target Encoding                                     | High cardinality          | Custom mapping     | `freq_map = df['city'].value_counts() / len(df)   |
| df['city_encoded'] = df['city'].map(freq_map)`                |                           |                    |                                                   |
| Embeddings                                                    | Very high-cardinality, DL | `nn.Embedding()`   | `# PyTorch example                                |
| import torch                                                  |                           |                    |                                                   |
| embedding = torch.nn.Embedding(num_categories, embedding_dim) |                           |                    |                                                   |
| embedded_features = embedding(category_indices)`              |                           |                    |                                                   |

### 2.4 Data Balancing (Classification)

| Method                                                   | Use Case               | Python                    | Code Example                                            |
| -------------------------------------------------------- | ---------------------- | ------------------------- | ------------------------------------------------------- |
| Oversampling                                             | Small datasets         | `SMOTE()`                 | `from imblearn.over_sampling import SMOTE               |
| smote = SMOTE()                                          |                        |                           |                                                         |
| X_res, y_res = smote.fit_resample(X_train, y_train)`     |                        |                           |                                                         |
| Undersampling                                            | Large datasets         | `RandomUnderSampler()`    | `from imblearn.under_sampling import RandomUnderSampler |
| rus = RandomUnderSampler()                               |                        |                           |                                                         |
| X_res, y_res = rus.fit_resample(X_train, y_train)`       |                        |                           |                                                         |
| Class Weights                                            | Model knows importance | `class_weight='balanced'` | `from sklearn.ensemble import RandomForestClassifier    |
| model = RandomForestClassifier(class_weight='balanced')` |                        |                           |                                                         |

## 3. Feature Selection

| Method                                                   | Description                          | Python                                       | Code Example                                                  |
| -------------------------------------------------------- | ------------------------------------ | -------------------------------------------- | ------------------------------------------------------------- |
| Filter                                                   | Correlation, chi-square, mutual info | `SelectKBest`                                | `from sklearn.feature_selection import SelectKBest, f_classif |
| selector = SelectKBest(score_func=f_classif, k=10)       |                                      |                                              |                                                               |
| X_new = selector.fit_transform(X_train, y_train)`        |                                      |                                              |                                                               |
| Wrapper                                                  | RFE                                  | `RFE`                                        | `from sklearn.feature_selection import RFE                    |
| from sklearn.linear_model import LogisticRegression      |                                      |                                              |                                                               |
| rfe = RFE(LogisticRegression(), n_features_to_select=10) |                                      |                                              |                                                               |
| X_rfe = rfe.fit_transform(X_train, y_train)`             |                                      |                                              |                                                               |
| Embedded                                                 | Lasso, Tree-based importance         | `Lasso`, `RandomForest.feature_importances_` | `from sklearn.linear_model import Lasso                       |
| lasso = Lasso(alpha=0.01)                                |                                      |                                              |                                                               |
| lasso.fit(X_train, y_train)                              |                                      |                                              |                                                               |
| selected_features = X_train.columns[lasso.coef_ != 0]`   |                                      |                                              |                                                               |

## 4. Regularization

| Type                                                        | Formula / Mechanism                         | Effect                            | Python                                 | Code Example                                          |
| ----------------------------------------------------------- | ------------------------------------------- | --------------------------------- | -------------------------------------- | ----------------------------------------------------- |
| L1 (Lasso)                                                  | sum(abs(weights))                           | Sparsity, feature selection       | `Lasso(alpha=0.01)`                    | `from sklearn.linear_model import Lasso               |
| lasso = Lasso(alpha=0.01)                                   |                                             |                                   |                                        |                                                       |
| lasso.fit(X_train, y_train)`                                |                                             |                                   |                                        |                                                       |
| L2 (Ridge)                                                  | sum(weights^2)                              | Shrinks weights, reduces variance | `Ridge(alpha=0.01)`                    | `from sklearn.linear_model import Ridge               |
| ridge = Ridge(alpha=0.01)                                   |                                             |                                   |                                        |                                                       |
| ridge.fit(X_train, y_train)`                                |                                             |                                   |                                        |                                                       |
| ElasticNet                                                  | L1 + L2                                     | Mix of sparsity + shrinkage       | `ElasticNet(alpha=0.01, l1_ratio=0.5)` | `from sklearn.linear_model import ElasticNet          |
| enet = ElasticNet(alpha=0.01, l1_ratio=0.5)                 |                                             |                                   |                                        |                                                       |
| enet.fit(X_train, y_train)`                                 |                                             |                                   |                                        |                                                       |
| Dropout                                                     | Randomly zero neurons                       | Prevent overfitting in NN         | `nn.Dropout(p=0.5)`                    | `import torch.nn as nn                                |
| drop = nn.Dropout(p=0.5)`                                   |                                             |                                   |                                        |                                                       |
| Early Stopping                                              | Stop training when val loss stops improving | Avoid overfitting                 | Keras callback                         | `from tensorflow.keras.callbacks import EarlyStopping |
| early_stop = EarlyStopping(monitor='val_loss', patience=5)` |                                             |                                   |                                        |                                                       |

## 5. Model Evaluation Metrics

| Task                                                | Metric    | Description                         | sklearn               | Code Example                                     |
| --------------------------------------------------- | --------- | ----------------------------------- | --------------------- | ------------------------------------------------ |
| Classification                                      | Accuracy  | Correct predictions / total         | `accuracy_score`      | `from sklearn.metrics import accuracy_score      |
| accuracy = accuracy_score(y_test, y_pred)`          |           |                                     |                       |                                                  |
|                                                     | Precision | TP / (TP + FP)                      | `precision_score`     | `from sklearn.metrics import precision_score     |
| precision = precision_score(y_test, y_pred)`        |           |                                     |                       |                                                  |
|                                                     | Recall    | TP / (TP + FN)                      | `recall_score`        | `from sklearn.metrics import recall_score        |
| recall = recall_score(y_test, y_pred)`              |           |                                     |                       |                                                  |
|                                                     | F1-score  | Harmonic mean of precision & recall | `f1_score`            | `from sklearn.metrics import f1_score            |
| f1 = f1_score(y_test, y_pred)`                      |           |                                     |                       |                                                  |
|                                                     | AUC-ROC   | Area under ROC curve                | `roc_auc_score`       | `from sklearn.metrics import roc_auc_score       |
| auc = roc_auc_score(y_test, y_pred_prob)`           |           |                                     |                       |                                                  |
| Regression                                          | RMSE      | sqrt(mean squared error)            | `mean_squared_error`  | `from sklearn.metrics import mean_squared_error  |
| import numpy as np                                  |           |                                     |                       |                                                  |
| rmse = np.sqrt(mean_squared_error(y_test, y_pred))` |           |                                     |                       |                                                  |
|                                                     | MAE       | Mean absolute error                 | `mean_absolute_error` | `from sklearn.metrics import mean_absolute_error |
| mae = mean_absolute_error(y_test, y_pred)`          |           |                                     |                       |                                                  |
|                                                     | R2        | Explained variance                  | `r2_score`            | `from sklearn.metrics import r2_score            |
| r2 = r2_score(y_test                                |           |                                     |                       |                                                  |
# ML Pipeline Examples and Notes

This document contains detailed ML pipeline examples with code for different scenarios and best practice notes for AI engineers.

## 1. Sklearn Pipeline Example

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Define numerical and categorical features
num_features = ['age', 'income']
cat_features = ['city', 'gender']

# Preprocessing pipelines
num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_transformer, num_features),
    ('cat', cat_transformer, cat_features)
])

# Full ML Pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(class_weight='balanced'))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
```

## 2. Common ML Pipelines

### Pipeline 1: Small Dataset, Imbalanced, Tree-Based

1. Impute missing values → median/mode
2. One-hot encode categorical features
3. Balance classes using SMOTE
4. Train RandomForest or XGBoost
5. Evaluate: F1 score, ROC-AUC

### Pipeline 2: Large Dataset, Numerical, Neural Network

1. Impute missing values → median
2. Scale features using StandardScaler/MinMaxScaler
3. Train/Test split
4. Train neural network with Dropout + EarlyStopping
5. Evaluate: Accuracy / RMSE

### Pipeline 3: High-Dimensional Dataset (1000+ features)

1. Impute missing values → median
2. StandardScaler
3. Feature Selection: Filter (correlation / mutual information)
4. Train model with L1 / ElasticNet regularization
5. Evaluate: Cross-validation, RMSE / F1

### Pipeline 4: Text Classification

1. Handle missing text (replace with empty string)
2. Text preprocessing: lowercase, remove punctuation, tokenization
3. Convert text to embeddings (TF-IDF or Word2Vec)
4. Train model (Logistic Regression / Neural Network)
5. Evaluate: Accuracy, F1-score, AUC

## 3. Notes & Best Practices

* Always split data into Train/Validation/Test sets
* Avoid data leakage: fit transformers only on training data, then transform test/validation
* Feature engineering can have more impact than the choice of model
* Use pipelines to ensure reproducibility
* Monitor data drift and model drift in production environments
* Regularization (L1, L2, ElasticNet) helps reduce overfitting, especially in high-dimensional data
* For neural networks, combine Dropout and EarlyStopping for better generalization
