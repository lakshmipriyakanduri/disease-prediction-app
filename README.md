# disease-prediction-app
Machine learning web app that predicts benign vs malignant tumors from 30 medical features using XGBoost, built with Scikit-Learn and Streamlit.
# Disease Prediction App

An end-to-end machine learning project that predicts whether a tumor is benign or malignant from 30 medical measurements, deployed as an interactive Streamlit web app.

**Live app:** [https://disease-prediction-app-wtkjrktiezjzgjo2abnnqc.streamlit.app/]

> Educational demo only. This is not a medical diagnosis tool.

## Dataset
- Breast Cancer Wisconsin dataset (scikit-learn built-in)
- 569 patient records, 30 numeric features, no missing values
- Class balance: 63% benign, 37% malignant

## Approach
1. Exploratory checks: shape, class balance, missing values
2. Split: 80% train and 20% test (stratified)
3. Compared Logistic Regression, SVM and XGBoost with 5-fold cross-validation
4. Tuned XGBoost with GridSearchCV (max_depth, n_estimators, learning_rate, subsample)
5. Evaluated with accuracy, precision, recall and a confusion matrix
6. Deployed with Streamlit

## Results
| Model | 5-fold CV accuracy |
|---|---|
| Logistic Regression | 98.0% |
| SVM | 97.1% |
| XGBoost | 96.9% |

Tuned XGBoost on the test set:
- Test accuracy: 95.6%
- Train accuracy: 100% (a 4.4 point gap, which shows mild overfitting)
- Recall on malignant cases: 90.5% (38 of 42 caught)

Logistic Regression scored slightly higher in cross-validation, which is common on small, clean datasets.

## Limitations
- The model missed 4 of 42 malignant cases in the test set. In a real setting the decision threshold would be lowered to improve recall.
- The app lets you set the 10 most important features. The other 20 use dataset averages, so predictions near the average are less confident.

## Files
- `train.py` trains, evaluates and saves the model
- `app.py` is the Streamlit app
- `model.joblib` is the saved model
- `requirements.txt` lists the dependencies

## Run locally
    pip install -r requirements.txt
    python train.py
    python -m streamlit run app.py

## Tech stack
Python, Pandas, NumPy, Scikit-Learn, XGBoost, Streamlit, Joblib
