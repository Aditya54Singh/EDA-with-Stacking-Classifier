# EDA-with-Stacking-Classifier

# 🧠 Stacking Classifier with Exploratory Data Analysis (EDA)

This project demonstrates how to **build an ensemble stacking classifier** using multiple machine learning models, along with **comprehensive Exploratory Data Analysis (EDA)** to understand the dataset. It includes **hyperparameter tuning** using GridSearchCV and evaluates model performance on a synthetic classification dataset.

---

## 📌 Features
✅ **Synthetic dataset generation** using `make_classification` from `sklearn`.  
✅ **EDA with visualizations** – heatmaps, pairplots, histograms, and target distribution.  
✅ **Data preprocessing** – train-test split and feature scaling using `StandardScaler`.  
✅ **Model selection and hyperparameter tuning** using `GridSearchCV`.  
✅ **Base models** – Random Forest, Gradient Boosting, Support Vector Classifier.  
✅ **Meta-model** – Logistic Regression.  
✅ **StackingClassifier** for combining models to improve performance.  
✅ **Accuracy evaluation** on test data.

---

## 📂 Project Structure
```bash
stacking_with_eda.py   # Main code file
README.md              # Project documentation
```

---

## 🛠️ Libraries Used
```python
numpy
pandas
seaborn
matplotlib
scikit-learn
```

---

## 📊 Exploratory Data Analysis
The project performs EDA with the following visualizations:
- **Correlation Heatmap** – to check relationships between features.
- **Pairplot (KDE)** – to visualize feature distribution and class separation.
- **Countplot** – to check class distribution.
- **Histograms** – to analyze feature distributions.

---

## 🔧 Model Training & Stacking
### 1️⃣ Data Preparation
- **Synthetic dataset**: 1000 samples, 10 features, 2 classes.
- **Train-Test Split**: 80-20.
- **Feature Scaling**: StandardScaler.

### 2️⃣ Hyperparameter Tuning
Performed using `GridSearchCV` for:
- **RandomForestClassifier**
- **GradientBoostingClassifier**
- **SVC**

### 3️⃣ Stacking Classifier
The best estimators are combined using **StackingClassifier**:
```python
stack = StackingClassifier(
    estimators=[('rf', best_rf), ('gb', best_gb), ('svc', best_svc)],
    final_estimator=LogisticRegression(),
    cv=4
)
```

---

## 📈 Output
- Prints the **best hyperparameters** found for each base model.
- Evaluates **stacking classifier accuracy** on test data.

---

## ▶️ How to Run
### 🔹 Run on Google Colab
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ez2CAXKiEUtGq87iFixygoAdMTwotbOm)

### 🔹 Run Locally
```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
python stacking_with_eda.py
```

---

## 📜 Results
- Shows **EDA plots** to understand feature relationships.
- Displays **best parameters** for each model.
- Prints **accuracy score of the final stacking model**.

---

## 🚀 Future Improvements
🔹 Use **real-world datasets** (e.g., from Kaggle).  
🔹 Try **different meta-models** (e.g., XGBoost, Neural Networks).  
🔹 Add **cross-validation metrics and confusion matrix**.  
🔹 Deploy using **Streamlit or Flask** for interactive usage.
