# 💳 Credit Card Fraud Detection using Machine Learning (Imbalanced Classification)

This project builds a Machine Learning system to detect **fraudulent credit card transactions** from a highly **imbalanced dataset** (fraud = very rare).

---

## 📌 Dataset
- Source: Kaggle Credit Card Fraud dataset (PCA-transformed features)
- Link to download the dataset : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download
- Features:
  - `V1` to `V28` → PCA components (anonymized)
  - `Amount` → transaction amount (scaled)
  - `Class` → target (0 = Normal, 1 = Fraud)

---

## ✅ Step-by-step: What I did in this project

### 1) Load the dataset
- Loaded `creditcard.csv` into a Pandas DataFrame.
- Checked top/bottom rows using `head()` / `tail()`.

### 2) Basic Data Understanding (EDA)
- Checked dataset shape using `data.shape`
- Checked column types and info using `data.info()`
- Verified missing values using:
  - `data.isnull().sum()`

### 3) Data Preprocessing
- Scaled the `Amount` column using **StandardScaler** (because it is not PCA-transformed like V1–V28).
- Removed duplicate transactions using:
  - `data.duplicated().sum()`
  - `data.drop_duplicates()`

### 4) Check Class Imbalance
- Verified imbalance using:
  - `data['Class'].value_counts()`
- Visualized it using count plot / bar plot.
- Learned why **accuracy can be misleading** on imbalanced datasets.

### 5) Create Feature Matrix and Target Vector
- Created:
  - `X = data.drop('Class', axis=1)`
  - `y = data['Class']`

### 6) Train-Test Split
- Split data into training and testing sets using:
  - `train_test_split(X, y, test_size=0.2, random_state=42)`

### 7) Baseline Model (Before Sampling)
- Trained **Logistic Regression** on imbalanced data.
- Evaluated using:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Built confusion matrix to see:
  - TP, FP, FN, TN

### 8) Handle Imbalance — Under-sampling
- Created:
  - `normal = data[data['Class']==0]`
  - `fraud  = data[data['Class']==1]`
- Randomly sampled the majority class to match minority count:
  - `normal_sample = normal.sample(n=len(fraud))`
- Combined into balanced dataset:
  - `new_data = pd.concat([normal_sample, fraud])`
- Trained models again (LR, DT, RF) and compared accuracy.

### 9) Handle Imbalance — Over-sampling (SMOTE)
- Used SMOTE to synthetically generate minority (fraud) samples:
  - `X_res, y_res = SMOTE().fit_resample(X, y)`
- Trained models again:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Compared performance and visualized results.

### 10) Model Comparison & Visualization
- Created bar charts:
  - Under-sampling vs SMOTE accuracy comparison
  - Before vs After sampling (Accuracy, Precision, Recall, F1)
- Created confusion matrices:
  - Before sampling vs After sampling

### 11) Save the Best Model
- Trained the final best model on full balanced data (SMOTE output).
- Saved model using `joblib`:
  - `joblib.dump(model, "credit_card_model.pkl")`
- Loaded model back and performed predictions.

### 12) Built a GUI (Tkinter)
- Created a simple Tkinter GUI where user inputs feature values.
- On clicking **Predict**, GUI shows:
  - ✅ Normal Transaction or 🚨 Fraudulent Transaction

---

## 📊 Metrics Used
Because the dataset is imbalanced, I focused on:
- **Precision**
- **Recall**
- **F1 Score**
- **Confusion Matrix**
(Not accuracy alone)

---

## 🧠 Key Learnings
- Imbalanced datasets can give **very high accuracy but poor fraud detection**.
- Confusion matrix clearly shows whether frauds are being missed (FN).
- Sampling techniques (Under-sampling / SMOTE) improve fraud detection performance.
- Consistency matters: same features and preprocessing must be used during training and prediction.

---

## 🛠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- imbalanced-learn (SMOTE)
- Matplotlib / Seaborn
- Tkinter (GUI)
- Joblib (Model saving)

---

## ▶️ How to Run
1. Install requirements:
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn

2. Run each cell one by one in the order and go through comments written on it.   
