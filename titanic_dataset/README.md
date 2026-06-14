# 🚢 Titanic Survival Prediction using Machine Learning

## 📖 Project Overview

This project uses the Titanic dataset to predict whether a passenger survived or not using a **Logistic Regression** machine learning model.

### 🎯 Features

* 📂 Data Loading
* 🧹 Data Cleaning
* 🔄 Handling Missing Values
* 🔤 Encoding Categorical Data
* 🔍 Feature Selection using Correlation
* 🤖 Model Training using Logistic Regression
* 📈 Model Evaluation
* 💾 Saving Model as `.pkl` File

---

## 🛠️ Technologies Used

* 🐍 Python
* 📊 Pandas
* 🤖 Scikit-learn
* 💾 Joblib

---

## 📁 Dataset

Dataset Used: **Titanic-Dataset.csv**

### Dataset Attributes

* PassengerId
* Pclass
* Name
* Sex
* Age
* SibSp
* Parch
* Ticket
* Fare
* Cabin
* Embarked
* Survived (Target Variable)

---

## ⚙️ Installation

Install the required libraries:

```bash
pip install pandas scikit-learn joblib
```

---

## 🔄 Project Workflow

### 1️⃣ Load Dataset

```python
df = pd.read_csv('Titanic-Dataset.csv')
```

### 2️⃣ Data Cleaning

```python
df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))
df = df.fillna(df.mode().iloc[0])
```

### 3️⃣ Encode Categorical Features

```python
for c in df.select_dtypes('object'):
    df[c] = LabelEncoder().fit_transform(df[c])
```

### 4️⃣ Feature Selection

```python
corr = df.corr()['Survived'].abs()
features = corr[corr > 0.1].index.drop('Survived')
```

### 5️⃣ Train-Test Split

```python
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
```

### 6️⃣ Train Model

```python
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
```

### 7️⃣ Evaluate Model

```python
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
```

### 8️⃣ Save Model

```python
joblib.dump(model, 'titanic_model.pkl')
```

✅ Output:

```text
titanic_model.pkl file created successfully!
```

---

## 🚀 Running the Project

1. Place `Titanic-Dataset.csv` in the project directory.
2. Run the Python script:

```bash
python titanic_prediction.py
```

3. View the accuracy score.
4. The trained model will be saved as:

```text
titanic_model.pkl
```

---

## 📂 Project Structure

```text
Titanic-Survival-Prediction/
│
├── Titanic-Dataset.csv
├── titanic_prediction.py
├── titanic_model.pkl
└── README.md
```

---

## 📈 Sample Output

```text
Original Data Loaded: (891, 12)

After Cleaning: (891, 12)

Selected Features:
['Pclass', 'Sex', 'Fare']

Model Accuracy: 81.56%

titanic_model.pkl file created successfully!
```

---

## 🔮 Future Improvements

* 🌲 Random Forest Classifier
* ⚙️ Hyperparameter Tuning
* 🧠 Feature Engineering
* 🌐 Flask/Streamlit Deployment
* 📊 Interactive Dashboard

---
