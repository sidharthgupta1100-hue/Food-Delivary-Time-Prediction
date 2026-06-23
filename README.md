# 🍔 Food Delivery Time Prediction

A machine learning project that predicts how long a food delivery will take (in minutes), based on real-world factors like traffic, weather, delivery person details, and more.

---

## 📁 Project Structure

```
food-delivery-prediction/
│
├── food_delivery.ipynb       # Main notebook (full pipeline)
├── datasets/
│   ├── train.csv             # Labeled training data
│   └── test.csv              # Unlabeled test data (for prediction)
└── README.md
```

---

## 🎯 Problem Statement

Given a set of features about a delivery — like road traffic, weather, the delivery person's age and ratings, vehicle condition, and whether there's a festival — predict the delivery time in minutes.

---

## 🔄 Pipeline Overview

```
Load Data → Clean & Engineer Features → Encode → Handle Outliers → Feature Selection → Scale → Train → Predict
```

---

## 📊 Dataset

| File | Description |
|---|---|
| `train.csv` | Contains features + target (`Time_taken(min)`) |
| `test.csv` | Contains features only — used for final prediction |

**Key features used for training:**

| Feature | Description |
|---|---|
| `Road_traffic_density` | Traffic level (Low / Medium / High / Jam) |
| `Delivery_person_Ratings` | Rating of the delivery person (0–5) |
| `Delivery_person_Age` | Age of the delivery person (18–50) |
| `multiple_deliveries` | Number of simultaneous deliveries (0–3) |
| `Vehicle_condition` | Condition of vehicle (0–3) |
| `Festival_Yes` | Whether it's a festival day (0 or 1) |
| `Weatherconditions_Fog` | Fog weather flag (0 or 1) |
| `Weatherconditions_Sunny` | Sunny weather flag (0 or 1) |

---

## 🛠️ Tech Stack

- **Python 3**
- **pandas** — data loading and manipulation
- **numpy** — numerical operations
- **matplotlib / seaborn** — visualization
- **scikit-learn** — preprocessing, feature selection, models
- **XGBoost** — gradient boosting regressor
- **CatBoost** — gradient boosting with categorical support

---

## ⚙️ How It Works

### 1. Data Cleaning
- Converted numeric columns stored as strings
- Extracted minute from datetime columns; engineered `margen_time` (order-to-pickup gap)
- Stripped prefixes from `Weatherconditions` (e.g. `"conditions Sunny"` → `"Sunny"`)
- Replaced GPS zeros with `NaN` (invalid coordinates)
- Filled missing values using mean (numeric) and mode (categorical)

### 2. Feature Engineering
- Extracted target column from `"(min) 30"` format → integer
- Dropped ID and raw datetime columns after feature extraction
- Rounded `Delivery_person_Age` to nearest integer

### 3. Encoding
- **Label Encoding** — `Road_traffic_density` (has an order: Low < Medium < High < Jam)
- **One-Hot Encoding** — `Weatherconditions`, `City`, `Type_of_vehicle`, `Festival`

### 4. Outlier Handling
- Applied **IQR-based capping** to `Delivery_person_Ratings`, `Delivery_person_Age`, and `multiple_deliveries`
- Outliers are capped at boundaries (not removed) to preserve data size

### 5. Feature Selection
- Used **ExtraTreesRegressor** to rank feature importance
- Selected the **top 8 most impactful features** for final training

### 6. Scaling
- Applied **StandardScaler** — fit on train, transform on both train and test (no data leakage)

### 7. Model
- Final model: **Random Forest Regressor** (`n_estimators=300`, `max_depth=10`)
- Trained on the full `train.csv` dataset
- Predictions made on `test.csv`

> **Note:** A model comparison loop (10 models including XGBoost, CatBoost, SVR, KNN, AdaBoost, etc.) is included in the notebook but commented out. It was used when a single file with train/test split was available. Since `test.csv` has no labels, evaluation metrics cannot be computed on it.

---

## 🤖 Models Available (for comparison)

| Model | Variable |
|---|---|
| Linear Regression | `model_1` |
| Decision Tree | `model_2` |
| Random Forest ✅ | `model_3` |
| KNN | `model_4` |
| SVR | `model_5` |
| XGBoost | `model_6` |
| AdaBoost | `model_7` |
| Gradient Boosting | `model_8` |
| Bagging | `model_9` |
| CatBoost | `model_10` |

---

## 🖥️ Interactive Prediction

At the end of the notebook, you can enter your own inputs and get a live prediction. The inputs are validated in a loop — it won't accept out-of-range values.

**Inputs you'll be asked for:**

| Input | Range |
|---|---|
| Road Traffic Density | Low / Medium / High / Jam |
| Delivery Person Rating | 0.0 – 5.0 |
| Delivery Person Age | 18 – 50 |
| Multiple Deliveries | 0 – 3 |
| Vehicle Condition | 0 – 3 |
| Festival | Yes / No |
| Weather | Fog / Sunny / Cloudy / Stormy / Sandstorms / Windy |

**Output:**
```
Predicted Delivery Time: 28.54 minutes
```

---

## 🚀 How to Run

1. Clone or download the repo
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost catboost
   ```
3. Place `train.csv` and `test.csv` in your datasets folder and update the file paths in Cell 4
4. Run all cells top to bottom in Jupyter Notebook
5. Enter your inputs when prompted at the end

---

## 📝 Notes

- The train/test split cells are commented out because we use a **separate test file** instead of splitting `train.csv`
- GridSearchCV is included but commented out — it works but is slow; uncomment if you want hyperparameter tuning
- All preprocessing steps are applied to **both** `df1` and `df2` using a shared `data` list to keep them consistent
