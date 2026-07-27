# 🏠 Predictive Insight Engine — House Price Prediction

**Supervised Learning: Regression Techniques, Gradient Descent & Model Diagnostics**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project simulates the role of a **Junior Data Scientist at a real estate analytics firm**,
tasked with building a predictive system that estimates **house prices** from structural and
locational features. The goal is not just to build a model, but to **rigorously compare regression
techniques**, implement **gradient descent optimizers from scratch**, and **diagnose bias–variance
trade-offs** to justify which model is genuinely the best fit — not just the one with the highest R².

**Objective:** Design, implement, evaluate, and compare multiple supervised learning models to
predict house prices, and explain *why* certain models outperform others.

---

## 📂 Repository Structure

```
predictive-insight-engine/
│
├── Predictive_Insight_Engine.ipynb   # Main notebook — full implementation & analysis
├── RealEstate_HousePrice_Dataset_4200.csv   # Dataset (4,200 records)
├── README.md                          # Project documentation (this file)
├── screenshots/                       # Output screenshots (plots, tables)
└── requirements.txt                   # Python dependencies
```

---

## 📊 Dataset Description

| Property | Details |
|---|---|
| **Records** | 4,200 houses |
| **Missing values** | None |
| **Duplicates** | None |
| **Target variable** | `house_price_inr` |

**Features used:**

| Feature | Description |
|---|---|
| `area_sqft` | Built-up area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `location_score` | Locality desirability score (1–10) |
| `age_years` | Age of the property in years |
| `distance_city_km` | Distance from city center (km) |
| `lot_size_sqft` | Total lot/plot size |
| `has_garage` | Garage available (0/1) |
| `has_pool` | Pool available (0/1) |
| `renovation_years_ago` | Years since last renovation |

---

## 🧪 Methodology

The notebook is organized into clearly labelled, independently runnable sections:

| Part | Task | Key Techniques |
|---|---|---|
| **B** | Dataset understanding & preparation | EDA, correlation heatmap, feature–target scatter plots, 80/20 train-test split |
| **C** | Simple Linear Regression | `area_sqft → price`, regression line, slope/intercept interpretation |
| **D** | Model evaluation metrics | MSE, MAE, RMSE, R², Adjusted R² with interpretation |
| **E** | Multiple Linear Regression | All 10 features, coefficient analysis, performance comparison |
| **F** | Polynomial Regression | Degree 1/2/3 comparison, overfitting/underfitting diagnosis |
| **G** | Gradient Descent (from scratch) | Batch GD, Stochastic GD, Mini-Batch GD — convergence & runtime comparison |
| **H** | Bias–Variance diagnostics | Train vs. test error gaps, learning curves across models |

Residual analysis (residuals-vs-fitted, histogram, Q-Q plot) is used throughout to validate
linear regression assumptions (linearity, homoscedasticity, normality of errors).

---

## 📈 Key Results

### Model performance (on held-out test set)

| Model | RMSE (INR) | R² | Adjusted R² |
|---|---:|---:|---:|
| Simple Linear Regression (`area_sqft` only) | ₹81.8 L | 0.5625 | 0.5620 |
| **Multiple Linear Regression (all features)** | **₹35.5 L** | **0.9178** | **0.9168** |
| Polynomial Regression (degree 2) | ₹81.8 L | 0.5627 | 0.5616 |
| Polynomial Regression (degree 3) | ₹81.8 L | 0.5629 | 0.5613 |

> 🏆 **Multiple Linear Regression is the best-performing model**, explaining ~92% of price
> variance — nearly double the R² of the single-feature model — because it leverages
> `location_score`, `distance_city_km`, and `age_years` alongside area, all of which carry
> independent predictive signal that a single-feature model cannot capture.

### Gradient Descent comparison (standardized features)

| Method | Final Train Loss | Training Time (s) | Epochs |
|---|---:|---:|---:|
| Batch GD | 0.0753 | 0.020 | 200 |
| Stochastic GD | 0.0821 | 0.351 | 20 |
| Mini-Batch GD | 0.0780 | 0.040 | 50 |

All three optimizers converge to weights nearly identical to scikit-learn's closed-form solution
(max deviation < 0.02), validating the from-scratch implementations. **Batch GD** gives the smoothest
convergence, **SGD** is noisiest but updates fastest per step, and **Mini-Batch GD** offers the best
practical trade-off between stability and speed.

### Bias–Variance diagnosis

| Model | Train RMSE | Test RMSE | Diagnosis |
|---|---:|---:|---|
| Simple Linear Regression | ₹81.0 L | ₹81.8 L | High bias (underfitting) |
| **Multiple Linear Regression** | **₹34.0 L** | **₹35.5 L** | **Best bias–variance balance** |
| Polynomial Regression (deg 2 & 3) | ~₹81.0 L | ~₹81.8 L | Still underfitting — single feature is the bottleneck, not model flexibility |

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Data handling:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Modeling:** scikit-learn (`LinearRegression`, `PolynomialFeatures`, `StandardScaler`, `learning_curve`)
- **Custom implementation:** Batch / Stochastic / Mini-Batch Gradient Descent built from scratch with NumPy

---

## ⚙️ How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/predictive-insight-engine.git
   cd predictive-insight-engine
   ```

2. **Create a virtual environment (optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the notebook**
   ```bash
   jupyter notebook Predictive_Insight_Engine.ipynb
   ```

5. Run all cells top to bottom — the notebook reads `RealEstate_HousePrice_Dataset_4200.csv`
   directly from the repository root.

---

## 📋 requirements.txt

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
jupyter
```

---

## 🎥 Demo Video

📺 A walkthrough video explaining the implementation and results is available here:
**[Add your Google Drive / YouTube unlisted link here]**

---

## ✅ Project Checklist

- [x] Dataset understanding & preprocessing
- [x] Simple Linear Regression + assumption validation
- [x] Evaluation metrics (MSE, MAE, RMSE, R², Adjusted R²)
- [x] Multiple Linear Regression
- [x] Polynomial Regression (degree 2 & 3)
- [x] Gradient Descent implemented from scratch (Batch / SGD / Mini-Batch)
- [x] Bias–variance analysis & learning curves
- [x] Clean, reproducible, fully-executed notebook

---

## 👤 Author

**[Your Name]**
Junior Data Scientist (Project Submission)
📧 [your.email@example.com] | 🔗 [LinkedIn](https://linkedin.com/in/your-profile)

---

## 📄 License

This project is released under the [MIT License](LICENSE) — free to use for educational purposes.
