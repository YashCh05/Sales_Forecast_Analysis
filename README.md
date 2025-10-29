# 💹 Sales Forecast Analysis using XGBoost 🔮

> ## **AI-powered sales forecasting project built with Python, XGBoost, and Matplotlib.**
> ⚡ *Visualization and prediction powered in collaboration with ChatGPT.*

---

## 📘 Project Overview

This project focuses on forecasting future sales using **Machine Learning (XGBoost)** based on historical time-series data. The primary goal is to help businesses understand sales trends, optimize inventory management, and improve revenue predictions with high accuracy.

**Key Features:**
* Data Cleaning & Time-Series Preprocessing
* **Feature Engineering** (Lag-based Time Series features)
* Model Training using **XGBoost Regressor**
* Model Evaluation using **Root Mean Squared Error (RMSE)**
* Futuristic **Neon-Themed Visualization** for aesthetic data presentation.

---

## 🧠 Tech Stack

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | XGBoost, Scikit-learn |
| **Environment** | Jupyter Notebook |

---

## ⚙️ Installation

To set up the project locally, run the following command to install all required dependencies:


## 🔍 Workflow

The analysis and forecasting process is executed in the `Sales_Forecast_Analysis.ipynb` notebook following these sequential steps:

1.  **Import Required Libraries:** Load all necessary Python libraries for data analysis, visualization, and machine learning.
2.  **Load the Dataset:** Read `train.csv` and inspect its structure.
3.  **Data Preprocessing & Visualization:**
    * Convert the "Order Date" column to a proper **datetime format**.
    * Group and visualize total daily sales using Matplotlib, applying a **neon green on black theme** for a futuristic visual effect.
4.  **Feature Engineering:** Create **lag-based features** (`lag_1`, `lag_2`, ... `lag_5`) to capture essential time dependencies and historical sales patterns.
5.  **Model Training:** Train the forecasting model using the **XGBoost Regressor**.
    * **Key Parameters:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=5`.
6.  **Model Evaluation:** Assess the model's accuracy using the **Root Mean Squared Error (RMSE)** metric.
7.  **Visualization:** Generate a **dual-line neon graph** comparing actual and predicted sales:
    * **🟥 Actual Sales:** Red line
    * **🟩 Predicted Sales:** Green line
    * **Custom Grid:** Vertical lines in red, horizontal lines in green, all on a black background.

---

## 📊 Model Performance

| Metric | Value (Approx.) | Note |
| :--- | :--- | :--- |
| **RMSE** | **730 – 760** | A lower RMSE indicates better predictive performance. |

The model demonstrates strong predictive capabilities, especially for medium-to-large-scale datasets.

---

## 🌈 Visualization Preview

The custom theme is designed to mimic futuristic data dashboards:

* **Theme:** Black background with glowing green gridlines.
* **Aesthetics:** Neon red and neon green sales lines for a striking visual contrast.

---

## 🤖 AI Collaboration

The initial **visualization design**, **prediction model structure**, and **enhancement suggestions** were collaboratively created with the help of **ChatGPT (OpenAI)**.

This integration highlights the benefit of **AI assistance** in elevating a data analyst’s workflow, blending technical accuracy with creative presentation.

---

## 🏁 Conclusion

This project successfully demonstrates a full machine learning pipeline for accurate sales forecasting using historical data. It serves as an excellent portfolio piece showcasing skills in:

* Accurate Sales Forecasting using **XGBoost**
* Robust **Time-Series Feature Engineering**
* **AI-assisted insights**
* Aesthetic, **neon-themed visualization**

---

## 📧 Author

| Detail | Contact |
| :--- | :--- |
| **👨‍💻 Name** | Yash Chauhan |
| **📍 Role** | Data Analyst Learner |
| **📫 Contact** | [[Add your LinkedIn or Email here](https://www.linkedin.com/in/yash-chauhan-29553b325/)] |
