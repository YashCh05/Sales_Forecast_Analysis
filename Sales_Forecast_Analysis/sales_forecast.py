# SALES FORCAT PROJECT 


# 1. Import REquired Libraries
import pandas as pd  # pandas for data manipulation 
import numpy as np  # numpy for numerical operations 
import matplotlib.pyplot as plt  # matplotlib for data visualization 
import seaborn as sns  # seaborn for enhanced data visualization 
#-----------------------------------------------------------------
#THE PRIDICTION MODEL IS MADE WITH THE HELP OF THE AI(CHATGPT) WITH IS THE BONUS PART OF THIS PROJECT
#----------------------------------------------------------------- 
import xgboost as xgb # xgboost for machine learning 
from sklearn.model_selection import train_test_split # sklearn for model training and evaluation 
from sklearn.metrics import mean_squared_error # sklearn for model evaluation 



# 2. Load the Dataset 
# "you need to have the .CSV file in the same folder as this script"
file_path="train.csv"
data=pd.read_csv(file_path)
print("Dataset loaded successfully")
print("Shape of dataset:", data.shape)
print(data.head())


#3. Data Preprocessing & Visualization 
# Convert 'Order Date' column to datetime
data['Order Date'] = pd.to_datetime(data['Order Date'], format='%d/%m/%Y')

# Group sales by date
sales_by_date = data.groupby('Order Date')['Sales'].sum().reset_index()

#-----------------------------------------------------------------
#THIS PART IS MADE WITH THE HELP OF AI(CHATGPT)
#----------------------------------------------------------------- 

# Neon green on black style
fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('black')      # outer background
ax.set_facecolor('black')             # inner background

# Main neon green line
ax.plot(sales_by_date['Order Date'], sales_by_date['Sales'],
        color='lime', linewidth=2.5, alpha=0.9, label='Sales')

# Optional: glow effect (layer faint lines)
for i in range(5):
    ax.plot(sales_by_date['Order Date'], sales_by_date['Sales'],
            color='lime', linewidth=2.5 + i, alpha=0.05)

# Grid and spines in green
ax.grid(color='lime', linestyle='--', linewidth=0.3, alpha=0.3)
for spine in ax.spines.values():
    spine.set_edgecolor('lime')

# Axis and text colors
ax.tick_params(colors='lime')
ax.xaxis.label.set_color('lime')
ax.yaxis.label.set_color('lime')
ax.title.set_color('lime')

# Labels and title
ax.set_title('Sales Trend Over Time', fontsize=14, pad=15)
ax.set_xlabel('Date')
ax.set_ylabel('Sales')
ax.legend(facecolor='black', edgecolor='lime', labelcolor='lime')

plt.tight_layout()
plt.show()



# 4. Feature Engineering — Lag Features
def create_lagged_features(data, lag=1):
    """
    Creates lag features for time series forecasting.
    Example: lag_1, lag_2, ..., lag_n
    """
    lagged_data = data.copy()
    for i in range(1, lag + 1):
        lagged_data[f'lag_{i}'] = lagged_data['Sales'].shift(i)
    return lagged_data

lag = 5
sales_with_lags = create_lagged_features(sales_by_date, lag)
sales_with_lags = sales_with_lags.dropna()  # remove rows with NaN caused by lagging

print("\n✅ Lagged Features Created")
print(sales_with_lags.head())

# 5. Prepare Data for Training

X = sales_with_lags.drop(columns=['Order Date', 'Sales'])
y = sales_with_lags['Sales']

# Split into training & testing sets (chronologically)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

print("\nTraining Set Size:", X_train.shape)
print("Test Set Size:", X_test.shape)


# 6. Train the XGBoost Model

model_xgb = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model_xgb.fit(X_train, y_train)
print("\n✅ Model Training Completed")


# 7. Make Predictions & Evaluate

predictions_xgb = model_xgb.predict(X_test)
rmse_xgb = np.sqrt(mean_squared_error(y_test, predictions_xgb))

print(f"\n📊 Model Evaluation")
print(f"RMSE: {rmse_xgb:.2f}")

#-----------------------------------------------------------------
#THIS PART IS MADE WITH THE HELP OF AI(CHATGPT)
#----------------------------------------------------------------- 
# 8. Visualize Actual vs Predicted (Dual Neon Theme)

fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('black')
ax.set_facecolor('black')

# --- Glow effect helper ---
def glow_line(x, y, color, linewidth=2.5, alpha=0.9, glow_intensity=5):
    for i in range(glow_intensity, 0, -1):
        ax.plot(x, y, color=color, linewidth=linewidth + i, alpha=0.05)
    ax.plot(x, y, color=color, linewidth=linewidth, alpha=alpha)

# Neon Red Line (Actual)
glow_line(y_test.index, y_test.values, color='red', linewidth=2.5, glow_intensity=8)

# Neon Green Line (Predicted)
glow_line(y_test.index, predictions_xgb, color='lime', linewidth=2.5, glow_intensity=8)

# --- Custom Grid ---
# Create both horizontal and vertical grid lines in different colors
ax.xaxis.grid(True, color='red', linestyle='--', linewidth=0.3, alpha=0.3)   # vertical (x)
ax.yaxis.grid(True, color='lime', linestyle='--', linewidth=0.3, alpha=0.3)  # horizontal (y)

# --- Axis styling ---
for spine in ax.spines.values():
    spine.set_edgecolor('lime')

ax.tick_params(colors='lime')
ax.xaxis.label.set_color('lime')
ax.yaxis.label.set_color('lime')
ax.title.set_color('lime')

# --- Labels and title ---
ax.set_title('Sales Forecasting using XGBoost', fontsize=14, pad=15)
ax.set_xlabel('Time Index')
ax.set_ylabel('Sales')

# --- Legend ---
ax.legend(['Actual Sales (Red)', 'Predicted Sales (Green)'],
          facecolor='black', edgecolor='lime', labelcolor='lime')

plt.tight_layout()
plt.show()

print("\n✅ Visualization Complete - Check the plotted graph.")



