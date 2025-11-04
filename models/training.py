import duckdb
import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# Connect to an in-memory database (or use a file for persistence

# Create a table from the Parquet file
# conn.execute("""
#     CREATE TABLE mutations AS
#     SELECT * FROM '../resources/mutations.parquet'
# """)

# Query the table
df = pl.read_parquet('../../Immonary/DAT-immonary/Business/ressources/mutations.parquet')

df = df.filter(pl.col('code_postal').is_not_null())
df = df.filter(pl.col('year').is_not_null())
df = df.filter(pl.col('surface').is_not_null())
df = df.filter(pl.col('type_local').is_not_null())
df = df.filter(pl.col('nombre_pieces').is_not_null())



le = LabelEncoder()


encoded = le.fit_transform(df["type_local"])

# Add back to DataFrame as a new column
df = df.with_columns(pl.Series("type_local_encoded", encoded))

df = pl.dataframe.DataFrame(df)

X = df['code_postal', 'year', 'surface', 'type_local_encoded', 'nombre_pieces']
y = df['prix_m2']

#
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(mutual_info_regression(X, y))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

residuals = y_test - y_pred
# plt.figure(figsize=(10, 10))
# plt.scatter(y_pred, residuals, alpha=0.5, color='r', edgecolors='b')
# plt.xlabel('Predicted Sale Price', color='blue')
# plt.ylabel('Residuals', color='blue')
# plt.title('Residual Plot', color='red')
# plt.axhline(y=0, color='b', linestyle='-.')
# plt.show()

# plt.figure(figsize=(10, 6))                             #Ploting Actual vs Predicted Sales Price
# plt.scatter(y_test, y_pred, alpha=0.5, color='r', edgecolors='b')
# plt.xlabel('Actual Sale Price', color='blue')
# plt.ylabel('Predicted Sale Price', color='blue')
# plt.title('Actual vs Predicted Sale Price', color='red')
# plt.plot([y.min(), y.max()], [y.min(), y.max()], 'b-.')
# plt.show()