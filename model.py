import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

data = pd.read_csv('dataset.csv')

X = data[['war_level', 'oil_price', 'market_drop', 'inflation', 'company_loss']]
y = data['gdp_impact']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor()
model.fit(X_train, y_train)

joblib.dump(model, 'war_model.pkl')

predictions = model.predict(X_test)
print('MSE:', mean_squared_error(y_test, predictions))
