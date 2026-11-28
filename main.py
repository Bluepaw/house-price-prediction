import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
rng = np.random.default_rng(42)
X = rng.integers(40, 200, size=(100, 1))
y = 50000 + 2000 * X[:, 0] + rng.normal(0, 20000, 100)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
model = LinearRegression().fit(X_train, y_train)
print("MAE:", mean_absolute_error(y_test, model.predict(X_test)))
# TODO: compare against a mean-price baseline.
