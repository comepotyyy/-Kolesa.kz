import pandas as pd
import numpy as np

df_raw = pd.read_csv("kolesa.csv")
df = df_raw.copy()

df.head()
df.info()

from sklearn.ensemble import GradientBoostingRegressor

gbr = GradientBoostingRegressor(random_state=42)
gbr.fit(X_train, y_train)
gbr_preds = gbr.predict(X_test)

print("=== Gradient Boosting ===")
print("MAE:", round(mean_absolute_error(y_test, gbr_preds)))
print("R²:", round(r2_score(y_test, gbr_preds), 3))

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("=== Random Forest ===")
print("MAE:", round(mean_absolute_error(y_test, rf_preds)))
print("R²:", round(r2_score(y_test, rf_preds), 3))





from sklearn.metrics import mean_absolute_error, r2_score

def evaluate_model(model, X_train, y_train, X_test, y_test):
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    print("TRAIN:")
    print(" MAE:", round(mean_absolute_error(y_train, pred_train)))
    print(" R² :", round(r2_score(y_train, pred_train), 3))

    print("\nTEST:")
    print(" MAE:", round(mean_absolute_error(y_test, pred_test)))
    print(" R² :", round(r2_score(y_test, pred_test), 3))

print("=== Random Forest ===")
evaluate_model(rf, X_train, y_train, X_test, y_test)

print("\n=== Gradient Boosting ===")
evaluate_model(gbr, X_train, y_train, X_test, y_test)





from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import numpy as np

def plot_learning_curve(model, X, y, title):
    train_sizes, train_scores, test_scores = learning_curve(
        model,
        X, y,
        cv=5,
        scoring='r2',
        train_sizes=np.linspace(0.2, 1.0, 8),
        shuffle=True,
        random_state=42
    )

    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, marker="o", label="Train R²")
    plt.plot(train_sizes, test_mean, marker="o", label="Validation R²")
    plt.title(title)
    plt.xlabel("Размер обучающей выборки")
    plt.ylabel("R²")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# строим кривые для базовых моделей
plot_learning_curve(rf, X, y, "Learning Curve — Random Forest (base)")
plot_learning_curve(gbr, X, y, "Learning Curve — Gradient Boosting (base)")





from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor

param_grid = {
    "n_estimators": [200, 300, 400],
    "learning_rate": [0.05, 0.1],
    "max_depth": [2, 3],
    "subsample": [0.8, 1.0]
}

gbr_base = GradientBoostingRegressor(random_state=42)

grid = GridSearchCV(
    gbr_base,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("Лучшие параметры:", grid.best_params_)
print("Лучший R² на CV:", round(grid.best_score_, 3))





from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def evaluate_regression(model, X_train, y_train, X_test, y_test, name="Model"):
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    # TRAIN
    mae_train = mean_absolute_error(y_train, pred_train)
    mse_train = mean_squared_error(y_train, pred_train)
    rmse_train = np.sqrt(mse_train)    
    r2_train = r2_score(y_train, pred_train)

    # TEST
    mae_test = mean_absolute_error(y_test, pred_test)
    mse_test = mean_squared_error(y_test, pred_test)
    rmse_test = np.sqrt(mse_test)     
    r2_test = r2_score(y_test, pred_test)

    print(f"\n=== {name} ===")
    print("TRAIN:")
    print(f" MAE:  {mae_train:,.0f}")
    print(f" RMSE: {rmse_train:,.0f}")
    print(f" R²:   {r2_train:.3f}")

    print("\nTEST:")
    print(f" MAE:  {mae_test:,.0f}")
    print(f" RMSE: {rmse_test:,.0f}")
    print(f" R²:   {r2_test:.3f}")
    print("-"*40)





