"""Base forecaster tetap (tidak dilatih ulang) agar efek kalibrasi terisolasi."""
import numpy as np
from sklearn.linear_model import Ridge


def fit_predict_ridge(X, y, n_train, alpha_ridge=1.0):
    """Latih Ridge pada n_train titik pertama; prediksi untuk seluruh deret.
    Hanya data [0, n_train) yang dipakai melatih -> tidak ada kebocoran masa depan."""
    model = Ridge(alpha=alpha_ridge).fit(X[:n_train], y[:n_train])
    return model.predict(X)
