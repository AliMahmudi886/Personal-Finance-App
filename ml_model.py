import os
from contextlib import closing
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from textblob import TextBlob

from models import create_connection, expense_history

CLUSTER_EXPENSE_LIMIT = 500


def fetch_expense_data(user_id, *, recent_limit=None):
    with closing(create_connection()) as conn:
        rows = list(
            expense_history(
                conn, user_id, include_description=True, recent_limit=recent_limit
            )
        )
    df = pd.DataFrame(rows, columns=["date", "amount", "description"])

    # Replace None with empty string in 'description' column
    df["description"] = df["description"].fillna("")

    # Ensure 'description' column is of type string
    df["description"] = df["description"].astype(str)

    return df


class InvalidExpenseHistory(ValueError):
    pass


def monthly_expenses(user_id):
    data = fetch_expense_data(user_id)[["date", "amount"]]
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    integer_ledger = not data.empty and isinstance(data["amount"].iloc[0], Decimal)
    if not integer_ledger:
        data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    valid = data["date"].notna() & np.isfinite(data["amount"].astype(float))
    if not valid.all():
        raise InvalidExpenseHistory
    data = data.set_index("date")
    if data.empty:
        return data
    monthly = data.resample("ME").sum()
    if integer_ledger:
        monthly["amount"] = monthly["amount"].astype(float)
    if not np.isfinite(monthly["amount"]).all():
        raise InvalidExpenseHistory
    return monthly


def detect_anomalies(user_id):
    data = monthly_expenses(user_id)

    if data.shape[0] < 2:
        return pd.DataFrame()

    model = IsolationForest(contamination=0.1, random_state=42)
    data["anomaly"] = model.fit_predict(data[["amount"]])
    anomalies = data[data["anomaly"] == -1].drop(columns=["anomaly"])

    return anomalies


def _train_autoencoder(data):
    from tensorflow.keras import Input, Model
    from tensorflow.keras.layers import Dense

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    input_dim = scaled_data.shape[1]
    encoding_dim = max(1, input_dim // 2)

    input_layer = Input(shape=(input_dim,))
    encoder = Dense(encoding_dim, activation="tanh")(input_layer)
    decoder = Dense(input_dim, activation="linear")(encoder)
    autoencoder = Model(inputs=input_layer, outputs=decoder)
    autoencoder.compile(optimizer="adam", loss="mean_squared_error")
    autoencoder.fit(
        scaled_data, scaled_data, epochs=50, batch_size=8, shuffle=True, verbose=0
    )

    return autoencoder, scaler


def detect_anomalies_autoencoder(user_id):
    data = monthly_expenses(user_id)
    if data.shape[0] < 2:
        return None

    ledger = Path(os.environ.get("FINANCE_DB_PATH", "personal_finance.db")).resolve()
    history = tuple(zip(data.index, data["amount"], strict=True))
    data["anomaly"] = _autoencoder_flags(ledger, user_id, history)
    return data[data["anomaly"]]


@lru_cache(maxsize=16)
def _autoencoder_flags(ledger, user_id, history):
    # The ledger and owner scope the cache key. Discard the model after producing flags.
    months, amounts = zip(*history, strict=True)
    data = pd.DataFrame({"amount": amounts}, index=months)
    model, scaler = _train_autoencoder(data)
    scaled_data = scaler.transform(data)
    predictions = model.predict(scaled_data, verbose=0)
    mse = np.mean(np.power(scaled_data - predictions, 2), axis=1)
    return tuple(mse > np.percentile(mse, 95))


def cluster_expenses(user_id, method="kmeans", n_clusters=3):
    if method not in {"kmeans", "hierarchical", "dbscan"} or not 2 <= n_clusters <= 20:
        raise ValueError("Invalid clustering settings.")
    data = fetch_expense_data(user_id, recent_limit=CLUSTER_EXPENSE_LIMIT)
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    tfidf = TfidfVectorizer(stop_words="english", max_features=1000)
    analyzer = tfidf.build_analyzer()
    meaningful = (
        data["description"]
        .map(lambda description: bool(analyzer(description)))
        .astype(bool)
    )
    data = data.loc[meaningful & np.isfinite(data["amount"])].copy()
    minimum_rows = 2 if method == "dbscan" else n_clusters
    if len(data) < minimum_rows:
        return None
    tfidf_matrix = tfidf.fit_transform(data["description"])

    # Topic Modeling
    lda = LatentDirichletAllocation(n_components=n_clusters, random_state=42)
    lda_matrix = lda.fit_transform(tfidf_matrix)

    # Sentiment Analysis
    data["sentiment"] = data["description"].apply(
        lambda x: TextBlob(x).sentiment.polarity
    )

    # Combine features
    combined_features = np.hstack(
        (data[["amount"]].values, lda_matrix, data[["sentiment"]].values.reshape(-1, 1))
    )

    # Clustering
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, random_state=42)
    elif method == "hierarchical":
        model = AgglomerativeClustering(n_clusters=n_clusters)
    elif method == "dbscan":
        model = DBSCAN(eps=0.5, min_samples=2)
    else:
        raise ValueError(f"Unknown method: {method}")

    data["cluster"] = model.fit_predict(combined_features)

    return data
