import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA


class Preprocessor:
    """Handles all data preprocessing for the IDS pipeline."""

    DROP_COLS = ['flow id', 'src ip', 'dst ip',
                 'timestamp', 'src port', 'dst port']

    def __init__(self):
        self.scaler  = MinMaxScaler()
        self.le      = LabelEncoder()
        self.pca_dnn = None   # PCA for DNN input compression
        self.pca_sc  = None   # scaler after PCA
        self.pca_dt  = None   # PCA for DT path compression
        self.pca_sc_dt = None
        self.num_classes  = None
        self.num_features = None
        self.fitted = False

    def load_and_clean(self, csv_path):
        """Load CSV, drop junk columns, fix infinities."""
        print(f"  Loading {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"  Shape: {df.shape}")

        # Drop irrelevant columns
        drop = [c for c in df.columns
                if df[c].nunique() <= 1
                or c.lower() in self.DROP_COLS]
        if drop:
            df.drop(columns=drop, inplace=True)
            print(f"  Dropped {len(drop)} columns")

        # Fix infinities and NaNs
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(df.median(numeric_only=True), inplace=True)

        return df

    def fit_transform(self, df, test_size=0.2, n_pca=30):
        """
        Full fit: encode labels, scale, split, build PCA.
        Returns X_train, X_test, y_train, y_test (all scaled).
        """
        label_col = df.columns[-1]

        # Encode labels
        y = self.le.fit_transform(df[label_col]).astype(np.int32)
        X = df.drop(columns=[label_col]).values.astype(np.float32)
        self.num_classes  = len(self.le.classes_)
        self.num_features = X.shape[1]

        print(f"  Classes ({self.num_classes}): {list(self.le.classes_)}")
        print(f"  Features: {self.num_features}")

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Scale
        X_train_sc = self.scaler.fit_transform(X_train).astype(np.float32)
        X_test_sc  = self.scaler.transform(X_test).astype(np.float32)

        # PCA for DNN
        self.pca_dnn = PCA(n_components=n_pca, random_state=42)
        self.pca_sc  = MinMaxScaler()
        X_train_pca  = self.pca_sc.fit_transform(
                           self.pca_dnn.fit_transform(X_train_sc))
        X_test_pca   = self.pca_sc.transform(
                           self.pca_dnn.transform(X_test_sc))

        var = self.pca_dnn.explained_variance_ratio_.sum() * 100
        print(f"  PCA: {self.num_features} → {n_pca} components "
              f"({var:.1f}% variance)")

        self.fitted = True
        return (X_train_sc, X_test_sc,
                X_train_pca, X_test_pca,
                y_train, y_test)

    def transform_single(self, raw_record):
        """Preprocess a single raw flow record."""
        x = np.array(raw_record, dtype=np.float32).reshape(1, -1)
        return self.scaler.transform(x)[0]

    def transform_pca(self, x_scaled):
        """Apply PCA compression (for DNN input)."""
        xp = self.pca_dnn.transform(x_scaled.reshape(1, -1))
        return self.pca_sc.transform(xp)[0].astype(np.float32)

    def decode_label(self, class_idx):
        return str(self.le.inverse_transform([class_idx])[0])

    def save(self, path):
        import joblib, os
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.scaler,    f"{path}/scaler.pkl")
        joblib.dump(self.le,        f"{path}/label_encoder.pkl")
        joblib.dump(self.pca_dnn,   f"{path}/pca_dnn.pkl")
        joblib.dump(self.pca_sc,    f"{path}/pca_sc.pkl")
        print(f"  Preprocessor saved to {path}/ ✅")

    @classmethod
    def load(cls, path):
        import joblib
        obj = cls()
        obj.scaler  = joblib.load(f"{path}/scaler.pkl")
        obj.le      = joblib.load(f"{path}/label_encoder.pkl")
        obj.pca_dnn = joblib.load(f"{path}/pca_dnn.pkl")
        obj.pca_sc  = joblib.load(f"{path}/pca_sc.pkl")
        obj.num_classes  = len(obj.le.classes_)
        obj.fitted  = True
        print(f"  Preprocessor loaded from {path}/ ✅")
        return obj
