import numpy as np
import joblib
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score


class ModelTrainer:
    """Trains LR, RF, DT (shallow), and lightweight DNN."""

    def __init__(self, num_classes, num_features, n_pca=30):
        self.num_classes  = num_classes
        self.num_features = num_features
        self.n_pca        = n_pca

        # Models
        self.lr_model   = None
        self.rf_model   = None
        self.dt_model   = None   # shallow depth=6
        self.light_dnn  = None

        # RF/DT HE helpers
        self.rf_lin      = None
        self.leaf_scaler = None
        self.dt_lin      = None
        self.pca_dt      = None
        self.pca_sc_dt   = None

    # ── Traditional models ────────────────────────────────────────────────────

    def train_lr(self, X_train, y_train, X_test, y_test):
        print("  Training Logistic Regression...")
        self.lr_model = LogisticRegression(max_iter=1000,
                                            random_state=42, n_jobs=-1)
        self.lr_model.fit(X_train, y_train)
        acc = accuracy_score(y_test, self.lr_model.predict(X_test)) * 100
        print(f"  LR accuracy: {acc:.2f}%")
        return acc

    def train_rf(self, X_train, y_train, X_test, y_test):
        print("  Training Random Forest...")
        self.rf_model = RandomForestClassifier(n_estimators=100,
                                                random_state=42, n_jobs=-1)
        self.rf_model.fit(X_train, y_train)
        acc = accuracy_score(y_test, self.rf_model.predict(X_test)) * 100
        print(f"  RF accuracy: {acc:.2f}%")

        # Build leaf embedding layer for HE
        print("  Building RF leaf embedding for HE...")
        leaf_tr = self.rf_model.apply(X_train).astype(np.float32)
        leaf_te = self.rf_model.apply(X_test).astype(np.float32)
        self.leaf_scaler = MinMaxScaler()
        leaf_tr_sc = self.leaf_scaler.fit_transform(leaf_tr).astype(np.float32)
        leaf_te_sc = self.leaf_scaler.transform(leaf_te).astype(np.float32)
        self.rf_lin = LogisticRegression(max_iter=500, random_state=42)
        self.rf_lin.fit(leaf_tr_sc, y_train)
        lin_acc = accuracy_score(y_test, self.rf_lin.predict(leaf_te_sc)) * 100
        print(f"  RF linear-approx accuracy: {lin_acc:.2f}%")
        return acc

    def train_dt(self, X_train, y_train, X_test, y_test,
                 max_depth=6, n_pca_dt=50):
        print(f"  Training Decision Tree (max_depth={max_depth})...")
        self.dt_model = DecisionTreeClassifier(max_depth=max_depth,
                                                random_state=42)
        self.dt_model.fit(X_train, y_train)
        acc = accuracy_score(y_test, self.dt_model.predict(X_test)) * 100
        print(f"  DT accuracy: {acc:.2f}%")

        # Build path encoding layer for HE
        print("  Building DT path encoding for HE...")
        path_tr = self.dt_model.decision_path(X_train).toarray().astype(np.float32)
        path_te = self.dt_model.decision_path(X_test).toarray().astype(np.float32)
        n_comp  = min(n_pca_dt, self.dt_model.tree_.node_count - 1)
        self.pca_dt   = PCA(n_components=n_comp, random_state=42)
        self.pca_sc_dt = MinMaxScaler()
        path_tr_pca = self.pca_sc_dt.fit_transform(
                          self.pca_dt.fit_transform(path_tr)).astype(np.float32)
        path_te_pca = self.pca_sc_dt.transform(
                          self.pca_dt.transform(path_te)).astype(np.float32)
        self.dt_lin = LogisticRegression(max_iter=1000, random_state=42)
        self.dt_lin.fit(path_tr_pca, y_train)
        lin_acc = accuracy_score(y_test, self.dt_lin.predict(path_te_pca)) * 100
        print(f"  DT linear-approx accuracy: {lin_acc:.2f}%")
        return acc

    # ── Lightweight DNN ───────────────────────────────────────────────────────

    def train_dnn(self, X_train_pca, X_test_pca, y_train, y_test,
                  epochs=150, batch_size=256):
        print("  Training Lightweight DNN (PCA input)...")
        in_dim = X_train_pca.shape[1]

        self.light_dnn = Sequential([
            Dense(32, activation="tanh", input_shape=(in_dim,),
                  kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            BatchNormalization(),
            Dropout(0.2),
            Dense(16, activation="tanh",
                  kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
            Dense(self.num_classes, activation="softmax")
        ], name="DNN_Lightweight")

        self.light_dnn.compile(
            optimizer=Adam(1e-3, clipnorm=1.0),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        self.light_dnn.fit(
            X_train_pca, y_train,
            epochs=epochs, batch_size=batch_size,
            validation_data=(X_test_pca, y_test),
            callbacks=[
                EarlyStopping(monitor="val_accuracy", patience=8,
                              restore_best_weights=True, verbose=0),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                   patience=4, min_lr=1e-6, verbose=0),
            ],
            verbose=1
        )

        acc = accuracy_score(
            y_test,
            np.argmax(self.light_dnn.predict(X_test_pca, verbose=0), axis=1)
        ) * 100
        print(f"  DNN accuracy: {acc:.2f}%")
        return acc

    def train_all(self, X_train_sc, X_test_sc,
                  X_train_pca, X_test_pca,
                  y_train, y_test):
        print("\n Training all models...\n")
        accs = {}
        accs["LR"]  = self.train_lr(X_train_sc, y_train, X_test_sc, y_test)
        accs["RF"]  = self.train_rf(X_train_sc, y_train, X_test_sc, y_test)
        accs["DT"]  = self.train_dt(X_train_sc, y_train, X_test_sc, y_test)
        accs["DNN"] = self.train_dnn(X_train_pca, X_test_pca, y_train, y_test)
        print(f"\n All models trained!")
        for m, a in accs.items():
            print(f"   {m}: {a:.2f}%")
        return accs

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.lr_model,    f"{path}/lr.pkl")
        joblib.dump(self.rf_model,    f"{path}/rf.pkl")
        joblib.dump(self.dt_model,    f"{path}/dt.pkl")
        joblib.dump(self.rf_lin,      f"{path}/rf_lin.pkl")
        joblib.dump(self.leaf_scaler, f"{path}/leaf_scaler.pkl")
        joblib.dump(self.dt_lin,      f"{path}/dt_lin.pkl")
        joblib.dump(self.pca_dt,      f"{path}/pca_dt.pkl")
        joblib.dump(self.pca_sc_dt,   f"{path}/pca_sc_dt.pkl")
        self.light_dnn.save(f"{path}/dnn.h5")
        print(f"  Models saved to {path}/ ✅")

    @classmethod
    def load(cls, path, num_classes=10, num_features=100):
        obj = cls(num_classes, num_features)
        obj.lr_model    = joblib.load(f"{path}/lr.pkl")
        obj.rf_model    = joblib.load(f"{path}/rf.pkl")
        obj.dt_model    = joblib.load(f"{path}/dt.pkl")
        obj.rf_lin      = joblib.load(f"{path}/rf_lin.pkl")
        obj.leaf_scaler = joblib.load(f"{path}/leaf_scaler.pkl")
        obj.dt_lin      = joblib.load(f"{path}/dt_lin.pkl")
        obj.pca_dt      = joblib.load(f"{path}/pca_dt.pkl")
        obj.pca_sc_dt   = joblib.load(f"{path}/pca_sc_dt.pkl")
        obj.light_dnn   = tf.keras.models.load_model(f"{path}/dnn.h5")
        print(f"  Models loaded from {path}/ ✅")
        return obj
