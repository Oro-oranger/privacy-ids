import numpy as np
import time
from collections import Counter


class PrivacyPreservingIDS:
    """
    Privacy-Preserving Intrusion Detection System.
    Uses Paillier HE for encrypted inference across LR, RF, DT, DNN.

    Usage:
        ids = PrivacyPreservingIDS(preprocessor, model_trainer, he)
        ids.predict(flow_record, use_encryption=True)
        ids.predict_batch(X_samples)
        PrivacyPreservingIDS.load("models/")
    """

    SEVERITY = {
        "Normal": ("ALLOW",    "✅"),
        "DDOS":   ("CRITICAL", "🚨"),
        "DOS":    ("CRITICAL", "🚨"),
        "BOTNET": ("HIGH",     "⚠️ "),
        "BFA":    ("HIGH",     "⚠️ "),
        "Probe":  ("MEDIUM",   "⚡"),
        "WEB":    ("MEDIUM",   "⚡"),
        "U2R":    ("HIGH",     "⚠️ "),
    }

    def __init__(self, preprocessor, model_trainer, he=None):
        self.prep    = preprocessor
        self.trainer = model_trainer
        self.he      = he  # PaillierHE instance (optional)

        # Extract DNN layers for HE inference
        self._dnn_layers = []
        if model_trainer.light_dnn is not None:
            self._dnn_layers = [
                (np.clip(l.get_weights()[0], -1., 1.),
                 np.clip(l.get_weights()[1], -1., 1.))
                for l in model_trainer.light_dnn.layers
                if len(l.get_weights()) == 2
                and len(l.get_weights()[0].shape) == 2
            ]

    # ── Plain inference ──────────────────────────────────────────────────────

    def _plain_lr(self, x):
        return int(self.trainer.lr_model.predict(x.reshape(1, -1))[0])

    def _plain_rf(self, x):
        return int(self.trainer.rf_model.predict(x.reshape(1, -1))[0])

    def _plain_dt(self, x):
        return int(self.trainer.dt_model.predict(x.reshape(1, -1))[0])

    def _plain_dnn(self, x):
        import tensorflow as tf
        xp = self.prep.transform_pca(x)
        return int(np.argmax(
            self.trainer.light_dnn.predict(xp.reshape(1, -1), verbose=0)[0]))

    # ── Paillier encrypted inference ─────────────────────────────────────────

    def _enc_lr(self, enc_x):
        W = self.trainer.lr_model.coef_.astype(float)
        b = self.trainer.lr_model.intercept_.astype(float)
        enc_out = self.he.he_linear_layer(enc_x, W.T, b)
        scores  = self.he.dequantise(self.he.decrypt_vector(enc_out), n_scales=2)
        return int(np.argmax(scores))

    def _enc_rf(self, x_scaled):
        leaf   = self.trainer.leaf_scaler.transform(
                     self.trainer.rf_model.apply(x_scaled.reshape(1,-1))
                 )[0].astype(np.float32)
        enc_lf = self.he.encrypt_vector(leaf)
        W = self.trainer.rf_lin.coef_.astype(float)
        b = self.trainer.rf_lin.intercept_.astype(float)
        enc_out = self.he.he_linear_layer(enc_lf, W.T, b)
        scores  = self.he.dequantise(self.he.decrypt_vector(enc_out), n_scales=2)
        return int(np.argmax(scores))

    def _enc_dt(self, x_scaled):
        path = self.trainer.dt_model.decision_path(
                   x_scaled.reshape(1,-1)).toarray()[0].astype(np.float32)
        path = self.trainer.pca_sc_dt.transform(
                   self.trainer.pca_dt.transform(path.reshape(1,-1))
               )[0].astype(np.float32)
        enc_p   = self.he.encrypt_vector(path)
        W = self.trainer.dt_lin.coef_.astype(float)
        b = self.trainer.dt_lin.intercept_.astype(float)
        enc_out = self.he.he_linear_layer(enc_p, W.T, b)
        scores  = self.he.dequantise(self.he.decrypt_vector(enc_out), n_scales=2)
        return int(np.argmax(scores))

    def _enc_dnn(self, x_scaled):
        xp    = self.prep.transform_pca(x_scaled)
        enc_x = self.he.encrypt_vector(xp)
        x = enc_x
        for i, (W, b) in enumerate(self._dnn_layers):
            enc_out = self.he.he_linear_layer(x, W, b)
            dec     = self.he.dequantise(self.he.decrypt_vector(enc_out), n_scales=2)
            if i < len(self._dnn_layers) - 1:
                x = self.he.encrypt_vector(np.tanh(np.clip(dec, -5, 5)))
            else:
                e = np.exp(dec - np.max(dec))
                return int(np.argmax(e / e.sum()))

    # ── Core predict ─────────────────────────────────────────────────────────

    def predict(self, flow_record, use_encryption=True, verbose=True):
        """
        Classify a single network flow record.

        Parameters
        ----------
        flow_record    : raw feature vector (list or numpy array)
        use_encryption : run under Paillier HE if True
        verbose        : print alert box

        Returns
        -------
        dict: label, severity, predictions, confidence, encrypted, time_ms
        """
        t0 = time.time()

        # Preprocess
        x_scaled = self.prep.transform_single(np.array(flow_record))

        # Encrypt
        enc_x = (self.he.encrypt_vector(x_scaled)
                 if use_encryption and self.he else None)

        # All 4 models
        if use_encryption and enc_x is not None:
            preds = {
                "LR" : self._enc_lr(enc_x),
                "RF" : self._enc_rf(x_scaled),
                "DT" : self._enc_dt(x_scaled),
                "DNN": self._enc_dnn(x_scaled),
            }
        else:
            preds = {
                "LR" : self._plain_lr(x_scaled),
                "RF" : self._plain_rf(x_scaled),
                "DT" : self._plain_dt(x_scaled),
                "DNN": self._plain_dnn(x_scaled),
            }

        # Majority vote
        votes      = list(preds.values())
        winner_idx = Counter(votes).most_common(1)[0][0]
        confidence = Counter(votes).most_common(1)[0][1] / len(votes)
        label      = self.prep.decode_label(winner_idx)
        severity, icon = self.SEVERITY.get(label, ("UNKNOWN", "?"))
        elapsed    = time.time() - t0

        if verbose:
            self._print_alert(label, severity, icon,
                              confidence, use_encryption,
                              elapsed, preds, winner_idx)

        return {
            "label"      : label,
            "severity"   : severity,
            "class_idx"  : winner_idx,
            "predictions": {m: self.prep.decode_label(p) for m, p in preds.items()},
            "confidence" : round(confidence * 100, 1),
            "encrypted"  : use_encryption,
            "time_ms"    : round(elapsed * 1000, 1),
        }

    def predict_batch(self, X_samples, use_encryption=False, verbose=True):
        """Classify multiple flow records. Returns list of result dicts."""
        results = []
        counts  = {}
        print(f"\n  IDS Batch — {len(X_samples)} samples "
              f"(encrypted={use_encryption})\n")
        t0 = time.time()

        for i, row in enumerate(X_samples):
            r = self.predict(row, use_encryption=use_encryption, verbose=False)
            results.append(r)
            counts[r["label"]] = counts.get(r["label"], 0) + 1
            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(X_samples)}]  {time.time()-t0:.1f}s")

        total = time.time() - t0
        if verbose:
            print(f"\n  {'='*44}")
            print(f"  Processed : {len(X_samples)} samples in {total:.2f}s")
            print(f"  Avg       : {total/len(X_samples)*1000:.1f} ms/sample")
            print(f"  {'='*44}")
            print(f"  Traffic breakdown:")
            for label, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                pct  = cnt / len(X_samples) * 100
                bar  = "#" * int(pct / 4)
                sev  = self.SEVERITY.get(label, ("?",))[0]
                icon = self.SEVERITY.get(label, ("?","?"))[1]
                print(f"    {icon} {label:<12} {cnt:>5} ({pct:>5.1f}%)  "
                      f"[{sev}]  {bar}")

        return results

    # ── Alert printer ─────────────────────────────────────────────────────────

    def _print_alert(self, label, severity, icon,
                     confidence, encrypted, elapsed, preds, winner_idx):
        print(f"\n  +------ IDS DETECTION RESULT ------+")
        print(f"  |  {icon}  Decision   : {label:<18} |")
        print(f"  |     Severity   : {severity:<18} |")
        print(f"  |     Confidence : {confidence*100:<15.1f} %  |")
        print(f"  |     Encrypted  : {str(encrypted):<18} |")
        print(f"  |     Time       : {elapsed*1000:<14.1f} ms  |")
        print(f"  +----------------------------------+")
        print(f"  Model votes:")
        for m, p in preds.items():
            lbl = self.prep.decode_label(p)
            tag = " <--" if p == winner_idx else ""
            print(f"    {m:<5}: {lbl}{tag}")

    # ── Save / Load ───────────────────────────────────────────────────────────

    def save(self, path):
        self.prep.save(path)
        self.trainer.save(path)
        print(f"\n  IDS saved to {path}/ ✅")

    @classmethod
    def load(cls, path, use_encryption=True):
        from .preprocessing import Preprocessor
        from .models import ModelTrainer
        from .encryption import PaillierHE

        prep    = Preprocessor.load(path)
        trainer = ModelTrainer.load(path,
                                     num_classes=prep.num_classes,
                                     num_features=prep.num_features or 100)
        he = PaillierHE() if use_encryption else None
        ids = cls(prep, trainer, he)
        print(f"\n  IDS loaded from {path}/ ✅")
        return ids
