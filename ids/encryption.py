import numpy as np
import phe as paillier


class PaillierHE:
    """Paillier Homomorphic Encryption wrapper."""

    SCALE = 1_000  # quantisation scale (3 decimal places)

    def __init__(self, n_length=2048):
        print(f"  Generating Paillier key pair ({n_length}-bit)...")
        self.pub_key, self.priv_key = paillier.generate_paillier_keypair(
            n_length=n_length
        )
        print("  Key pair ready ✅")

    @classmethod
    def from_keys(cls, pub_key, priv_key):
        """Load from existing keys (skip keygen)."""
        obj = cls.__new__(cls)
        obj.pub_key  = pub_key
        obj.priv_key = priv_key
        return obj

    # ── Quantisation ─────────────────────────────────────────────────────────

    def quantise(self, x):
        return np.round(x * self.SCALE).astype(int)

    def dequantise(self, x, n_scales=1):
        return x / (self.SCALE ** n_scales)

    # ── Encryption ───────────────────────────────────────────────────────────

    def encrypt_vector(self, vec):
        """Encrypt a 1D float array → list of Paillier ciphertexts."""
        q = self.quantise(np.array(vec, dtype=np.float64))
        return [self.pub_key.encrypt(int(v)) for v in q]

    def decrypt_vector(self, enc_vec):
        """Decrypt a list of ciphertexts → numpy float array."""
        return np.array([self.priv_key.decrypt(v) for v in enc_vec],
                        dtype=np.float64)

    # ── HE Linear Layer ──────────────────────────────────────────────────────

    def enc_dot_plain(self, enc_vec, plain_weights):
        """
        Encrypted dot product: enc_vec · plain_weights
        Uses Paillier additive HE:
          result = Σ enc_vec[i] * plain_w[i]
        """
        q_w = self.quantise(plain_weights)
        result = enc_vec[0] * int(q_w[0])
        for i in range(1, len(enc_vec)):
            result = result + enc_vec[i] * int(q_w[i])
        return result

    def he_linear_layer(self, enc_x, W, b):
        """
        Full linear layer under Paillier encryption.
        W shape : (in_features, out_features)
        Returns : list of encrypted output neurons
        """
        out = []
        for j in range(W.shape[1]):
            dot  = self.enc_dot_plain(enc_x, W[:, j])
            bias = self.pub_key.encrypt(int(self.quantise(b[j])))
            out.append(dot + bias)
        return out
