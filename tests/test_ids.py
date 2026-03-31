"""Basic unit tests for the IDS pipeline."""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def test_paillier_encrypt_decrypt():
    from ids.encryption import PaillierHE
    he  = PaillierHE(n_length=512)   # small key for speed in tests
    vec = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    enc = he.encrypt_vector(vec)
    dec = he.dequantise(he.decrypt_vector(enc))
    assert len(dec) == 3
    assert np.allclose(dec, vec, atol=0.01)


def test_paillier_dot_product():
    from ids.encryption import PaillierHE
    he  = PaillierHE(n_length=512)
    vec = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    w   = np.array([1.0, 0.0, 0.5], dtype=np.float32)
    enc = he.encrypt_vector(vec)
    enc_dot = he.enc_dot_plain(enc, w)
    result  = he.dequantise(he.priv_key.decrypt(enc_dot), n_scales=2)
    expected = float(np.dot(vec, w))
    assert abs(result - expected) < 0.05


def test_preprocessor_transform():
    from ids.preprocessing import Preprocessor
    prep = Preprocessor()
    # Fit a dummy scaler manually
    from sklearn.preprocessing import MinMaxScaler
    prep.scaler = MinMaxScaler()
    prep.scaler.fit(np.random.rand(100, 5))
    x = np.random.rand(5).astype(np.float32)
    out = prep.transform_single(x)
    assert out.shape == (5,)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_majority_vote():
    from collections import Counter
    votes = [0, 0, 1, 2]
    winner = Counter(votes).most_common(1)[0][0]
    assert winner == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
