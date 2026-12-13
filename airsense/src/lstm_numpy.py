"""Pure-NumPy Sequence LSTM Regressor with analytical BPTT, Adam optimizer, and Huber loss.

Used for 7-day multivariate AQI sequence forecasting without external TensorFlow DLL dependencies.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class SequenceLSTMRegressor:
    """Single-layer LSTM + linear output head trained via analytical BPTT & Adam."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 48,
        lr: float = 3e-3,
        epochs: int = 35,
        batch_size: int = 256,
        patience: int = 6,
        huber_delta: float = 0.6,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.huber_delta = huber_delta
        self.weight_decay = weight_decay
        self.seed = seed

        rng = np.random.default_rng(seed)
        concat_dim = input_dim + hidden_dim
        limit = np.sqrt(6.0 / (concat_dim + hidden_dim))
        self.W = rng.uniform(-limit, limit, size=(concat_dim, 4 * hidden_dim)).astype(np.float64)
        self.b = np.zeros(4 * hidden_dim, dtype=np.float64)
        # Initialize forget gate bias to +1.0 (Jozefowicz et al.)
        self.b[hidden_dim : 2 * hidden_dim] = 1.0

        out_lim = np.sqrt(6.0 / (hidden_dim + 1))
        self.W_out = rng.uniform(-out_lim, out_lim, size=(hidden_dim, 1)).astype(np.float64)
        self.b_out = np.zeros(1, dtype=np.float64)

        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.history_: List[Dict[str, float]] = []

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
        bsz, seq_len, _ = X.shape
        H = self.hidden_dim

        h_prev = np.zeros((bsz, H), dtype=np.float64)
        c_prev = np.zeros((bsz, H), dtype=np.float64)
        caches = []

        for t in range(seq_len):
            z = np.concatenate([X[:, t, :], h_prev], axis=1)
            gates = z @ self.W + self.b
            i = _sigmoid(gates[:, :H])
            f = _sigmoid(gates[:, H : 2 * H])
            g = np.tanh(gates[:, 2 * H : 3 * H])
            o = _sigmoid(gates[:, 3 * H :])

            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c

            caches.append((z, i, f, g, o, c_prev, tanh_c))
            h_prev = h
            c_prev = c

        y_hat = (h_prev @ self.W_out + self.b_out).reshape(-1)
        return y_hat, {"caches": caches, "h_last": h_prev}

    def _backward(
        self,
        X: np.ndarray,
        y_norm: np.ndarray,
        y_hat: np.ndarray,
        state: Dict[str, object],
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        bsz, seq_len, _ = X.shape
        H = self.hidden_dim
        caches = state["caches"]  # type: ignore[assignment]
        h_last = state["h_last"]  # type: ignore[assignment]

        err = y_hat - y_norm
        abs_err = np.abs(err)
        delta = self.huber_delta
        loss_vec = np.where(abs_err <= delta, 0.5 * err ** 2, delta * (abs_err - 0.5 * delta))
        loss = float(np.mean(loss_vec))

        dy = np.where(abs_err <= delta, err, delta * np.sign(err)) / bsz
        dy = dy.reshape(-1, 1)

        dW_out = h_last.T @ dy + self.weight_decay * self.W_out  # type: ignore[operator]
        db_out = np.sum(dy, axis=0)
        dh_next = dy @ self.W_out.T
        dc_next = np.zeros((bsz, H), dtype=np.float64)

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)

        for t in reversed(range(seq_len)):
            z, i, f, g, o, c_prev, tanh_c = caches[t]  # type: ignore[index]
            do = dh_next * tanh_c
            dc = dc_next + dh_next * o * (1.0 - tanh_c ** 2)

            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc_prev = dc * f

            di_pre = di * i * (1.0 - i)
            df_pre = df * f * (1.0 - f)
            dg_pre = dg * (1.0 - g ** 2)
            do_pre = do * o * (1.0 - o)

            dgates = np.concatenate([di_pre, df_pre, dg_pre, do_pre], axis=1)
            dW += z.T @ dgates
            db += np.sum(dgates, axis=0)

            dz = dgates @ self.W.T
            dh_next = dz[:, self.input_dim :]
            dc_next = dc_prev

        dW += self.weight_decay * self.W
        grads = {"W": dW, "b": db, "W_out": dW_out, "b_out": db_out}
        for k, v in grads.items():
            grads[k] = np.clip(v, -5.0, 5.0)
        return loss, grads

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "SequenceLSTMRegressor":
        """Train LSTM with mini-batch Adam and early stopping on validation MAE."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64)
        self.y_mean = float(np.mean(y_tr))
        self.y_std = max(float(np.std(y_tr)), 1.0)
        y_tr_norm = (y_tr - self.y_mean) / self.y_std

        params = ["W", "b", "W_out", "b_out"]
        m = {p: np.zeros_like(getattr(self, p)) for p in params}
        v = {p: np.zeros_like(getattr(self, p)) for p in params}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_val_mae = float("inf")
        best_weights = {p: getattr(self, p).copy() for p in params}
        no_improve = 0
        rng = np.random.default_rng(self.seed)

        for epoch in range(self.epochs):
            perm = rng.permutation(len(X_tr))
            epoch_losses = []
            for start in range(0, len(X_tr), self.batch_size):
                idx = perm[start : start + self.batch_size]
                y_hat, state = self._forward(X_tr[idx])
                loss, grads = self._backward(X_tr[idx], y_tr_norm[idx], y_hat, state)
                epoch_losses.append(loss)

                step += 1
                for p in params:
                    g = grads[p]
                    m[p] = beta1 * m[p] + (1.0 - beta1) * g
                    v[p] = beta2 * v[p] + (1.0 - beta2) * (g ** 2)
                    m_hat = m[p] / (1.0 - beta1 ** step)
                    v_hat = v[p] / (1.0 - beta2 ** step)
                    setattr(self, p, getattr(self, p) - self.lr * m_hat / (np.sqrt(v_hat) + eps))

            tr_loss = float(np.mean(epoch_losses))
            rec: Dict[str, float] = {"epoch": float(epoch + 1), "train_loss": round(tr_loss, 4)}
            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_mae = float(np.mean(np.abs(np.asarray(y_val) - val_preds)))
                rec["val_mae"] = round(val_mae, 2)
                if val_mae < best_val_mae - 0.05:
                    best_val_mae = val_mae
                    best_weights = {p: getattr(self, p).copy() for p in params}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        self.history_.append(rec)
                        break
            self.history_.append(rec)

        if X_val is not None:
            for p, w in best_weights.items():
                setattr(self, p, w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict unscaled AQI values for input sequence batch (N, seq_len, input_dim)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_hat_norm, _ = self._forward(X_arr)
        return np.clip(y_hat_norm * self.y_std + self.y_mean, 0.0, 750.0)
