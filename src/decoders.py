"""MAIN decoder: windowed GRU (external scale). (LOCAL uses a 4-tap Ridge Wiener filter in pipeline.py; Kalman retained for reference.)
Both are evaluated at every 'age since wake' k=1..W so that cold starts after SLEEP are real, not assumed."""
import numpy as np, jax, jax.numpy as jnp, optax
W = 16  # history window (bins); age >= W is treated as warm

# ---------------- Kalman filter ----------------
class Kalman:
    def fit(self, Y, V):
        X = V; n = len(X)
        self.A = np.linalg.lstsq(X[:-1], X[1:], rcond=None)[0].T
        r = X[1:] - X[:-1] @ self.A.T; self.Wn = r.T @ r / (n - 1)
        X1 = np.c_[X, np.ones(n)]
        B = np.linalg.lstsq(X1, Y, rcond=None)[0].T
        self.C, self.d = B[:, :2], B[:, 2]
        q = Y - X1 @ B.T; self.Q = q.T @ q / n + 1e-3 * np.eye(Y.shape[1])
        self.P0 = np.cov(X.T)
        # gain sequence from a cold start (covariances do not depend on data)
        P = self.P0.copy(); self.K = []; self.Sinv = []
        Qi = np.linalg.inv(self.Q)
        for j in range(W):
            Pp = self.A @ P @ self.A.T + self.Wn if j > 0 else P
            S = self.C @ Pp @ self.C.T + self.Q
            # Woodbury for S^{-1}
            M = np.linalg.inv(np.linalg.inv(Pp) + self.C.T @ Qi @ self.C)
            Si = Qi - Qi @ self.C @ M @ self.C.T @ Qi
            K = Pp @ self.C.T @ Si
            P = (np.eye(2) - K @ self.C) @ Pp
            self.K.append(K); self.Sinv.append(Si)
        return self
    def run_ages(self, Y):
        """returns vhat[T, W, 2] and nis[T, W]: output at t of a filter cold-started k bins ago (k=1..W)."""
        T, n = Y.shape; Yc = Y - self.d
        vh = np.zeros((T, W, 2)); nis = np.zeros((T, W))
        for k in range(1, W + 1):
            x = np.zeros((T, 2))
            for j in range(k):                      # j-th update uses bin t-k+1+j
                yj = np.roll(Yc, k - 1 - j, axis=0)
                if j > 0: x = x @ self.A.T
                nu = yj - x @ self.C.T
                if j == k - 1:
                    nis[:, k - 1] = np.einsum('ti,ij,tj->t', nu, self.Sinv[j], nu) / n
                x = x + nu @ self.K[j].T
            vh[:, k - 1] = x
            vh[:k - 1, k - 1] = vh[:k - 1, max(k - 2, 0)] if k > 1 else vh[:0, 0]
        return vh, nis

# ---------------- GRU ----------------
def init_gru(key, nin, nh):
    k = jax.random.split(key, 4); s = 1 / np.sqrt(nh)
    return dict(Wi=jax.random.uniform(k[0], (nin, 3 * nh), minval=-s, maxval=s),
                Wh=jax.random.uniform(k[1], (nh, 3 * nh), minval=-s, maxval=s),
                b=jnp.zeros(3 * nh), Wo=jax.random.uniform(k[2], (nh, 2), minval=-s, maxval=s), bo=jnp.zeros(2))

def gru_fwd(p, x):  # x [B, W, nin]
    nh = p['Wh'].shape[0]
    def step(h, xt):
        gi = xt @ p['Wi'] + p['b']; gh = h @ p['Wh']
        r = jax.nn.sigmoid(gi[:, :nh] + gh[:, :nh]); z = jax.nn.sigmoid(gi[:, nh:2*nh] + gh[:, nh:2*nh])
        n = jnp.tanh(gi[:, 2*nh:] + r * gh[:, 2*nh:]); h = (1 - z) * n + z * h
        return h, None
    h, _ = jax.lax.scan(step, jnp.zeros((x.shape[0], nh)), jnp.swapaxes(x, 0, 1))
    return h @ p['Wo'] + p['bo']

def windows(Z, valid=None):
    """Z [T, n] -> X [T, W, n+1] with mask channel; rows before W bins of history are zero-padded."""
    T, n = Z.shape
    Zp = np.concatenate([np.zeros((W - 1, n), Z.dtype), Z])
    idx = np.arange(T)[:, None] + np.arange(W)[None]
    X = Zp[idx]; m = np.ones((T, W, 1), Z.dtype); 
    for t in range(min(W - 1, T)): m[t, :W - 1 - t] = 0
    return np.concatenate([X, m], -1)

def apply_age(X, k):
    """keep only the most recent k bins of each window (cold start k bins ago)."""
    X = X.copy(); X[:, :W - k, :] = 0; return X

class GRUDecoder:
    def __init__(self, nh=96, seed=0): self.nh, self.seed = nh, seed
    def fit(self, Z, V, Zval=None, Vval=None, epochs=60, bs=128, lr=3e-3, verbose=False):
        self.vs = V.std(0); Vn = V / self.vs
        X = windows(Z).astype(np.float32); key = jax.random.PRNGKey(self.seed)
        p = init_gru(key, X.shape[-1], self.nh)
        sched = optax.cosine_decay_schedule(lr, epochs * (len(X) // bs))
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-2)); st = opt.init(p)
        def loss(p, x, y, key):
            x = x * jax.random.bernoulli(key, 0.8, x.shape[:1] + (1,) + x.shape[2:]) / 0.8  # channel dropout
            x = x.at[..., -1].set(jnp.where(x[..., -1] > 0, 1.0, 0.0))
            return jnp.mean((gru_fwd(p, x) - y) ** 2)
        @jax.jit
        def upd(p, st, x, y, key):
            l, g = jax.value_and_grad(loss)(p, x, y, key); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st, l
        rng = np.random.default_rng(self.seed)
        for ep in range(epochs):
            perm = rng.permutation(len(X))
            for i in range(0, len(perm) - bs + 1, bs):
                b = perm[i:i + bs]; xb = X[b].copy()
                ages = np.where(rng.random(bs) < 0.5, W, rng.integers(1, W + 1, bs))   # cold-start augmentation
                for a in np.unique(ages):
                    if a < W: xb[ages == a, :W - a, :] = 0
                key, sk = jax.random.split(key)
                p, st, l = upd(p, st, jnp.asarray(xb), jnp.asarray(Vn[b], dtype=jnp.float32), sk)
            if verbose and Zval is not None and ep % 10 == 9:
                pr = self.predict_p(p, windows(Zval).astype(np.float32)); print(ep, float(l), r2(Vval, pr * self.vs))
        self.p = p; return self
    def predict_p(self, p, X):
        f = jax.jit(gru_fwd); return np.concatenate([np.asarray(f(p, jnp.asarray(X[i:i + 2048]))) for i in range(0, len(X), 2048)])
    def run_ages(self, Z):
        X = windows(Z).astype(np.float32)
        return np.stack([self.predict_p(self.p, apply_age(X, k)) * self.vs for k in range(1, W + 1)], 1)

def r2(V, P):
    return 1 - ((V - P) ** 2).sum() / ((V - V.mean(0)) ** 2).sum()
