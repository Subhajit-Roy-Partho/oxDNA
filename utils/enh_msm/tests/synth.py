"""Small synthetic generators for the MSM tests (stand-ins for the shared DIAG toy B8 and chain
generators: same ingredients, no dependency on them)."""
import numpy as np


def sample_chain(t, n_traj, length, rng, start=None):
    """Discrete Markov chains.  start: int, array of starts, or None (stationary-ish uniform)."""
    t = np.asarray(t)
    n = len(t)
    cum = np.cumsum(t, axis=1)
    cum[:, -1] = 1.0
    if start is None:
        x = rng.integers(0, n, n_traj)
    else:
        x = np.broadcast_to(np.asarray(start), (n_traj,)).copy()
    out = np.empty((n_traj, length), dtype=np.int64)
    out[:, 0] = x
    u = rng.random((n_traj, length - 1))
    for k in range(1, length):
        x = (u[:, k - 1][:, None] > cum[x]).sum(axis=1)
        out[:, k] = x
    return [out[i] for i in range(n_traj)]


def metastable_t():
    """Reversible 5-state chain: two 2-state wells {0,1} and {3,4} joined through state 2."""
    t = np.array([
        [0.90, 0.08, 0.02, 0.00, 0.00],
        [0.08, 0.89, 0.03, 0.00, 0.00],
        [0.05, 0.08, 0.74, 0.08, 0.05],
        [0.00, 0.00, 0.03, 0.88, 0.09],
        [0.00, 0.00, 0.02, 0.10, 0.88]])
    return t / t.sum(axis=1, keepdims=True)


def stationary(t):
    w, v = np.linalg.eig(t.T)
    p = np.real(v[:, np.argmin(np.abs(w - 1))])
    return p / p.sum()


def reversibilise(t):
    """Closest reversible chain with the same support: symmetrise the flux of t."""
    p = stationary(t)
    f = p[:, None] * t
    f = 0.5 * (f + f.T)
    return f / f.sum(axis=1, keepdims=True)


def hidden_cycle_observed(n_traj, length, rng, p_stay=0.5):
    """Non-Markovian two-state chain: a hidden 4-cycle A1->A2->B1->B2->A1 (stays with prob p_stay,
    otherwise advances) observed only as A (A1, A2) / B (B1, B2).  The observed dwell times are not
    geometric: at a short lag the two-state description is not Markov."""
    t = np.zeros((4, 4))
    for i in range(4):
        t[i, i] = p_stay
        t[i, (i + 1) % 4] = 1 - p_stay
    hidden = sample_chain(t, n_traj, length, rng)
    return [(h // 2).astype(np.int64) for h in hidden]


# ---- 1-D asymmetric double well, overdamped Langevin (Euler-Maruyama), analytic equilibrium
BARRIER = 3.0


def potential(x):
    return BARRIER * (x * x - 1.0) ** 2 + 0.5 * x   # left well deeper (x ~ -1) than right (x ~ +1)


def grad(x):
    return 4.0 * BARRIER * x * (x * x - 1.0) + 0.5


def langevin(x0, n_steps, rng, dt=0.002, kt=1.0, stride=5):
    """Return frames every ``stride`` steps (n_steps // stride + 1, 1)."""
    x = float(np.asarray(x0).ravel()[0])
    out = [x]
    s = np.sqrt(2 * kt * dt)
    noise = rng.normal(size=n_steps) * s
    for k in range(n_steps):
        x = x - grad(x) * dt + noise[k]
        if (k + 1) % stride == 0:
            out.append(x)
    return np.array(out)[:, None]


def equilibrium_left_fraction(kt=1.0):
    xs = np.linspace(-3, 3, 60001)
    w = np.exp(-potential(xs) / kt)
    return float(w[xs < 0].sum() / w.sum())
