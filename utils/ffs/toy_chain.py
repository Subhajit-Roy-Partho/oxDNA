"""Lattice toy with an exact FFS solution, used to validate ffs_core.

State (x, y): x = 0..L is the reaction coordinate on a double-well profile, y in {0, 1} a hidden variable that raises the
barrier by ``coupling`` when y = 1 and flips on a time scale set by ``p_y``. One step: with probability 1 - p_y attempt
x -> x +- 1 (Metropolis, reflecting walls), with probability p_y attempt y -> 1 - y (Metropolis). The chain is reversible with
pi(x, y) ~ exp(-U(x, y)) and every quantity below is obtained by linear algebra:

* exact_ffs(): flux of first forward crossings of L0 after the last visit to A (per step of the A-labelled trajectory),
  stage probabilities with the crossing-configuration distribution carried from stage to stage, and the rate;
* exact_committor(): p_B on an interface.

Stop conditions (names used by ffs_core): 'A' (x <= xA), 'L0'..'Ln' (x >= level), 'NL0' (x < level of L0, only used by the
wrong-rule negative control)."""
import math
import time

import numpy as np

from ffs_core import Engine, RunResult


class ToyChain(Engine):
    def __init__(self, L=30, barrier=6.0, coupling=2.0, p_y=0.1, xA=8, levels=(11, 13, 15, 17, 20), width=3.0, shift=3.0):
        self.L = L
        self.p_y = p_y
        self.xA = xA
        self.levels = list(levels)
        xs = np.arange(L + 1)
        mid = L / 2.0
        u = barrier * (1.0 - ((xs - mid) / (mid - 5.0)) ** 2) ** 2
        c = coupling * np.exp(-((xs - mid - shift) / width) ** 2)
        self.U = np.stack([u, u + c], axis=1)  # U[x, y]
        self._build()
        self.conds = {"A": lambda x: x <= xA, "NL0": lambda x: x < self.levels[0]}
        for i, lv in enumerate(self.levels):
            self.conds["L%d" % i] = (lambda lv: (lambda x: x >= lv))(lv)

    # ---- exact transition matrix ----
    def idx(self, x, y):
        return 2 * x + y

    def _build(self):
        L, U, p_y = self.L, self.U, self.p_y
        n = 2 * (L + 1)
        T = np.zeros((n, n))
        # per-state step probabilities (used by the simulator too)
        self.p_up = np.zeros((L + 1, 2))
        self.p_dn = np.zeros((L + 1, 2))
        self.p_flip = np.zeros((L + 1, 2))
        for x in range(L + 1):
            for y in range(2):
                s = self.idx(x, y)
                if x < L:
                    a = min(1.0, math.exp(-(U[x + 1, y] - U[x, y])))
                    self.p_up[x, y] = (1 - p_y) * 0.5 * a
                    T[s, self.idx(x + 1, y)] += self.p_up[x, y]
                if x > 0:
                    a = min(1.0, math.exp(-(U[x - 1, y] - U[x, y])))
                    self.p_dn[x, y] = (1 - p_y) * 0.5 * a
                    T[s, self.idx(x - 1, y)] += self.p_dn[x, y]
                a = min(1.0, math.exp(-(U[x, 1 - y] - U[x, y])))
                self.p_flip[x, y] = p_y * a
                T[s, self.idx(x, 1 - y)] += self.p_flip[x, y]
                T[s, s] += 1.0 - T[s].sum()
        self.T = T
        w = np.exp(-U.reshape(-1))
        self.pi = w / w.sum()
        # detailed balance check
        D = self.pi[:, None] * T
        assert np.allclose(D, D.T, atol=1e-12)

    # ---- Engine interface ----
    def run(self, state, stops, seed, max_steps, refresh_velocities=True, tag=""):
        t0 = time.time()
        rng = np.random.default_rng(seed)
        x, y = int(state[0]), int(state[1])
        preds = [(n, self.conds[n]) for n in stops]
        p_up, p_dn, p_flip = self.p_up, self.p_dn, self.p_flip
        L = self.L
        steps = 0
        CH = 4096
        while steps < max_steps:
            r = rng.random(min(CH, max_steps - steps))
            for u in r:
                steps += 1
                pu = p_up[x, y]
                pd = p_dn[x, y]
                pf = p_flip[x, y]
                if u < pu:
                    x += 1
                elif u < pu + pd:
                    x -= 1
                elif u < pu + pd + pf:
                    y = 1 - y
                for n, f in preds:
                    if f(x):
                        return RunResult(n, steps, [x, y], time.time() - t0)
        return RunResult(None, steps, [x, y], time.time() - t0)

    def persist(self, state, key):
        return [int(state[0]), int(state[1])]

    # ---- exact solution ----
    def _absorb(self, start_xy_dist, absorbing_sets):
        """start_xy_dist: dict state index -> weight. absorbing_sets: list of boolean arrays over states. Returns
        (prob_absorbed_in_each_set_per_start_state matrix [n_start, n_states] as dict of arrays, expected times)."""
        n = self.T.shape[0]
        absorbing = np.zeros(n, bool)
        for m in absorbing_sets:
            absorbing |= m
        tr = np.nonzero(~absorbing)[0]
        ab = np.nonzero(absorbing)[0]
        Q = self.T[np.ix_(tr, tr)]
        R = self.T[np.ix_(tr, ab)]
        Nm = np.linalg.inv(np.eye(len(tr)) - Q)
        Hm = Nm @ R  # prob. from transient state to absorbing state
        tau = Nm @ np.ones(len(tr))
        H = np.zeros((n, n))
        H[np.ix_(tr, ab)] = Hm
        H[ab, ab] = 1.0
        t = np.zeros(n)
        t[tr] = tau
        return H, t

    def _mask(self, fn):
        m = np.zeros(self.T.shape[0], bool)
        for x in range(self.L + 1):
            if fn(x):
                m[self.idx(x, 0)] = m[self.idx(x, 1)] = True
        return m

    def exact_ffs(self):
        L0 = self.levels[0]
        mA = self._mask(self.conds["A"])
        mL = [self._mask(self.conds["L%d" % i]) for i in range(len(self.levels))]
        n = self.T.shape[0]
        # The simulated walker (ffs_core.run_flux_walker) runs cycles: forward leg A -> L0, back leg L0 -> A or B. After a
        # B hit it is rewound to the A configuration that started the cycle (time up to the B hit counts). The start
        # distribution mu of the cycles is the stationary distribution of that rewinding chain on y.
        mB = mL[-1]
        HF, tF = self._absorb(None, [mL[0]])
        HB, tB = self._absorb(None, [mA, mB])
        sA = [self.idx(self.xA, y) for y in range(2)]
        s0 = [self.idx(L0, y) for y in range(2)]
        sB = np.nonzero(mB)[0]
        F = np.array([[HF[sA[a], s0[b]] for b in range(2)] for a in range(2)])        # y_start -> y_cross
        Ba = np.array([[HB[s0[a], sA[b]] for b in range(2)] for a in range(2)])       # y_cross -> y at A hit
        Bb = np.array([sum(HB[s0[a], j] for j in sB) for a in range(2)])               # y_cross -> B hit
        M = F @ Ba + np.diag(F @ Bb)
        w, v = np.linalg.eig(M.T)
        k = int(np.argmin(abs(w - 1)))
        mu = np.real(v[:, k])
        mu = mu / mu.sum()
        nu0 = mu @ F
        E = float(sum(mu[a] * tF[sA[a]] for a in range(2)) + sum(nu0[a] * tB[s0[a]] for a in range(2)))
        flux = 1.0 / E
        # stages
        Ps = []
        nus = [nu0]
        for i in range(len(self.levels) - 1):
            Hs, _ = self._absorb(None, [mL[i + 1], mA])
            li = self.levels[i]
            si = [self.idx(li, y) for y in range(2)]
            nxt = self.levels[i + 1]
            sn = [self.idx(nxt, y) for y in range(2)]
            nu = nus[-1]
            reach = np.array([[Hs[si[a], sn[b]] for b in range(2)] for a in range(2)])
            got = nu @ reach
            P = float(got.sum())
            Ps.append(P)
            nus.append(got / got.sum())
        return {"flux": flux, "P": Ps, "rate": flux * float(np.prod(Ps)), "nu": [v.tolist() for v in nus]}

    def exact_restart_ffs(self, x_start, y_start=0):
        """The restart scheme of examples/OXPY_FFS: flux = 1 / mean first-passage time to L0 from one start state (restarted
        after every crossing), stage probabilities carried from that first-arrival distribution, failure = A."""
        mA = self._mask(self.conds["A"])
        mL = [self._mask(self.conds["L%d" % i]) for i in range(len(self.levels))]
        HF, tF = self._absorb(None, [mL[0]])
        s = self.idx(x_start, y_start)
        nu = np.array([HF[s, self.idx(self.levels[0], b)] for b in range(2)])
        flux = 1.0 / float(tF[s])
        Ps = []
        for i in range(len(self.levels) - 1):
            H, _ = self._absorb(None, [mL[i + 1], mA])
            got = nu @ np.array([[H[self.idx(self.levels[i], a), self.idx(self.levels[i + 1], b)] for b in range(2)]
                                 for a in range(2)])
            Ps.append(float(got.sum()))
            nu = got / got.sum()
        return {"flux": flux, "P": Ps, "rate": flux * float(np.prod(Ps))}

    def k_qsd(self):
        """Physical rate of leaving the A well: 1 - (leading eigenvalue of the chain with the final state absorbing).
        Independent of the FFS construction; ``exact_ffs()['rate']`` must agree with it to the order of the B-return time."""
        mB = self._mask(self.conds["L%d" % (len(self.levels) - 1)])
        tr = np.nonzero(~mB)[0]
        Q = self.T[np.ix_(tr, tr)]
        return float(1.0 - max(np.linalg.eigvals(Q).real))

    def exact_committor(self, i):
        """p_B (reach the last level before A) for the states (L_i, y), y = 0, 1."""
        mA = self._mask(self.conds["A"])
        mB = self._mask(self.conds["L%d" % (len(self.levels) - 1)])
        H, _ = self._absorb(None, [mB, mA])
        li = self.levels[i]
        out = []
        for y in range(2):
            s = self.idx(li, y)
            out.append(float(H[s][mB].sum()))
        return out
