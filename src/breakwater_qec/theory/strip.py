"""Exact decoding of a merge seam's report tracks with hidden seam data faults.

The model (PACER Recovery Theory Secs. 1, 3, 8 and its seam-fault extension): m report tracks of a newly
opened merge, each with an unknown orientation bit s_j. Each round every track reports r_jt = s_j(t) xor F_jt
with independent flips F_jt ~ Bernoulli(q_jt). Between rounds a hidden seam data fault on the edge between
neighbouring tracks j, j+1 (probability p_t per edge per round) flips both orientations: it changes nothing
the parity of the s_j, but it cannot be seen locally while reports are near random. The logical bit is the
parity of the orientations, up to a known offset.

`StripModel.filter` runs the exact forward algorithm over all 2^m orientation states (the transfer matrix is
a transverse-field Ising operator: pair flips X_j X_{j+1} and diagonal report likelihoods), batched over
shots, so it gives the exact posterior of the parity after every round. From it:

- `fixed_risk(n)`: the optimal risk of closing after n rounds, E[min posterior], estimated by Monte Carlo
  over shots with no decoder error (each shot contributes its exact conditional risk);
- `blind_fixed_risk(n)`: the risk of the seam-blind decoder that treats tracks as independent (the Theorem 1
  product); it fails when seam faults occur near the half-evidence time;
- `stopping`: the first-crossing rule that stops once the posterior parity risk is at most eps (Theorem 7,
  Corollary 8), with its stopping-time distribution and achieved error.

Cost is O(shots * m * 2^m) per round; m up to about 16 is practical. For wide seams (m ~ 25) the same
transfer matrix maps to free fermions (cost ~ m^3 per round); that implementation is not included here, and
this exact enumeration is its reference.

Seam fault rates may vary over time (a burst's data errors decay with it): pass `p` as an array over rounds.
"""

from __future__ import annotations

import numpy as np


class StripModel:
    """A merge seam's report tracks with hidden seam data faults, decoded exactly.

    Parameters
    ----------
    q : array_like
        Report flip probabilities, shape (m, n_max), or (n_max,) shared by all tracks (then give `m`).
    p : float or array_like, optional
        Seam fault probability per neighbouring track pair per round: a scalar or one value per round
        (default 0).
    m : int, optional
        Number of tracks when `q` is shared; at most 20.

    Raises
    ------
    ValueError
        If m > 20, `m` is missing for a shared `q`, or `p` does not cover every round.
    """

    def __init__(self, q, p=0.0, m: int | None = None):
        qa = np.asarray(q, float)
        if qa.ndim == 1:
            if m is None:
                raise ValueError("give m when q is shared by all tracks")
            qa = np.broadcast_to(qa, (m, len(qa))).copy()
        self.q: np.ndarray = np.clip(qa, 1e-15, 0.5)
        self.m: int = int(self.q.shape[0])
        self.n_max: int = int(self.q.shape[1])
        if self.m > 20:
            raise ValueError(
                "exact enumeration over 2^m states: m <= 20 (use the free-fermion form for wider seams)"
            )
        pa = np.asarray(p, float)
        self.p: np.ndarray = np.full(self.n_max, float(pa)) if pa.ndim == 0 else pa
        if len(self.p) < self.n_max:
            raise ValueError("p must cover every round")
        idx = np.arange(2**self.m)
        self._bits = ((idx[:, None] >> np.arange(self.m)) & 1).astype(np.int8)  # (2^m, m)
        self._odd = self._bits.sum(1) % 2 == 1

    # --- sampling ----------------------------------------------------------------------------------------

    def sample(self, shots: int, n: int, rng: np.random.Generator):
        """Sample reports from the model.

        Parameters
        ----------
        shots, n : int
            Shots and rounds.
        rng : numpy.random.Generator

        Returns
        -------
        tuple of numpy.ndarray
            Reports r, shape (shots, m, n), and the true parity of the orientations, shape (shots,).
        """
        m = self.m
        s = rng.integers(0, 2, (shots, m), dtype=np.int8)
        par = s.sum(1) % 2
        r = np.empty((shots, m, n), np.int8)
        for t in range(n):
            if t > 0 and self.p[t] > 0:
                e = rng.random((shots, m - 1)) < self.p[t]
                if e.any():
                    tog = np.zeros((shots, m), np.int8)
                    tog[:, :-1] ^= e
                    tog[:, 1:] ^= e
                    s ^= tog
            f = (rng.random((shots, m)) < self.q[:, t][None, :]).astype(np.int8)
            r[:, :, t] = s ^ f
        return r, par.astype(np.int8)

    # --- exact filtering ---------------------------------------------------------------------------------

    def _emission(self, r_t: np.ndarray, t: int) -> np.ndarray:
        """(shots, 2^m) likelihood of round t's reports for every orientation state."""
        q = self.q[:, t]
        c = np.log(q) - np.log1p(-q)  # log-likelihood cost of a mismatch, per track
        rc = r_t.astype(float) * c[None, :]  # (shots, m)
        # sum_j c_j (r_j xor b_j) = r.c + b.c - 2 (r*c).b
        return -(rc.sum(1, keepdims=True) + (self._bits @ c)[None, :] - 2 * rc @ self._bits.T) * -1

    def _pair_flips(self, alpha: np.ndarray, p: float) -> np.ndarray:
        if p <= 0:
            return alpha
        shots = alpha.shape[0]
        a = alpha.reshape((shots,) + (2,) * self.m)
        for j in range(self.m - 1):
            # bit j of the state index is axis (m - j) of the reshaped array (C order, little-endian bits)
            ax1, ax2 = self.m - j, self.m - j - 1
            a = (1 - p) * a + p * np.flip(np.flip(a, ax1), ax2)
        return a.reshape(shots, -1)

    def filter(self, r: np.ndarray, record: list[int] | None = None):
        """Exact posterior that the parity is odd, given the reports so far.

        Parameters
        ----------
        r : numpy.ndarray
            Reports, shape (shots, m, n).
        record : list of int, optional
            Rounds at which to record the posterior (default every round).

        Returns
        -------
        numpy.ndarray
            Shape (shots, len(record)).
        """
        shots, m, n = r.shape
        record = list(range(n)) if record is None else list(record)
        want = set(record)
        out = np.empty((shots, len(record)))
        alpha = np.full((shots, 2**m), 1.0 / 2**m)
        col = 0
        for t in range(n):
            if t > 0:
                alpha = self._pair_flips(alpha, float(self.p[t]))
            ll = self._emission(r[:, :, t], t)
            ll -= ll.max(1, keepdims=True)
            alpha = alpha * np.exp(ll)
            alpha /= alpha.sum(1, keepdims=True)
            if t in want:
                out[:, col] = alpha[:, self._odd].sum(1)
                col += 1
        return out

    def blind_posterior(self, r: np.ndarray, record: list[int] | None = None):
        """Posterior that the parity is odd under the seam-blind model (Theorem 1's decoder).

        Treats the tracks as independent with static orientations and combines per-track log-likelihood
        ratios.

        Parameters
        ----------
        r : numpy.ndarray
            Reports, shape (shots, m, n).
        record : list of int, optional
            Rounds at which to record (default every round).

        Returns
        -------
        numpy.ndarray
            Shape (shots, len(record)).
        """
        shots, m, n = r.shape
        record = list(range(n)) if record is None else list(record)
        w = np.log((1 - self.q[:, :n]) / self.q[:, :n])  # (m, n)
        sgn = 1 - 2 * r.astype(float)  # +1 votes for orientation 0
        llr = np.cumsum(sgn * w[None, :, :], axis=2)  # log P(s=0)/P(s=1) per track
        out = []
        for t in record:
            bias = np.tanh(llr[:, :, t] / 2)  # E[(-1)^s]
            out.append(0.5 * (1 - np.prod(bias, axis=1)))
        return np.stack(out, 1)

    # --- risks and stopping ------------------------------------------------------------------------------

    def risk_curve(self, shots: int, n: int, seed: int = 0, blind: bool = False, record=None):
        """Parity risk after each recorded round, by Monte Carlo over shots.

        Parameters
        ----------
        shots, n : int
            Shots and rounds.
        seed : int, optional
            Sampler seed.
        blind : bool, optional
            Use the seam-blind decoder instead of the exact filter.
        record : list of int, optional
            Rounds to report (default every round).

        Returns
        -------
        tuple of numpy.ndarray
            ``(rounds, conditional_risk, hard_error)``: the mean of each shot's exact conditional risk, and
            the rate of wrong guesses.
        """
        rng = np.random.default_rng(seed)
        r, par = self.sample(shots, n, rng)
        record = list(range(n)) if record is None else list(record)
        post = self.blind_posterior(r, record) if blind else self.filter(r, record)
        cond = np.minimum(post, 1 - post).mean(0)
        guess = (post > 0.5).astype(np.int8)
        hard = (guess != par[:, None]).mean(0)
        return np.array(record), cond, hard

    def stopping(self, shots: int, n: int, eps: float, seed: int = 0):
        """First-crossing rule: stop at the first round where min(P(odd), P(even)) <= eps (or at n), guess the
        likelier parity (Theorem 7).

        Parameters
        ----------
        shots, n : int
            Shots and the largest number of rounds.
        eps : float
            Stopping threshold on the posterior risk.
        seed : int, optional
            Sampler seed.

        Returns
        -------
        dict
            ``mean_reports``, ``reports`` (per shot), ``error`` (wrong guesses) and ``conditional_error``.
        """
        rng = np.random.default_rng(seed)
        r, par = self.sample(shots, n, rng)
        post = self.filter(r)
        risk = np.minimum(post, 1 - post)
        crossed = risk <= eps
        T = np.where(crossed.any(1), crossed.argmax(1), n - 1)
        final = post[np.arange(shots), T]
        err = ((final > 0.5).astype(np.int8) != par).mean()
        cond = risk[np.arange(shots), T].mean()
        return {
            "mean_reports": float((T + 1).mean()),
            "reports": T + 1,
            "error": float(err),
            "conditional_error": float(cond),
        }


def fixed_hold(model: StripModel, eps: float, shots: int, n: int, seed: int = 0) -> int | None:
    """Smallest fixed number of reports whose estimated optimal parity risk is at most eps.

    Parameters
    ----------
    model : StripModel
    eps : float
        Target risk.
    shots, n : int
        Monte Carlo shots and the largest number of rounds.
    seed : int, optional
        Sampler seed.

    Returns
    -------
    int or None
        Reports needed, or None if not reached by n.
    """
    rounds, cond, _ = model.risk_curve(shots, n, seed)
    ok = np.nonzero(cond <= eps)[0]
    return int(rounds[ok[0]] + 1) if len(ok) else None
