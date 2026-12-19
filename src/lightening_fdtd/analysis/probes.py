"""Time-domain point probes (monitors.time_probes): record a trilinear interpolation of a
field component every `every` steps during the run, then do harmonic inversion afterwards.

Read-only on the fields, mutates no state -- S-parameters are bit-identical with probes on
or off. CPU (Sim3D) reads host arrays directly; GPU (fdtd3d_gpu / _gpu_cpp, sim._gpu present)
reads single elements of device arrays: a D2H copy on the legacy default stream executes
after all previously queued steps, so no whole-field sync is needed (does not touch _LazyE).
"""

from __future__ import annotations

import numpy as np

AX = "xyz"


# ---------------------------------------------------------------- harmonic inversion
# Harmonic inversion (matrix-pencil method, Hua & Sarkar 1990) -- a pure numpy implementation
# with no meep/libharminv dependency. Used for resonators (rings, etc.): time-domain signal ->
# complex frequency f - i*gamma, Q = f/(2*gamma), amplitude.
#
# extract(t, s, fmin, fmax, t_start=None, n_modes=None, max_samples=4000)
#   * t equally spaced; first cut the source period via t_start;
#   * out-of-band components are still fitted (more complete model), only fmin-fmax returned;
#   * decimate when oversampled (keep Nyquist sufficient for fmax: post-decimation dt <= 1/(4 fmax));
#   * model order M set by a relative singular-value threshold 1e-8 (or a given n_modes).
def extract(t, s, fmin, fmax, t_start=None, n_modes=None, max_samples=4000, sv_rel=1e-8):
    t = np.asarray(t, float)
    s = np.asarray(s, complex)
    if t_start is not None:
        m = t >= t_start
        t, s = t[m], s[m]
    dt = float(np.mean(np.diff(t)))
    k = max(1, int(np.floor(1.0 / (4.0 * fmax * dt))))
    k = max(k, int(np.ceil(len(s) / max_samples)))
    k = min(
        k, max(1, int(np.floor(1.0 / (2.2 * fmax * dt))))
    )  # still above Nyquist after decimation
    s = s[::k]
    t = t[::k]
    dts = dt * k
    N = len(s)
    L = N // 3
    Y = np.lib.stride_tricks.sliding_window_view(s, L + 1)  # (N-L) x (L+1) Hankel
    U, sv, Vh = np.linalg.svd(Y, full_matrices=False)
    M = n_modes or int(np.sum(sv > sv_rel * sv[0]))
    M = max(1, min(M, L - 1))
    V = Vh[:M].conj().T  # (L+1) x M
    V1, V2 = V[:-1], V[1:]
    z = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    # Amplitudes: least squares s[n] = sum a_m z_m^n
    n = np.arange(N)[:, None]
    Z = z[None, :] ** n
    a, *_ = np.linalg.lstsq(Z, s, rcond=None)
    lam = np.log(z) / dts  # z = e^{(-gamma' + i omega) dts}
    f = lam.imag / (2 * np.pi)
    gamma = -lam.real / (2 * np.pi)
    real_in = bool(np.all(np.abs(s.imag) == 0))
    out = []
    for fi, gi, ai in zip(f, gamma, a):
        if real_in and fi < 0:  # real signal: +/-f pairs, keep positive, double amplitude
            continue
        fa = abs(fi)
        if fmin <= fa <= fmax and gi > 0:
            out.append(
                {
                    "f": float(fa),
                    "gamma": float(gi),
                    "Q": float(fa / (2 * gi)),
                    "amp": float(abs(ai) * (2 if real_in else 1)),
                }
            )
    out.sort(key=lambda d: -d["amp"])
    return {"modes": out, "order": M, "decim": k, "n_samples": N, "t0": float(t[0])}


class Probes:
    def __init__(self, sim, specs, every: int, xown=None):
        """xown (multiprocess): the global x interval (x0, x1, last) owned by this process;
        only build probes falling in [x0, x1) (the last process includes x1). The neighbor
        layers needed by the interpolation stencil are in the local overlap region, so after
        exchange the values match a single card. After the run, merge(comm) gathers to rank 0."""
        self.every = int(every)
        self.items = []
        self.order = [(sp.id, sp.comp) for sp in specs]
        for sp in specs:
            if xown is not None:
                x0, x1, last = xown
                if not (x0 <= sp.pos[0] < x1 or (last and sp.pos[0] == x1)):
                    continue
            arr = dict.__getitem__(sim.E, sp.comp)
            w = sim._weights(sp.comp, sp.pos)
            flat = [
                (int(np.ravel_multi_index(idx, arr.shape)), float(c)) for idx, c in w if c != 0.0
            ]
            self.items.append((sp.id, sp.comp, AX.index(sp.comp[1]), flat))
        self.t: list[float] = []
        self.v: dict[str, list[float]] = {sp.id: [] for sp in specs}

    def __bool__(self):
        return bool(self.order)

    def merge(self, comm) -> None:
        """Multiprocess: merge each process's own probe series into rank 0 (the time axis is
        the same on every process)."""
        mine = {pid: self.v[pid] for pid, _, _, _ in self.items}
        got = comm.gather(mine, 0)
        if got is not None:
            for d in got:
                self.v.update(d)

    def sample(self, s, dt: float) -> None:
        if s.n % self.every:
            return
        g = s.__dict__.get("_gpu")
        for pid, comp, a, flat in self.items:
            if g is not None:
                arr = g.E[a]
                val = sum(c * complex(arr[i]) for i, c in flat)
            else:
                arr = dict.__getitem__(s.E, comp).reshape(-1)
                val = sum(c * arr[i] for i, c in flat)
            self.v[pid].append(val)
        self.t.append(float(s.n * dt))

    def result(self, fmin: float, fmax: float, t_start: float) -> dict:
        out = {}
        t = np.asarray(self.t)
        for pid, comp in self.order:
            v = np.asarray(self.v[pid])
            real = bool(np.all(np.imag(v) == 0))
            v = v.real if real else v
            rec = {
                "comp": comp,
                "t0": float(t[0]) if t.size else 0.0,
                "dt": float(t[1] - t[0]) if t.size > 1 else 0.0,
                "v": v.tolist() if real else [v.real.tolist(), v.imag.tolist()],
            }
            if (t > t_start).sum() > 64:
                try:
                    h = extract(t, v, fmin, fmax, t_start=t_start)
                    rec["harminv"] = {
                        "t_start": t_start,
                        "order": h["order"],
                        "decim": h["decim"],
                        "modes": h["modes"][:20],
                    }
                except (
                    np.linalg.LinAlgError
                ) as exc:  # degenerate signal (all zeros, etc.): no modes, do not fail the run
                    rec["harminv_error"] = repr(exc)
            out[pid] = rec
        return out


def auto_every(fmax: float, dt: float) -> int:
    return max(1, int(np.floor(1.0 / (4.0 * fmax * dt))))


if __name__ == "__main__":
    # Self-test: two known modes.
    tt = np.arange(0, 3000, 0.05)
    f1, Q1, f2, Q2 = 0.6400, 4000.0, 0.6520, 900.0
    sig = np.exp(-np.pi * f1 / Q1 * tt) * np.cos(2 * np.pi * f1 * tt + 0.3) + 0.4 * np.exp(
        -np.pi * f2 / Q2 * tt
    ) * np.cos(2 * np.pi * f2 * tt)
    r = extract(tt, sig, 0.62, 0.67)
    for m in r["modes"]:
        print(m)
