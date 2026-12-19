r"""Static plots: |S|, conservation, field slices, port mode fields (matplotlib only).

Every line of text on a figure answers "can this curve be trusted":
  * the title carries res / dt / step count;
  * the footer carries the badge verdicts (phase error, energy residual);
  * at low res an extra red line states how few cells per wavelength fit in the medium.
"""

from __future__ import annotations

import os

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _lam(d):
    return 1000.0 / np.asarray(d["freqs"])


def s_parameters(d, path):
    plt = _plt()
    S = {k: np.array(v[0]) + 1j * np.array(v[1]) for k, v in d["S"].items()}
    lam = _lam(d)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    colors = ["#c0392b", "#1f6feb", "#2e8b57", "#8e44ad", "#b7791f", "#2c7a7b"]
    for i, (k, v) in enumerate(S.items()):
        ax.plot(lam, np.abs(v), lw=1.8, color=colors[i % len(colors)], label=k)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("|S|")
    ax.set_title(
        f"{d.get('case', '')} | res {d['res']} | dt={d['dt']:.4g} | injected {d['injected']}",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=min(4, len(S)))
    _footer(fig, d)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def conservation(d, path):
    plt = _plt()
    lam = _lam(d)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    if "sumP_modes" in d:
        ax.plot(lam, d["sumP_modes"], lw=1.8, color="#1f6feb", label="Sum |S|^2 (mode power)")
    if "box_net_rel" in d:
        ax2 = ax.twinx()
        lb = (
            np.asarray(lam)[d["box_freq_idx"]] if "box_freq_idx" in d else lam
        )  # box sampled at subset of freqs
        ax2.plot(
            lb,
            np.asarray(d["box_net_rel"]) * 1e3,
            lw=1.6,
            color="#c0392b",
            ls="--",
            marker="." if "box_freq_idx" in d else None,
            label="Box net flux error ($\\times10^{-3}$)",
        )
        ax2.set_ylabel("Box net flux error ($\\times10^{-3}$)")
        ax2.legend(fontsize=8, loc="lower right")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Sum |S|^2")
    ax.set_title("Conservation", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    _footer(fig, d)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _footer(fig, d):
    lines = []
    b = d.get("badges") or {}
    if b:
        lines.append("  ".join(f"{k} {v['grade']}" for k, v in b.items() if k != "overall"))
    if "box_net_rel" in d:
        lines.append(
            f"max box net flux error {np.max(np.abs(d['box_net_rel'])):.1e}"
            f"  Sum |S|^2 {np.min(d['sumP_modes']):.3f}-{np.max(d['sumP_modes']):.3f}"
        )
    if lines:
        fig.text(0.5, -0.04, "\n".join(lines), ha="center", va="top", fontsize=8, color="#444")
    ph = (b.get("phase") or {}).get("value") or {}
    if ph and ph.get("grade") in ("WARN", "FAIL"):
        fig.text(
            0.5,
            -0.13,
            f"Warning: grid phase error {ph['rad_per_lam']:.3f} rad/wavelength "
            f"({ph['worst']} axis), only {ph['ppw_in_medium']:.1f} cells/wavelength "
            f"in the medium - curve shape has limited credibility.",
            ha="center",
            va="top",
            fontsize=8,
            color="#b00020",
        )


def make_all(d, outdir, which=("s_parameters", "conservation")):
    os.makedirs(outdir, exist_ok=True)
    made = []
    if "s_parameters" in which:
        made.append(s_parameters(d, os.path.join(outdir, "s_parameters.png")))
    if "conservation" in which and "sumP_modes" in d:
        made.append(conservation(d, os.path.join(outdir, "conservation.png")))
    return made


# ---------------------------------------------------------------- fields
def _plane_intensity(E, axis: int, idx: int):
    parts = []
    for c in "xyz":
        A = np.asarray(E["E" + c])
        i = int(np.clip(idx, 0, A.shape[axis] - 1))
        parts.append(np.abs(np.take(A, i, axis=axis)) ** 2)
    m = min(p.shape[0] for p in parts)
    n = min(p.shape[1] for p in parts)
    return sum(p[:m, :n] for p in parts)


def save_fields(
    sim,
    b,
    outdir,
    port_geom=None,
    modes=None,
    inject=None,
    E=None,
    t_snap=None,
    planes=True,
    mode=True,
):
    """Save two |E|^2 slices + the port mode field (npz + png). Failures are swallowed by callers.

    fields.npz is pure numpy (physical quantities, part of the bitwise gate) and is written
    first; PNGs are rendered lazily by matplotlib ([viz] extra). Without matplotlib only the
    PNGs are skipped, never the npz. `E` is a field copy near the pulse peak; defaults to sim.E.
    """
    os.makedirs(outdir, exist_ok=True)
    g = b.mesh.lines
    E = E or sim.E
    planes_data = {}
    if t_snap is not None:
        planes_data["t_snap"] = np.array(t_snap)
    # propagation plane: z = 0 (xy); cross sections: x = 0, y = 0
    specs = [("z", 2, "xy"), ("x", 0, "yz"), ("y", 1, "xz")]
    render = []
    for name, ax, tag in specs if planes else []:
        idx = int(np.argmin(np.abs(g[ax])))
        I = _plane_intensity(E, ax, idx)
        rest = [i for i in range(3) if i != ax]
        xx, yy = g[rest[0]], g[rest[1]]
        planes_data[f"I{tag}"] = I
        planes_data[f"{tag}_x"] = xx
        planes_data[f"{tag}_y"] = yy
        render.append((tag, I, xx, yy, ax, idx, name))

    # Port mode field (fundamental mode of the injection port at band center); a Gaussian
    # source (injection name 'src') is not a port, so that figure is skipped.
    note = "|E|^2 slices; cosmetic, not part of the bitwise gate"
    if mode and inject and modes and inject not in modes:
        note += f"; injection {inject} is not a port (Gaussian source), no port mode plot"
    mode_render = None
    if mode and modes and inject in modes and port_geom:
        m = modes[inject][len(modes[inject]) // 2]
        eb, ec = np.asarray(m["eb"]), np.asarray(m["ec"])
        nb, nc = eb.shape[0], eb.shape[1] - 1
        I = np.zeros((nb + 1, nc + 1))
        I[:nb, : nc + 1] += np.abs(eb) ** 2
        I[: nb + 1, :nc] += np.abs(ec) ** 2
        planes_data["mode_E2"] = I
        mode_render = (m, I)

    npz = os.path.join(outdir, "fields.npz")
    np.savez_compressed(npz, **planes_data)

    # PNG rendering (lazy matplotlib; skipped without [viz], npz already written).
    try:
        plt = _plt()
    except ImportError:
        plt = None
    if plt is not None:
        for tag, I, xx, yy, ax, idx, name in render:
            fig, a = plt.subplots(figsize=(4.6, 3.8), dpi=140)
            im = a.imshow(
                I.T,
                origin="lower",
                extent=[xx[0], xx[-1], yy[0], yy[-1]],
                aspect="auto",
                cmap="magma",
            )
            a.set_xlabel({"xy": "x", "yz": "y", "xz": "x"}[tag] + " (um)")
            a.set_ylabel({"xy": "y", "yz": "z", "xz": "z"}[tag] + " (um)")
            ts = f", t={t_snap:.1f}" if t_snap is not None else " (final)"
            a.set_title(f"|E|^2  {tag} plane ({name}={g[ax][idx]:+.3g}{ts})", fontsize=9)
            fig.colorbar(im, ax=a, shrink=0.85)
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, f"field_{tag}.png"))
            plt.close(fig)
        if mode_render is not None:
            m, I = mode_render
            fig, a = plt.subplots(figsize=(3.4, 3.0), dpi=140)
            im = a.imshow(I.T, origin="lower", aspect="auto", cmap="viridis")
            a.set_title(
                f"{inject} fundamental mode |E|^2 (f={m['f']:.4f} 1/um, neff={m['neff']:.3f})",
                fontsize=8,
            )
            fig.colorbar(im, ax=a, shrink=0.85)
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, "port_mode.png"))
            plt.close(fig)
    return {
        "npz": npz,
        "png": sorted(p for p in os.listdir(outdir) if p.startswith("field_")),
        "note": note,
    }
