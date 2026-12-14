"""Plot the data panels of Figs. 2 to 5 from the csv files in data/ (writes fig2.pdf ... fig5.pdf)."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phonon_bath import Bath

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "legend.frameon": False,
                     "lines.linewidth": 1.2, "lines.markersize": 4, "savefig.bbox": "tight"})
COL1, COL2 = 3.4, 7.0                                             # inches
GAMMA = 0.01                                                      # 1/ps, Figs. 2 to 4
T_COLOR = {4: "#0072B2", 20: "#D55E00"}
MODELS = {"ideal": dict(color="k", marker="o", label="no phonons"),
          "zpl-loss": dict(color="#E69F00", marker="^", label=r"Markovian, $\langle B\rangle^2\Gamma$ + loss"),
          "exact": dict(color="#0072B2", marker="s", label="exact phonon bath")}
BATH = {4: Bath(0.1, 1.0, 0.53), 20: Bath(0.1, 1.0, 2.65)}              # phonon baths of the paper
B2 = {T: BATH[T].zpl_weight() for T in (4, 20)}


def G(tau, T):
    """<B_+(tau) B_-(0)>"""
    return B2[T] * np.exp(BATH[T].phi(tau))


def load(name):
    return np.loadtxt(f"data/{name}.csv", delimiter=",", skiprows=1).T


# ------------------------------------------------------------------------------- Fig. 2
def analytic_spectrum(omega, T):
    """Independent-boson spectrum with unit area: Lorentzian ZPL plus sideband."""
    tau = np.linspace(0, 80, 8001)
    sideband = (G(tau, T) - B2[T]) * np.exp(-GAMMA * tau / 2)
    S = np.array([np.trapezoid(np.exp(-1j * w * tau) * sideband, tau).real for w in omega])
    return (S + B2[T] * (GAMMA / 2) / (omega**2 + GAMMA**2 / 4)) / np.pi


def fig2():
    omega, *S = load("spectrum")
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    for T, S_T in zip((4, 20), S):
        ax.semilogy(omega, S_T, color=T_COLOR[T], lw=1.4, label=f"{T} K")
        ax.semilogy(omega, analytic_spectrum(omega, T), "k--", lw=0.8, dashes=(3, 2))
    ax.plot([], [], "k--", lw=0.8, dashes=(3, 2), label="analytic")
    ax.set(xlim=(-2.5, 2.5), ylim=(1e-4, 2e2), xlabel=r"$\omega-\omega_0$ (ps$^{-1}$)", ylabel=r"$S(\omega)$ (ps)")
    ax.legend()
    fig.savefig("fig2.pdf")


# ------------------------------------------------------------------------------- Fig. 3
def fig3():
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL1, 4.9), height_ratios=(1, 1.35), layout="constrained")
    t, *P = load("mirror_population")
    inset = a.inset_axes([0.56, 0.60, 0.41, 0.35])
    for ax in (a, inset):
        ax.plot(t, np.exp(-GAMMA * t), "--", color="0.55", label=r"$e^{-\Gamma t}$")
        ax.plot(t, np.exp(-2 * GAMMA * t), "k:", label=r"$e^{-2\Gamma t}$")
        for T, P_T in zip((4, 20), P):
            ax.plot(t, P_T, color=T_COLOR[T], label=f"{T} K")
    inset.axvline(3, color="0.6", lw=0.7, zorder=0)
    inset.set(xlim=(0, 8), ylim=(0.84, 1.005), xticks=[], yticks=[])
    a.set(yscale="log", xlim=(0, 300), ylim=(1e-3, 3), xlabel="Time $t$ (ps)", ylabel="Population $P_e(t)$",
          title=r"Delay $\nu_c\tau=3$")
    a.legend(loc="lower left")

    T_, tau, I = load("mirror_indistinguishability")[:3]
    x = np.linspace(0, 6, 601)
    for T in (4, 20):
        b.plot(tau[T_ == T], I[T_ == T], "s", color=T_COLOR[T], mec="white", mew=0.6, label=f"exact, {T} K")
        b.plot(x, (2 * B2[T] / (1 + G(x, T).real)) ** 2, color=T_COLOR[T])
    b.plot([], [], color="0.35", label=r"$[2\langle B\rangle^2/(1+\mathrm{Re}\,G(\tau))]^2$")
    b.set(xlim=(0, 6), ylim=(0.35, 0.99), xlabel=r"Mirror delay $\nu_c\tau$", ylabel=r"Indistinguishability $\mathcal{I}$")
    b.legend(loc="center left", bbox_to_anchor=(0, 0.57))
    fig.savefig("fig3.pdf")


# ------------------------------------------------------------------------------- Figs. 4 and 5
def load_runs():
    with open("data/subtraction.csv") as f:
        rows = list(csv.DictReader(f))
    return [dict(model=r["model"], N=int(r["N"]), T=int(r["T (K)"]), Gamma=float(r["Gamma (1/ps)"]),
                 width=float(r["sigma/tau_pi"]), d_t=int(r["d_t"]), p=[float(r[f"p({n})"]) for n in range(int(r["N"]) + 1)])
            for r in rows]


def width_scan(runs, model, N, T, Gamma=GAMMA):
    """{width: p(n)} of one model, at each width from the run with the largest bin cutoff."""
    best = {}
    for r in runs:
        if (r["model"], r["N"], r["T"], r["Gamma"]) == (model, N, T, Gamma):
            if r["width"] not in best or r["d_t"] > best[r["width"]]["d_t"]:
                best[r["width"]] = r
    return {w: best[w]["p"] for w in sorted(best)}


def parabola(x, y, x0=None):
    """Vertex (or the value at x0) of the parabola through three points."""
    c = np.polyfit(x, y, 2)
    x0 = -c[1] / (2 * c[0]) if x0 is None else x0
    return x0, np.polyval(c, x0)


def optimum(scan, N):
    """Width that maximizes F = p(N - 1), and F there: parabola through the best width and its neighbors."""
    x, F = np.array(list(scan)), np.array([p[N - 1] for p in scan.values()])
    i = int(np.argmax(F))
    assert 0 < i < len(x) - 1, "maximum on the edge of the scan"
    return parabola(x[i - 1:i + 2], F[i - 1:i + 2])


def fidelity_at(scan, N, width):
    """F at a given width: a run at this width, or a parabola through the closest runs (nan outside the scan)."""
    x, F = np.array(list(scan)), np.array([p[N - 1] for p in scan.values()])
    j = int(np.argmin(abs(x - width)))
    if abs(x[j] - width) < 1e-3:
        return F[j]
    if not x[0] - 0.02 <= width <= x[-1] + 0.02:
        return np.nan
    i = int(np.clip(np.searchsorted(x, width), 1, len(x) - 2))
    return parabola(x[i - 1:i + 2], F[i - 1:i + 2], width)[1]


def fig4(runs):
    fig = plt.figure(figsize=(COL2, 3.8), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1.15, 1))
    axs = left.subplots(3, 1, sharex=True)
    top, bottom = right.subplots(2, 1, sharex=True, height_ratios=(1.2, 1.6))
    N = 6
    panels = (("$1-F_{N-1}$", (4e-4, 0.6), lambda p: 1 - p[N - 1]), ("$p(N-2)$", (3e-4, 4e-2), lambda p: p[N - 2]),
              ("$p(N)$", (2e-5, 0.6), lambda p: p[N]))
    for ax, (label, ylim, value) in zip(axs, panels):
        for model, style in MODELS.items():
            scan = width_scan(runs, model, N, 4)
            ax.semilogy(list(scan), [value(p) for p in scan.values()], ms=3, **style)
        ax.axvline(1, color="0.85", lw=0.6, zorder=0)
        ax.axvline(optimum(width_scan(runs, "ideal", N, 4), N)[0] / B2[4], color="#0072B2", ls="--", lw=0.6)
        ax.set(ylabel=label, ylim=ylim)
    axs[0].set_title("$N=6$, $T=4$ K")
    axs[2].set_xlabel(r"Pulse width $\sigma/\tau_\pi$")

    ideal = {n: optimum(width_scan(runs, "ideal", n, 4), n)[0] for n in range(2, 9)}
    for T, line, style in ((4, "-", {}), (20, "--", dict(mfc="white"))):
        top.plot(list(ideal), [w / B2[T] for w in ideal.values()], color="0.55", lw=5, alpha=0.35, zorder=0)
        for model in MODELS if T == 4 else ("zpl-loss", "exact"):  # no phonons: no temperature
            Ns = range(2, 7 if model == "exact" else 9)
            width, F = np.array([optimum(width_scan(runs, model, n, T), n) for n in Ns]).T
            s = {**MODELS[model], **style, "label": MODELS[model]["label"] if T == 4 else None}
            top.plot(Ns, width, line, **s)
            bottom.semilogy(Ns, 1 - F, line, **s)
    top.axhline(1, color="0.6", ls=":", lw=0.8)
    top.plot([], [], "-s", color="0.4", label="4 K")
    top.plot([], [], "--s", color="0.4", mfc="white", label="20 K")
    top.plot([], [], color="0.55", lw=5, alpha=0.35, label=r"ideal$/\langle B\rangle^2$")
    top.legend(top.get_lines()[-3:], [h.get_label() for h in top.get_lines()[-3:]], ncol=3, loc="upper left",
               columnspacing=0.7, handlelength=1.8)
    top.set(ylabel=r"$\sigma^*/\tau_\pi$", ylim=(0.95, 2.2))
    bottom.set(xlabel="Photon number $N$", ylabel=r"$1-F_{N-1}$ at $\sigma^*$", ylim=(4e-4, 1.5))
    bottom.legend(loc="upper right")
    fig.savefig("fig4.pdf")


def fig5(runs):
    N = 6
    w_ideal = optimum(width_scan(runs, "ideal", N, 4), N)[0]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL1, 3.9), sharex=True, layout="constrained")
    for T in (4, 20):
        x, ratio, error, error_ideal = [], [], [], []
        for Gamma in sorted({r["Gamma"] for r in runs if r["model"] == "exact" and r["N"] == N and r["T"] == T}):
            scan = width_scan(runs, "exact", N, T, Gamma)
            width, F = optimum(scan, N)
            x.append(np.pi**1.5 / (8 * Gamma * N))
            ratio.append(width / w_ideal)
            error.append(1 - F)
            error_ideal.append(1 - fidelity_at(scan, N, w_ideal))
        x, error_ideal = np.array(x), np.array(error_ideal)
        a.plot(x, ratio, "-o", color=T_COLOR[T], label=f"{T} K")
        a.axhline(1 / B2[T], color=T_COLOR[T], ls="--", lw=0.9)
        b.plot(x, error, "-o", color=T_COLOR[T])
        ok = np.isfinite(error_ideal)
        b.plot(x[ok], error_ideal[ok], ":o", color=T_COLOR[T], mfc="white")
        b.axhline(1 - optimum(width_scan(runs, "zpl-loss", N, T), N)[1], color=T_COLOR[T], ls="--", lw=0.9)
    a.axhline(1, color="0.45", ls=":", lw=1)
    a.plot([], [], "--", color="0.4", label=r"$\sigma^*_{\rm ideal}/\langle B\rangle^2$")
    a.legend(loc="upper left")
    a.set(ylabel=r"$\sigma^*_{\rm exact}/\sigma^*_{\rm ideal}$", ylim=(0.9, 1.75))
    b.plot([], [], "-o", color="0.4", label=r"at $\sigma^*_{\rm exact}$")
    b.plot([], [], ":o", color="0.4", mfc="white", label=r"at $\sigma^*_{\rm ideal}$")
    b.plot([], [], "--", color="0.4", label="ZPL-loss model")
    b.legend(loc="upper left")
    b.set(xscale="log", yscale="log", xlim=(0.4, 22), ylim=(2e-3, 1.5), xlabel=r"$\nu_c\tau_\pi$", ylabel="$1-F_{N-1}$")
    b.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    b.minorticks_off()
    fig.savefig("fig5.pdf")


if __name__ == "__main__":
    runs = load_runs()
    fig2()
    fig3()
    fig4(runs)
    fig5(runs)
