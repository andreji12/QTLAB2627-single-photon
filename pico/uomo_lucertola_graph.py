import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import norm, chi2
from pathlib import Path
import contextlib

from uomo_lucertola_freddo import (stile, togli_base, riassunto, istogramma,
                                   formatta_misura, carica_riassunto, _parametri_liberi)





def salva_figura(fig, percorso, formati=("pdf", "png"), dpi=200):
    p = Path(percorso)
    p.parent.mkdir(parents=True, exist_ok=True)
    for f in formati:
        fig.savefig(p.with_suffix("." + f), dpi=dpi, bbox_inches="tight")


def plot_forme(t, W, n_max=50, fin_base=None, scala_t=1e9, scala_y=1e3, ax=None,
               etichetta_y="Segnale (mV)", titolo=None, mostra=True):
    W = np.atleast_2d(W)
    W = togli_base(W, fin_base) if fin_base is not None else W
    with stile():
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(9, 5))
        for w in W[:n_max]:
            ax.plot(t * scala_t, w * scala_y, color="0.6", lw=0.5, alpha=0.4)
        m, s = W.mean(axis=0), W.std(axis=0)
        ax.fill_between(t * scala_t, (m - s) * scala_y, (m + s) * scala_y, color="C0", alpha=0.25, label="±1σ")
        ax.plot(t * scala_t, m * scala_y, color="C0", lw=1.8, label=f"media di {len(W)}")
        ax.set_xlabel("t (ns)" if scala_t == 1e9 else "t")
        ax.set_ylabel(etichetta_y)
        if titolo:
            ax.set_title(titolo)
        ax.legend()
        if mostra:
            plt.show()
    return fig, ax


def plot_persistenza(t, W, bins_y=200, scala_t=1e9, scala_y=1e3, ax=None,
                     etichetta_y="Segnale (mV)", mostra=True):
    W = np.atleast_2d(W)
    tt = np.broadcast_to(t, W.shape).ravel() * scala_t
    with stile():
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(9, 5))
        h = ax.hist2d(tt, W.ravel() * scala_y, bins=(len(t), bins_y), cmin=1, cmap="viridis",
                      norm=LogNorm())
        fig.colorbar(h[3], ax=ax, label="conteggi")
        ax.set_xlabel("t (ns)" if scala_t == 1e9 else "t")
        ax.set_ylabel(etichetta_y)
        if mostra:
            plt.show()
    return fig, ax


def plot_istogramma(x, bins="fd", ax=None, etichetta_x="x", titolo=None, gauss=True, mostra=True):
    x = np.asarray(x, dtype=float)
    c, n, e = istogramma(x, bins)
    with stile():
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(8, 5))
        ax.errorbar(c, n, yerr=np.sqrt(np.where(n > 0, n, 1)), fmt="o", ms=3, color="#333333",
                    capsize=2, label=f"{len(x)} valori")
        r = riassunto(x)
        if gauss:
            xf = np.linspace(e[0], e[-1], 500)
            ax.plot(xf, len(x) * np.diff(e).mean() * norm.pdf(xf, r["media"], r["sigma"]), "C3--",
                    label=f"gaussiana: μ = {r['media']:.4g}, σ = {r['sigma']:.3g}")
        ax.set_xlabel(etichetta_x)
        ax.set_ylabel("Conteggi")
        if titolo:
            ax.set_title(titolo)
        ax.legend()
        if mostra:
            plt.show()
    return fig, ax


def plot_curva_LV(v, s, err=None, salita=None, soglia=None, ax=None, scala_v=1e3,
                  etichetta_v="Tensione sul laser (mV)", etichetta_s="Fotodiodo (V)", mostra=True):
    v, s = np.asarray(v, float), np.asarray(s, float)
    err = np.zeros_like(s) if err is None else np.asarray(err, float)
    with stile():
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(9, 5.5))
        if salita is None:
            ax.errorbar(v * scala_v, s, yerr=err, fmt=".", label="dati")
        else:
            salita = np.asarray(salita, bool)
            ax.errorbar(v[salita] * scala_v, s[salita], yerr=err[salita], fmt=".", label="salita")
            ax.errorbar(v[~salita] * scala_v, s[~salita], yerr=err[~salita], fmt=".", label="discesa")
        if soglia is not None:
            vth, evth, (a1, b1), (a2, b2) = soglia
            xs = np.linspace(v.min(), v.max(), 200)
            ylo, yhi = s.min(), s.max()
            for a, b, c in [(a1, b1, "C2"), (a2, b2, "C3")]:
                y = a * xs + b
                m = (y >= ylo - 0.05 * abs(yhi - ylo)) & (y <= yhi + 0.05 * abs(yhi - ylo))
                ax.plot(xs[m] * scala_v, y[m], c + "--", lw=1.2)
            ax.axvline(vth * scala_v, color="k", lw=1)
            ax.axvspan((vth - evth) * scala_v, (vth + evth) * scala_v, color="k", alpha=0.15,
                       label=f"soglia = {formatta_misura(vth * scala_v, evth * scala_v)}")
        ax.set_xlabel(etichetta_v)
        ax.set_ylabel(etichetta_s)
        ax.legend()
        if mostra:
            plt.show()
    return fig, ax


def plot_allan(m, sA, dt_campione=None, valore_medio=None, ax=None, mostra=True):
    m, sA = np.asarray(m, float), np.asarray(sA, float)
    y = sA / valore_medio if valore_medio else sA
    x = m * dt_campione if dt_campione else m
    with stile():
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7, 5))
        ax.loglog(x, y, "o-", label="Allan")
        ax.loglog(x, y[0] * (m / m[0]) ** -0.5, "k:", label="rumore bianco (∝ τ^-1/2)")
        ax.set_xlabel("τ (s)" if dt_campione else "campioni mediati m")
        ax.set_ylabel("σ_A / media" if valore_medio else "σ_A")
        ax.legend()
        if mostra:
            plt.show()
    return fig, ax


def plot_psd(f, p, ax=None, etichetta=None, mostra=True):
    with stile():
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(8, 5))
        ax.loglog(f[1:], np.sqrt(p[1:]), label=etichetta)
        ax.set_xlabel("f (Hz)")
        ax.set_ylabel("√PSD (V/√Hz)")
        if etichetta:
            ax.legend()
        if mostra:
            plt.show()
    return fig, ax


def plot_riassunto_run(cartella, mostra=True):
    R = carica_riassunto(cartella)
    with stile():
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        ax[0].errorbar(R["durata_B"] * 1e9, R["N_medio"], yerr=R["sigma_N"], fmt="o", capsize=3)
        ax[0].set(xlabel="durata misurata su B (ns)", ylabel="N fotoni per impulso")
        ax[1].loglog(R["N_medio"], R["sigma_N"], "o", label="σ_N misurata")
        ax[1].loglog(R["N_medio"], R["sigma_rumore"], "s", label="rumore elettronico")
        ax[1].loglog(R["N_medio"], R["sqrt_N"], "--", label="√N (Poisson)")
        ax[1].set(xlabel="N medio", ylabel="σ (fotoni)")
        ax[2].semilogx(R["N_medio"], 100 * R["sigma_N"] / R["N_medio"], "o", label="impulso-impulso")
        ax[2].semilogx(R["N_medio"], 100 * R["err_media"] / R["N_medio"], "^", label="sulla media")
        ax[2].set(xlabel="N medio", ylabel="errore relativo (%)")
        for a in ax[1:]:
            a.legend()
        fig.tight_layout()
        if mostra:
            plt.show()
    return fig, ax


