"""
libreria per analisi

sium
"""

import contextlib
import csv
import inspect
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy import optimize, signal, stats
from scipy.odr import Model, RealData, ODR
from scipy.integrate import simpson
from scipy.stats import norm, t as t_student, chi2
from iminuit import Minuit
from iminuit.cost import LeastSquares, ExtendedBinnedNLL, UnbinnedNLL

H, C = 6.62607015e-34, 2.99792458e8
E_EV = 1.602176634e-19


def energia_fotone(lam=1550e-9):
    return H * C / lam


def fotoni(integrale_Vs, guadagno_V_su_A, responsivita_A_su_W, lam=1550e-9):
    return np.asarray(integrale_Vs) / guadagno_V_su_A / responsivita_A_su_W / energia_fotone(lam)


def db_a_fattore(db):
    return 10 ** (-np.asarray(db) / 10)


def fattore_a_db(T):
    return -10 * np.log10(np.asarray(T))


def errore_relativo_da_dB(sigma_dB):
    return np.log(10) / 10 * np.asarray(sigma_dB)


def bilancio_mu(N, sigma_N, attenuazioni_dB, sigma_dB, efficienze=(), sigma_efficienze=()):
    A = np.atleast_1d(attenuazioni_dB).astype(float)
    sA = np.atleast_1d(sigma_dB).astype(float)
    eta = np.atleast_1d(efficienze).astype(float) if len(efficienze) else np.array([])
    seta = np.atleast_1d(sigma_efficienze).astype(float) if len(sigma_efficienze) else np.zeros_like(eta)
    T = db_a_fattore(A.sum())
    mu = N * T * (np.prod(eta) if eta.size else 1.0)
    contributi = {"N": sigma_N / N,
                  "attenuazione": float(np.sqrt(np.sum(errore_relativo_da_dB(sA) ** 2)))}
    if eta.size:
        contributi["efficienze"] = float(np.sqrt(np.sum((seta / eta) ** 2)))
    rel = math.sqrt(sum(v ** 2 for v in contributi.values()))
    return mu, mu * rel, contributi


@dataclass
class CatenaFotodiodo:
    lam: float
    responsivita: float
    guadagno: float
    err_lam: float = 0.0
    err_responsivita: float = 0.0
    err_guadagno: float = 0.0
    polarita: int = +1

    def __post_init__(self):
        mancanti = [k for k in ("lam", "responsivita", "guadagno")
                    if getattr(self, k) is None or not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0]
        if mancanti:
            raise ValueError(f"CatenaFotodiodo: valori mancanti o non positivi per {mancanti}. "
                             "Compilateli dal datasheet del fotodiodo e del laser.")
        if self.polarita not in (+1, -1):
            raise ValueError("polarita deve essere +1 o -1")
        if not 900e-9 < self.lam < 1800e-9:
            print(f"Nota: lam = {self.lam*1e9:.0f} nm. Controllate le unita' (metri).")

    @property
    def fotoni_per_Vs(self):
        return 1.0 / (self.guadagno * self.responsivita * energia_fotone(self.lam))

    @property
    def err_relativo(self):
        return math.sqrt((self.err_responsivita / self.responsivita) ** 2
                         + (self.err_guadagno / self.guadagno) ** 2 + (self.err_lam / self.lam) ** 2)


def numero_fotoni(t, W, catena, t_inizio, t_fine, t_base=None, t_rumore=None, t_gap=50e-9, stampa=True):
    t = np.asarray(t, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    dt = float(np.median(np.diff(t)))
    sig = finestra(t, t_inizio, t_fine)
    lung = sig.stop - sig.start
    if lung < 2:
        raise ValueError("Finestra del segnale vuota: controllate t_inizio, t_fine e l'asse dei tempi.")
    gap = int(round(t_gap / dt))
    if t_rumore is not None:
        rum = finestra(t, *t_rumore)
    elif sig.start - gap - lung >= 10:
        rum = slice(sig.start - gap - lung, sig.start - gap)
    else:
        rum = None
        print("Nota: pre-trigger troppo corto per la finestra di rumore; sigma_rumore non calcolata.")
    if t_base is not None:
        base = finestra(t, *t_base)
    else:
        fine_base = (rum.start if rum is not None else sig.start - gap)
        base = slice(0, max(fine_base, 0))
    if base.stop - base.start < 10:
        raise ValueError("Meno di 10 campioni per la linea di base: aumentate il pre-trigger.")
    if rum is not None and rum.stop - rum.start != lung:
        print("Nota: la finestra di rumore non e' lunga quanto quella del segnale: sigma_rumore e' indicativa.")

    W0 = togli_base(W, base)
    k = catena.polarita * catena.fotoni_per_Vs
    N = k * integrale(W0, dt, sig)
    r = riassunto(N) if len(N) > 1 else dict(media=N[0], sigma=np.nan, err_media=np.nan, n=1)
    s_rum = float(np.std(k * integrale(W0, dt, rum), ddof=1)) if (rum is not None and len(N) > 1) else np.nan
    err_sys = abs(r["media"]) * catena.err_relativo
    out = dict(N=N, N_medio=r["media"], sigma_N=r["sigma"], err_media=r["err_media"], n=r["n"],
               sigma_rumore=s_rum,
               sigma_laser=math.sqrt(max(r["sigma"] ** 2 - s_rum ** 2, 0.0)) if np.isfinite(s_rum) else np.nan,
               err_sistematico=err_sys, err_totale=math.hypot(r["err_media"], err_sys) if r["n"] > 1 else err_sys,
               finestre=dict(segnale=sig, rumore=rum, base=base), dt=dt)
    if stampa:
        print(f"N per impulso = {formatta_misura(out['N_medio'], out['err_totale'])}  "
              f"[stat {out['err_media']:.2g}, sist {err_sys:.2g}; {r['n']} impulsi]")
        print(f"  dispersione impulso-impulso {out['sigma_N']:.3g} ({out['sigma_N']/abs(out['N_medio']):.2%}); "
              f"rumore elettronico {s_rum:.3g}; laser {out['sigma_laser']:.3g}")
    return out


def fotoni_da_potenza(P_picco, durata, lam, err_P=0.0, err_durata=0.0, err_lam=0.0,
                      ritardo=0.0, err_ritardo=0.0):
    w = durata - ritardo
    N = P_picco * w / energia_fotone(lam)
    rel = math.sqrt((err_P / P_picco) ** 2 + (math.hypot(err_durata, err_ritardo) / w) ** 2
                    + (err_lam / lam) ** 2)
    return N, N * rel


def fotoni_da_potenza_media(P_media, f_ripetizione, lam, err_P=0.0, err_f=0.0, err_lam=0.0,
                            P_fondo=0.0, err_P_fondo=0.0):
    P = P_media - P_fondo
    N = P / f_ripetizione / energia_fotone(lam)
    rel = math.sqrt((math.hypot(err_P, err_P_fondo) / P) ** 2 + (err_f / f_ripetizione) ** 2
                    + (err_lam / lam) ** 2)
    return N, N * rel


def finestra(t, t_inizio, t_fine):
    i0, i1 = np.searchsorted(t, [t_inizio, t_fine])
    return slice(int(i0), int(i1))


def togli_base(w, fin_base):
    w = np.asarray(w, dtype=float)
    return w - w[..., fin_base].mean(axis=-1, keepdims=True)


def integrale(w, dt, fin):
    return np.asarray(w)[..., fin].sum(axis=-1) * dt


def ampiezza(w, fin, segno=+1):
    x = np.asarray(w)[..., fin]
    return x.max(axis=-1) if segno > 0 else x.min(axis=-1)


def attraversamenti(t, w, livello):
    w = np.asarray(w, dtype=float)
    s = np.sign(w - livello)
    idx = np.where(np.diff(s) != 0)[0]
    return t[idx] + (livello - w[idx]) * (t[idx + 1] - t[idx]) / (w[idx + 1] - w[idx])


def fwhm(t, w):
    x = attraversamenti(t, w, np.max(w) / 2)
    return x[-1] - x[0] if len(x) >= 2 else np.nan


def tempo_salita(t, w, basso=0.1, alto=0.9):
    a = np.max(w)
    t_b, t_a = attraversamenti(t, w, basso * a), attraversamenti(t, w, alto * a)
    return t_a[0] - t_b[0] if len(t_b) and len(t_a) else np.nan


def tempo_frazione(t, w, frazione=0.5):
    x = attraversamenti(t, w, frazione * np.max(w))
    return x[0] if len(x) else np.nan


def tempi_frazione(t, W, frazione=0.5):
    return np.array([tempo_frazione(t, w, frazione) for w in np.atleast_2d(W)])


def psd(w, dt, nperseg=None):
    w = np.atleast_2d(w)
    f, p = signal.welch(w, fs=1 / dt, nperseg=nperseg or min(1024, w.shape[-1]), axis=-1)
    return f, p.mean(axis=0)


def impulso_medio(W, fin_base=None):
    W = togli_base(W, fin_base) if fin_base is not None else np.asarray(W, dtype=float)
    return W.mean(axis=0), W.std(axis=0, ddof=1)


def riassunto(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = x.std(ddof=1)
    return dict(media=x.mean(), sigma=s, err_media=s / np.sqrt(n), n=n)


def media_pesata(x, sigma):
    x, s = np.asarray(x, float), np.asarray(sigma, float)
    w = 1 / s ** 2
    m = np.sum(w * x) / np.sum(w)
    err = 1 / np.sqrt(np.sum(w))
    c2 = float(np.sum(((x - m) / s) ** 2))
    ndf = len(x) - 1
    return dict(media=m, err=err, chi2=c2, ndf=ndf,
                pvalue=float(chi2.sf(c2, ndf)) if ndf > 0 else np.nan)


def Tstudent(val1, val2, sigma1, sigma2, val1_name="Valore 1", val2_name="Valore 2",
             use_ttest=False, custom_df=None, significance_level=0.05,
             df1=None, df2=None, stampa=True):
    T_score, p_value, compatibili, dist_type = np.nan, np.nan, False, "N/A"
    if sigma1 < 0 or sigma2 < 0:
        print(f"Errore nel test tra {val1_name} e {val2_name}: incertezze negative.")
        return T_score, p_value, compatibili
    den = math.sqrt(sigma1 ** 2 + sigma2 ** 2)
    eps = 1e-10 * max(abs(val1), abs(val2), abs(sigma1), abs(sigma2), 1e-300)

    if den < eps:
        if abs(val1 - val2) < eps:
            T_score, p_value, compatibili = 0.0, 1.0, True
            dist_type = "N/A (valori identici, incertezza nulla)"
        else:
            T_score, p_value = np.inf, 0.0
            dist_type = "N/A (valori diversi, incertezza nulla)"
    else:
        T_score = abs(val1 - val2) / den
        df = np.inf
        if use_ttest:
            if custom_df is not None:
                df = custom_df
            elif df1 is not None and df2 is not None:
                df = (sigma1 ** 2 + sigma2 ** 2) ** 2 / (sigma1 ** 4 / df1 + sigma2 ** 4 / df2)
            else:
                print("Attenzione: per la t di Student servono custom_df oppure df1 e df2. Uso la normale.")
        if np.isinf(df):
            p_value = 2 * norm.sf(T_score)
            dist_type = "Normale standard"
        elif df <= 0:
            print(f"Errore: gradi di liberta' non positivi ({df}).")
            return T_score, p_value, compatibili
        else:
            p_value = 2 * t_student.sf(T_score, df)
            dist_type = f"t di Student (df = {df:.2f})"
        compatibili = p_value > significance_level

    if stampa:
        print(f"\nTest di compatibilita' tra {val1_name} ({val1:.4e} ± {sigma1:.2e}) "
              f"e {val2_name} ({val2:.4e} ± {sigma2:.2e}):")
        print(f"  differenza {abs(val1 - val2):.2e}, incertezza {den:.2e}, T = {T_score:.2f}")
        print(f"  distribuzione: {dist_type}; p-value (due code) = {p_value:.4f}")
        print(f"  -> {'COMPATIBILI' if compatibili else 'NON compatibili'} (soglia {significance_level})")
    return T_score, p_value, compatibili


def fano(x):
    x = np.asarray(x, dtype=float)
    return x.var(ddof=1) / x.mean()


def allan(x, tau_campioni=None):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if tau_campioni is None:
        tau_campioni = np.unique(np.logspace(0, np.log10(max(n // 3, 1)), 20).astype(int))
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = []
    for m in tau_campioni:
        medie = (cs[m:] - cs[:-m]) / m
        d = medie[m:] - medie[:-m]
        out.append(np.sqrt(0.5 * np.mean(d ** 2)) if len(d) else np.nan)
    return np.asarray(tau_campioni), np.asarray(out)


def correlazione(cov):
    cov = np.asarray(cov, dtype=float)
    d = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.outer(d, d)


def formatta_misura(val, err, cifre=2, unita="", latex=False):
    if not np.isfinite(err) or err <= 0:
        return f"{val:.4g} {unita}".strip()
    e = int(math.floor(math.log10(abs(val)))) if val != 0 else int(math.floor(math.log10(err)))
    e = e if abs(e) >= 3 else 0
    v, s = val / 10 ** e, err / 10 ** e
    d = int(math.floor(math.log10(s))) - (cifre - 1)
    dec = max(0, -d)
    v, s = round(v, -d), round(s, -d)
    pm = r" \pm " if latex else " ± "
    corpo = f"{v:.{dec}f}{pm}{s:.{dec}f}"
    if e:
        corpo = f"({corpo})" + (rf" \times 10^{{{e}}}" if latex else f" × 10^{e}")
    return f"{corpo} {unita}".strip()


def tabella_risultati(fit, formato="markdown", cifre=2):
    fits = fit if isinstance(fit, (list, tuple)) else [fit]
    righe = []
    for k, F in enumerate(fits):
        titolo = getattr(F, "title", f"fit {k}")
        for nome in F.param_names:
            v, e = F.fit_result[nome]
            righe.append((titolo, nome, formatta_misura(v, e, cifre, latex=(formato == "latex"))))
        righe.append((titolo, "chi2/ndf", f"{F.chi2_val:.1f}/{F.ndof_tot}"))
    if formato == "latex":
        corpo = "\n".join(f"{a} & {b.replace('_', chr(92) + '_')} & ${c}$ \\\\" for a, b, c in righe)
        return "\\begin{tabular}{llc}\n\\hline\nFit & Parametro & Valore \\\\\n\\hline\n" + corpo + "\n\\hline\n\\end{tabular}"
    return "| Fit | Parametro | Valore |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in righe)


def retta(x, a, b):
    return a * x + b


def retta_ritardo(x, a, td):
    return a * (x - td)


def gauss_pdf(x, mu, sigma):
    return norm.pdf(x, mu, sigma)


def gauss_estesa_pdf(x, N, mu, sigma):
    return N * norm.pdf(x, mu, sigma)


def gauss_estesa_cdf(x, N, mu, sigma):
    return N * norm.cdf(x, mu, sigma)


def crea_poisson_gauss(n_max=10):
    n = np.arange(n_max + 1)
    from scipy.stats import poisson

    def _comp(x, mu, q, x_ped, s0, s1, f):
        x = np.asarray(x, dtype=float)[..., None]
        sig = np.sqrt(s0 ** 2 + n * s1 ** 2)
        return np.sum(poisson.pmf(n, mu) * f(x, x_ped + n * q, sig), axis=-1)

    def pdf(x, N, mu, q, x_ped, s0, s1):
        return N * _comp(x, mu, q, x_ped, s0, s1, norm.pdf)

    def cdf(x, N, mu, q, x_ped, s0, s1):
        return N * _comp(x, mu, q, x_ped, s0, s1, norm.cdf)

    return pdf, cdf


class _RisultatoFit:
    param_names: list
    fit_result: Any
    pcov: Any

    @property
    def valori(self):
        return np.array([self.fit_result[p][0] for p in self.param_names])

    @property
    def errori(self):
        return np.array([self.fit_result[p][1] for p in self.param_names])

    def parametri(self):
        return {p: self.fit_result[p][0] for p in self.param_names}

    def correlazione(self):
        return correlazione(self.pcov)

    def propaga(self, funzione):
        return propaga_fit(self, funzione)

    def ufloat(self):
        return parametri_ufloat(self)


def _passi(valori, errori):
    h = np.where(np.isfinite(errori) & (errori > 0), 1e-3 * errori, 1e-6 * np.maximum(np.abs(valori), 1e-300))
    return h


def gradiente(f, valori, errori):
    valori = np.asarray(valori, dtype=float)
    h = _passi(valori, np.asarray(errori, dtype=float))
    g = []
    for j in range(len(valori)):
        p1, p2 = valori.copy(), valori.copy()
        p1[j] += h[j]
        p2[j] -= h[j]
        g.append((np.asarray(f(p1)) - np.asarray(f(p2))) / (2 * h[j]))
    return np.stack(g, axis=-1)


def propaga_fit(fit, funzione):
    nomi = fit.param_names

    def f(v):
        return funzione(**dict(zip(nomi, v)))

    val = f(fit.valori)
    g = gradiente(f, fit.valori, fit.errori)
    var = float(g @ np.asarray(fit.pcov) @ g)
    return float(val), math.sqrt(max(var, 0.0))


def parametri_ufloat(fit):
    from uncertainties import correlated_values
    vals = correlated_values(fit.valori, np.asarray(fit.pcov))
    return dict(zip(fit.param_names, vals))


def confronta_parametro(fit, nome, valore_atteso, errore_atteso=0.0, **kw):
    v, e = fit.fit_result[nome]
    return Tstudent(v, valore_atteso, e, errore_atteso, val1_name=f"{nome} (fit)",
                    val2_name="atteso", **kw)


def soglia_da_fit(fit_sotto, fit_laser, a="a", b="b"):
    a1, b1 = fit_sotto.fit_result[a][0], fit_sotto.fit_result[b][0]
    a2, b2 = fit_laser.fit_result[a][0], fit_laser.fit_result[b][0]
    x = (b1 - b2) / (a2 - a1)
    i1 = [fit_sotto.param_names.index(a), fit_sotto.param_names.index(b)]
    i2 = [fit_laser.param_names.index(a), fit_laser.param_names.index(b)]
    c1 = np.asarray(fit_sotto.pcov)[np.ix_(i1, i1)]
    c2 = np.asarray(fit_laser.pcov)[np.ix_(i2, i2)]
    J = np.array([x, 1.0]) / (a2 - a1)
    return x, math.sqrt(J @ c1 @ J + J @ c2 @ J)


class FitBomberone2(_RisultatoFit):
    def __init__(self, model_func, data_arrays, initial_params, fit_method="LeastSquares",
                 xlabel="x", ylabel="y", title="Risultati del fit", limiti=None, fissi=None):
        valid = ["LeastSquares", "Chi2", "Scipy", "ODR"]
        if fit_method not in valid:
            raise ValueError(f"Metodo di fit '{fit_method}' non valido. Scegliere tra: {valid}")
        if not callable(model_func):
            raise TypeError("model_func deve essere una funzione.")
        if not isinstance(data_arrays, dict) or not isinstance(initial_params, dict):
            raise TypeError("data_arrays e initial_params devono essere dizionari.")
        self.model, self.fit_method = model_func, fit_method
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        self.x = np.asarray(data_arrays["x"], dtype=float)
        self.y = np.asarray(data_arrays["y"], dtype=float)
        self.sigma_y = np.asarray(data_arrays.get("sigma_y", np.ones_like(self.y)), dtype=float)
        if "sigma_x" in data_arrays:
            self.sigma_x = np.asarray(data_arrays["sigma_x"], dtype=float)
        elif fit_method == "ODR":
            print("Attenzione: sigma_x non fornito per ODR, assunto nullo.")
            self.sigma_x = np.zeros_like(self.x)
        else:
            self.sigma_x = None
        nomi = list(inspect.signature(model_func).parameters)
        if len(nomi) < 2:
            raise ValueError("Il modello deve avere x e almeno un parametro.")
        self.param_names = nomi[1:]
        self.initial_params = initial_params
        self.limiti = limiti or {}
        self.fissi = list(fissi or [])

        self.fit_result: Any = None
        self.pcov: Any = None
        self.chi2_val: Any = None
        self.dof: Any = None
        self.p_value: Any = None
        self.is_fit_valid = False
        self.odr_output: Any = None
        self.m: Any = None
        self.scipy_popt: Any = None
        self.scipy_pcov: Any = None
        self._validate_inputs()

    @property
    def ndof_tot(self):
        return self.dof

    def _validate_inputs(self):
        if not (len(self.x) == len(self.y) == len(self.sigma_y)):
            raise ValueError("x, y e sigma_y devono avere la stessa lunghezza.")
        if self.sigma_x is not None and len(self.x) != len(self.sigma_x):
            raise ValueError("x e sigma_x devono avere la stessa lunghezza.")
        if np.any(self.sigma_y <= 0):
            print("Attenzione: sigma_y contiene valori <= 0 (quei punti sono ignorati nel chi2).")
        mancanti = set(self.param_names) - set(self.initial_params)
        extra = set(self.initial_params) - set(self.param_names)
        if mancanti:
            raise ValueError(f"Parametri iniziali mancanti: {mancanti}")
        if extra:
            raise ValueError(f"Parametri iniziali in piu': {extra}")

    def _n_liberi(self):
        return len(self.param_names) - len(self.fissi)

    def _chi2_func_wrapper(self, *args):
        y_model = self.model(self.x, *args)
        ok = self.sigma_y > 0
        return float(np.sum(((self.y[ok] - y_model[ok]) / self.sigma_y[ok]) ** 2))

    def _configura_minuit(self):
        for k, v in self.limiti.items():
            self.m.limits[k] = v
        for k in self.fissi:
            self.m.fixed[k] = True

    def _fit_least_squares(self):
        ok = self.sigma_y > 0
        cost = LeastSquares(self.x[ok], self.y[ok], self.sigma_y[ok], self.model)
        self.m = Minuit(cost, **self.initial_params)
        self._configura_minuit()
        self.m.migrad()
        self.m.hesse()
        self._da_minuit()

    def _fit_chi2(self):
        init = [self.initial_params[n] for n in self.param_names]
        self.m = Minuit(self._chi2_func_wrapper, *init, name=self.param_names)
        self.m.errordef = Minuit.LEAST_SQUARES
        self._configura_minuit()
        self.m.migrad()
        self.m.hesse()
        self._da_minuit()

    def _da_minuit(self):
        self.is_fit_valid = bool(self.m.valid)
        if not self.is_fit_valid:
            print("Attenzione: Minuit non ha trovato un minimo valido.")
        self.fit_result = {n: (self.m.values[n], 0.0 if self.m.fixed[n] else self.m.errors[n])
                           for n in self.param_names}
        self.pcov = np.array(self.m.covariance)
        self.chi2_val = float(self.m.fval)
        self.dof = int(np.sum(self.sigma_y > 0)) - self._n_liberi()
        self.p_value = float(chi2.sf(self.chi2_val, self.dof)) if self.dof > 0 else np.nan

    def _fit_scipy(self):
        if self.fissi or self.limiti:
            print("Nota: limiti e parametri fissi sono usati solo con LeastSquares e Chi2.")
        init = [self.initial_params[n] for n in self.param_names]
        self.scipy_popt, self.scipy_pcov = optimize.curve_fit(
            self.model, self.x, self.y, p0=init, sigma=self.sigma_y, absolute_sigma=True)
        self.pcov = np.asarray(self.scipy_pcov)
        err = np.sqrt(np.diag(self.pcov))
        self.fit_result = {n: (v, e) for n, v, e in zip(self.param_names, self.scipy_popt, err)}
        self.chi2_val = self._chi2_func_wrapper(*self.scipy_popt)
        self.dof = int(np.sum(self.sigma_y > 0)) - len(self.param_names)
        self.p_value = float(chi2.sf(self.chi2_val, self.dof)) if self.dof > 0 else np.nan
        self.is_fit_valid = bool(np.all(np.isfinite(self.pcov)))

    def _fit_odr(self):
        beta0 = [self.initial_params[n] for n in self.param_names]
        modello = Model(lambda B, x: self.model(x, *B))
        if np.any(self.sigma_x > 0):
            sx = np.where(self.sigma_x > 0, self.sigma_x, 1e-6 * np.min(self.sigma_x[self.sigma_x > 0]))
            odr = ODR(RealData(self.x, self.y, sx=sx, sy=self.sigma_y), modello, beta0=beta0)
        else:
            odr = ODR(RealData(self.x, self.y, sy=self.sigma_y), modello, beta0=beta0)
            odr.set_job(fit_type=2)
        self.odr_output = odr.run()
        if self.odr_output.info not in (1, 2, 3):
            print(f"ODR non convergente (info = {self.odr_output.info}: {self.odr_output.stopreason})")
            self._handle_fit_failure()
            return
        self.pcov = np.asarray(self.odr_output.cov_beta)
        err = np.sqrt(np.diag(self.pcov))
        self.fit_result = {n: (v, e) for n, v, e in zip(self.param_names, self.odr_output.beta, err)}
        self.chi2_val = float(self.odr_output.sum_square)
        self.dof = len(self.x) - len(self.param_names)
        self.p_value = float(chi2.sf(self.chi2_val, self.dof)) if self.dof > 0 else np.nan
        self.is_fit_valid = True

    def _handle_fit_failure(self):
        self.is_fit_valid = False
        self.fit_result = {n: (self.initial_params[n], np.nan) for n in self.param_names}
        self.pcov = None
        self.chi2_val, self.p_value = np.nan, np.nan
        self.dof = len(self.x) - len(self.param_names)

    def perform_fit(self, verbose=True, silent=None):
        if silent is not None:
            verbose = not silent
        if verbose:
            print(f"--- Fit con metodo {self.fit_method}: {self.title} ---")
        try:
            {"LeastSquares": self._fit_least_squares, "Chi2": self._fit_chi2,
             "Scipy": self._fit_scipy, "ODR": self._fit_odr}[self.fit_method]()
        except Exception as e:
            print(f"Errore nel fit ({self.fit_method}): {type(e).__name__}: {e}")
            self._handle_fit_failure()
        if verbose:
            print("Fit completato." if self.is_fit_valid else "Avviso: fit non valido.")
        return self

    def print_results(self):
        if self.fit_result is None:
            print("Nessun risultato: eseguire perform_fit().")
            return self
        print(f"\n--- Risultati del fit ({self.fit_method}): {self.title} ---")
        print(f"Fit valido: {'si' if self.is_fit_valid else 'no'}")
        for n in self.param_names:
            v, e = self.fit_result[n]
            print(f"  {n} = {formatta_misura(v, e)}" + ("  (fissato)" if n in self.fissi else ""))
        if self.chi2_val is not None and np.isfinite(self.chi2_val) and self.dof and self.dof > 0:
            print(f"  chi2/ndf = {self.chi2_val:.2f}/{self.dof} = {self.chi2_val/self.dof:.2f}, "
                  f"p-value = {self.p_value:.4f}")
        return self

    @property
    def residui(self):
        return (self.y - self.model(self.x, *self.valori)) / self.sigma_y

    def calculate_confidence_band(self, x_points, num_sigma=1):
        if not self.is_fit_valid or self.pcov is None or np.all(np.isnan(self.pcov)):
            print("Fit non valido o covarianza non disponibile: banda non calcolabile.")
            return None, None
        x_points = np.asarray(x_points, dtype=float)
        y = self.model(x_points, *self.valori)
        G = gradiente(lambda p: self.model(x_points, *p), self.valori, self.errori)
        var = np.einsum("ij,jk,ik->i", np.atleast_2d(G), self.pcov, np.atleast_2d(G))
        return y, num_sigma * np.sqrt(np.clip(var, 0, None))

    def _get_info_box_coords(self, position="upper left", pad=0.05):
        return _coord_box(position, pad)

    def plot_results(self, title_fontsize=14, label_fontsize=12, info_box_pos="upper right",
                     log_scale_y=False, log_scale_x=False, plot_confidence_band=False,
                     confidence_sigma_level=1, ylim=None, xlim=None, residui=False,
                     scala_x=1.0, scala_y=1.0, mostra=True, ax=None, dense_grid=False,
                     info_box_fontsize=9, show_residuals=None):
        if self.fit_result is None:
            print("Nessun risultato: eseguire perform_fit().")
            return None, None
        if show_residuals is not None:
            residui = show_residuals
        esterno = ax is not None
        with stile():
            if esterno:
                fig, axr = ax.figure, None
            elif residui:
                fig, (ax, axr) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, height_ratios=[4, 1],
                                              layout="constrained")
            else:
                fig, ax = plt.subplots(figsize=(10, 7))
                axr = None
            sx = self.sigma_x if (self.sigma_x is not None and np.any(self.sigma_x > 0)) else None
            ax.errorbar(self.x * scala_x, self.y * scala_y, yerr=self.sigma_y * scala_y,
                        xerr=None if sx is None else sx * scala_x, fmt="o", label="Dati", markersize=5,
                        capsize=3, elinewidth=1, markeredgecolor="k", zorder=10)
            xmin, xmax = np.min(self.x), np.max(self.x)
            if log_scale_x and xmin > 0:
                xf = np.logspace(np.log10(xmin * 0.95), np.log10(xmax * 1.05), 400)
            else:
                r = (xmax - xmin) or 1.0
                xf = np.linspace(xmin - 0.05 * r, xmax + 0.05 * r, 400)
            ax.plot(xf * scala_x, self.model(xf, *self.valori) * scala_y, color="crimson",
                    label=f"Fit ({self.fit_method})", lw=1.5, zorder=5)
            if plot_confidence_band:
                yb, dyb = self.calculate_confidence_band(xf, confidence_sigma_level)
                if yb is not None:
                    ax.fill_between(xf * scala_x, (yb - dyb) * scala_y, (yb + dyb) * scala_y,
                                    color="salmon", alpha=0.35,
                                    label=rf"Banda conf. ({confidence_sigma_level}$\sigma$)")
            righe = [_riga_box(n, *self.fit_result[n]) for n in self.param_names]
            if self.chi2_val is not None and np.isfinite(self.chi2_val) and self.dof and self.dof > 0:
                righe += [rf"$\chi^2/N_{{dof}} = {self.chi2_val:.1f}/{self.dof}$",
                          rf"$p$-value $= {self.p_value:.3f}$"]
            if not self.is_fit_valid:
                righe.append("Fit non valido!")
            bc = _coord_box(info_box_pos)
            ax.annotate("\n".join(righe), xy=bc["xy"], xycoords="axes fraction", va=bc["va"], ha=bc["ha"],
                        fontsize=info_box_fontsize,
                        bbox=dict(boxstyle="round,pad=0.5", fc="aliceblue", alpha=0.9, ec="grey"))
            ax.set_ylabel(self.ylabel, fontsize=label_fontsize)
            ax.set_title(self.title, fontsize=title_fontsize, pad=12)
            if log_scale_y:
                ax.set_yscale("log")
            if log_scale_x:
                ax.set_xscale("log")
            _griglia(ax, dense_grid)
            ax.legend(fontsize=9, loc="best")
            if ylim is not None:
                ax.set_ylim(ylim)
            if xlim is not None:
                ax.set_xlim(xlim)
            if axr is not None:
                ok = self.sigma_y > 0
                res = np.full_like(self.y, np.nan)
                res[ok] = self.residui[ok]
                _pannello_pull(axr, self.x * scala_x, res, "Residui\n$(y-f)/\\sigma$", bordo=True)
                axr.set_xlabel(self.xlabel, fontsize=label_fontsize)
                if log_scale_x:
                    axr.set_xscale("log")
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(self.xlabel, fontsize=label_fontsize)
                if not esterno:
                    fig.tight_layout()
            if mostra and not esterno:
                plt.show()
        return fig, ((ax, axr) if axr is not None else ax)


FitBomberone3 = FitBomberone2


def pannello_fit(fits, ncols=2, figsize=None, mostra=True, **kw):
    n = len(fits)
    nrows = int(np.ceil(n / ncols))
    with stile():
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (6.5 * ncols, 4.5 * nrows), squeeze=False)
        axes = axes.ravel()
        for f, ax in zip(fits, axes):
            f.plot_results(ax=ax, **kw)
        for ax in axes[n:]:
            ax.axis("off")
        fig.tight_layout()
        if mostra:
            plt.show()
    return fig, axes


_LIMITI_DEFAULT = {"sigma": (0.0, None), "tau": (0.0, None), "Area": (0.0, None),
                   "A_": (0.0, None), "N": (0.0, None)}


def _limiti_per_nome(nomi, limiti_utente):
    lim = {}
    for p in nomi:
        for pref, v in _LIMITI_DEFAULT.items():
            if p == pref or (pref in ("sigma", "A_") and p.startswith(pref)) or p.startswith(pref + "_"):
                lim[p] = v
    lim.update(limiti_utente or {})
    return {k: v for k, v in lim.items() if k in nomi}


class FitLikelihoodBomberone(_RisultatoFit):
    def __init__(self, canali, conteggi, modello_cdf, modello_pdf, initial_params,
                 xlabel="Canali ADC", ylabel="Conteggi", title="Fit Likelihood Binnata",
                 bin_edges=None, limiti=None, fissi=None, statistica="baker-cousins"):
        self.x = np.asarray(canali, dtype=float)
        self.y = np.asarray(conteggi, dtype=float)
        self.modello_cdf, self.modello_pdf = modello_cdf, modello_pdf
        self.initial_params = initial_params
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        if bin_edges is None:
            step = self.x[1] - self.x[0]
            if not np.allclose(np.diff(self.x), step, rtol=1e-6, atol=0):
                raise ValueError("Bin non uniformi: passate bin_edges esplicitamente.")
            self.bin_edges = np.append(self.x - step / 2, self.x[-1] + step / 2)
        else:
            self.bin_edges = np.asarray(bin_edges, dtype=float)
            if len(self.bin_edges) != len(self.x) + 1:
                raise ValueError(f"bin_edges deve avere len(canali)+1 elementi: ricevuti "
                                 f"{len(self.bin_edges)} bordi per {len(self.x)} centri.")
        self.param_names = list(initial_params)
        self.limiti = _limiti_per_nome(self.param_names, limiti)
        self.fissi = list(fissi) if fissi is not None else [p for p in ("x0",) if p in initial_params]
        if statistica not in ("baker-cousins", "pearson"):
            raise ValueError("statistica: 'baker-cousins' oppure 'pearson'")
        self.statistica = statistica

        self.minuit: Any = None
        self.fit_result: Any = None
        self.pcov: Any = None
        self.is_fit_valid = False
        self.chi2_val: Any = None
        self.chi2_pearson: Any = None
        self.chi2_bc: Any = None
        self.ndof: Any = None
        self.chi2_reduced: Any = None
        self.p_value: Any = None
        self.expected_counts: Any = None

    @property
    def ndof_tot(self):
        return self.ndof

    def perform_fit(self, silent=False):
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf) if silent else contextlib.nullcontext()):
            cost = ExtendedBinnedNLL(self.y, self.bin_edges, self.modello_cdf)
            self.minuit = Minuit(cost, **self.initial_params)
            self.param_names = list(self.minuit.parameters)
            for k, v in self.limiti.items():
                self.minuit.limits[k] = v
            for k in self.fissi:
                self.minuit.fixed[k] = True
            self.minuit.migrad()
            valido = self.minuit.valid
            self.minuit.hesse()
            self.is_fit_valid = bool(valido)
            self.fit_result = {p: (self.minuit.values[p], 0.0 if self.minuit.fixed[p] else self.minuit.errors[p])
                               for p in self.param_names}
            self.pcov = np.array(self.minuit.covariance)
            if self.is_fit_valid:
                self.calculate_fit_statistics()
                self.print_results()
            else:
                print("ATTENZIONE: il fit non ha raggiunto un minimo valido.")
        return self

    def calculate_fit_statistics(self):
        self.expected_counts = np.diff(self.modello_cdf(self.bin_edges, **self.parametri()))
        O, E = self.y, self.expected_counts
        n_liberi = self.minuit.nfit
        with np.errstate(divide="ignore", invalid="ignore"):
            termini = 2 * (E - O + np.where(O > 0, O * np.log(O / E), 0.0))
        self.chi2_bc = float(np.sum(termini))
        ok = E > 0
        self.chi2_pearson = float(np.sum((O[ok] - E[ok]) ** 2 / E[ok]))
        if self.statistica == "pearson":
            self.chi2_val, self.ndof = self.chi2_pearson, int(ok.sum()) - n_liberi
        else:
            self.chi2_val, self.ndof = self.chi2_bc, len(O) - n_liberi
        self.chi2_reduced = self.chi2_val / self.ndof if self.ndof > 0 else np.inf
        self.p_value = float(chi2.sf(self.chi2_val, self.ndof)) if self.ndof > 0 else np.nan
        if np.any(E[ok] < 5) and self.statistica == "pearson":
            print("Nota: ci sono bin con meno di 5 conteggi attesi: il chi2 di Pearson e' distorto, "
                  "preferite statistica='baker-cousins'.")

    def print_results(self):
        print("=" * 60)
        print(f" RISULTATI FIT LIKELIHOOD: {self.title}")
        print("=" * 60)
        for p, (v, err) in self.fit_result.items():
            print(f"{p:>10} = {formatta_misura(v, err)}" + ("  (fissato)" if p in self.fissi else ""))
        print("-" * 60)
        print(f"chi2 ({self.statistica}) / ndof = {self.chi2_val:.2f} / {self.ndof} = {self.chi2_reduced:.2f}")
        print(f"p-value = {self.p_value:.4g}   (Pearson: {self.chi2_pearson:.2f})")
        print("=" * 60)

    def _get_info_box_coords(self, position="upper right", pad=0.05):
        return _coord_box(position, pad)

    def plot_results(self, show_hist=True, info_box_pos="upper right", componenti=None,
                     ylim=None, xlim=None, log_y=False, mostra=True, ax=None, dense_grid=False,
                     info_box_fontsize=9):
        if not self.is_fit_valid:
            print("ATTENZIONE: eseguite prima un fit valido!")
            return None, None
        colori = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#bcbd22"]
        esterno = ax is not None
        with stile():
            if esterno:
                fig, ax1, ax2 = ax.figure, ax, None
            else:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[4, 1],
                                               layout="constrained")
            if show_hist:
                ey = np.sqrt(np.where(self.y > 0, self.y, 1.0))
                ax1.errorbar(self.x, self.y, yerr=ey, fmt="o", color="#333333", markersize=3,
                             lw=0.8, capsize=2, capthick=0.8, label="Dati", zorder=3)
            xf = np.linspace(self.bin_edges[0], self.bin_edges[-1], 2000)
            i_bin = np.clip(np.searchsorted(self.bin_edges, xf, side="right") - 1, 0, len(self.x) - 1)
            larg_f = np.diff(self.bin_edges)[i_bin]
            ax1.plot(xf, self.modello_pdf(xf, **self.parametri()) * larg_f, color="#c0392b", lw=2.2,
                     ls="--", dashes=(6, 2), label="Fit (likelihood estesa)", zorder=4)
            for i, (lab, f) in enumerate(componenti or []):
                ax1.plot(xf, f(xf, **self.parametri()) * larg_f, color=colori[i % len(colori)], lw=1.8,
                         ls="--", dashes=(4, 3), label=lab, alpha=0.85, zorder=2)
            ax1.set_ylabel(self.ylabel, fontsize=12)
            ax1.set_title(self.title, fontsize=13, pad=8)
            ax1.legend(framealpha=0.92, fontsize=9, loc="upper left")
            if log_y:
                ax1.set_yscale("log")
            _griglia(ax1, dense_grid)
            testo = (rf"$\chi^2/n_{{\mathrm{{dof}}}} = {self.chi2_val:.1f}/{self.ndof}$ ({self.statistica})" + "\n"
                     + rf"$p$-value $= {self.p_value:.3f}$" + "\n\n"
                     + "\n".join(_riga_box(p, v, e) for p, (v, e) in self.fit_result.items()))
            bc = _coord_box(info_box_pos)
            ax1.annotate(testo, xy=bc["xy"], xycoords="axes fraction", va=bc["va"], ha=bc["ha"],
                         fontsize=info_box_fontsize,
                         bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.93, ec="#aaaaaa", lw=0.8))
            if ax2 is not None:
                E = np.where(self.expected_counts > 0, self.expected_counts, 1.0)
                _pannello_pull(ax2, self.x, (self.y - self.expected_counts) / np.sqrt(E), "Pull")
                ax2.set_xlabel(self.xlabel, fontsize=12)
                ax1.tick_params(labelbottom=False)
            else:
                ax1.set_xlabel(self.xlabel, fontsize=12)
            if ylim is not None:
                ax1.set_ylim(ylim)
            if xlim is not None:
                ax1.set_xlim(xlim)
            if mostra and not esterno:
                plt.show()
        return fig, (ax1, ax2)


class FitLikelihoodNonBinnata(_RisultatoFit):
    def __init__(self, dati, modello_pdf, initial_params, bins=50, range=None,
                 xlabel="x", ylabel="Conteggi", title="Fit likelihood non binnata",
                 limiti=None, fissi=None):
        self.dati = np.asarray(dati, dtype=float)
        self.modello_pdf = modello_pdf
        self.initial_params = initial_params
        self.param_names = list(initial_params)
        self.limiti = _limiti_per_nome(self.param_names, limiti)
        self.fissi = list(fissi or [])
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        self.y, self.bin_edges = np.histogram(self.dati, bins=bins, range=range)
        self.x = 0.5 * (self.bin_edges[1:] + self.bin_edges[:-1])
        self.minuit: Any = None
        self.fit_result: Any = None
        self.pcov: Any = None
        self.is_fit_valid = False
        self.chi2_val: Any = None
        self.ndof: Any = None
        self.p_value: Any = None
        self.expected_counts: Any = None

    @property
    def ndof_tot(self):
        return self.ndof

    def perform_fit(self, silent=False):
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf) if silent else contextlib.nullcontext()):
            self.minuit = Minuit(UnbinnedNLL(self.dati, self.modello_pdf), **self.initial_params)
            self.param_names = list(self.minuit.parameters)
            for k, v in self.limiti.items():
                self.minuit.limits[k] = v
            for k in self.fissi:
                self.minuit.fixed[k] = True
            self.minuit.migrad()
            self.minuit.hesse()
            self.is_fit_valid = bool(self.minuit.valid)
            self.fit_result = {p: (self.minuit.values[p], 0.0 if self.minuit.fixed[p] else self.minuit.errors[p])
                               for p in self.param_names}
            self.pcov = np.array(self.minuit.covariance)
            self._bonta()
            print(f"--- {self.title}: {'valido' if self.is_fit_valid else 'NON valido'} ---")
            for p, (v, e) in self.fit_result.items():
                print(f"  {p} = {formatta_misura(v, e)}")
            print(f"  chi2 sull'istogramma (approssimato) = {self.chi2_val:.1f}/{self.ndof}, p = {self.p_value:.3f}")
        return self

    def _bonta(self):
        n = len(self.dati)
        E = []
        for a, b in zip(self.bin_edges[:-1], self.bin_edges[1:]):
            xs = np.linspace(a, b, 21)
            E.append(n * simpson(self.modello_pdf(xs, **self.parametri()), x=xs))
        E = np.asarray(E)
        O = self.y
        with np.errstate(divide="ignore", invalid="ignore"):
            self.chi2_val = float(np.sum(2 * (E - O + np.where(O > 0, O * np.log(O / E), 0.0))))
        self.expected_counts = E
        self.ndof = len(O) - self.minuit.nfit
        self.p_value = float(chi2.sf(self.chi2_val, self.ndof)) if self.ndof > 0 else np.nan

    def plot_results(self, info_box_pos="upper right", log_y=False, mostra=True, ax=None,
                     dense_grid=False, info_box_fontsize=9):
        esterno = ax is not None
        with stile():
            if esterno:
                fig, ax1, ax2 = ax.figure, ax, None
            else:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[4, 1],
                                               layout="constrained")
            ax1.errorbar(self.x, self.y, yerr=np.sqrt(np.where(self.y > 0, self.y, 1)), fmt="o",
                         color="#333333", ms=3, capsize=2, capthick=0.8, label="Dati")
            xf = np.linspace(self.bin_edges[0], self.bin_edges[-1], 1000)
            i_bin = np.clip(np.searchsorted(self.bin_edges, xf, side="right") - 1, 0, len(self.x) - 1)
            ax1.plot(xf, len(self.dati) * np.diff(self.bin_edges)[i_bin] * self.modello_pdf(xf, **self.parametri()),
                     color="#c0392b", lw=2.2, ls="--", dashes=(6, 2), label="Fit (non binnato)")
            testo = "\n".join(_riga_box(p, v, e) for p, (v, e) in self.fit_result.items())
            testo += "\n" + rf"$\chi^2/n_{{\mathrm{{dof}}}} \approx {self.chi2_val:.1f}/{self.ndof}$"
            bc = _coord_box(info_box_pos)
            ax1.annotate(testo, xy=bc["xy"], xycoords="axes fraction", va=bc["va"], ha=bc["ha"],
                         fontsize=info_box_fontsize,
                         bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.93, ec="#aaaaaa", lw=0.8))
            ax1.set_ylabel(self.ylabel)
            ax1.set_title(self.title)
            ax1.legend(loc="upper left", fontsize=9)
            if log_y:
                ax1.set_yscale("log")
            _griglia(ax1, dense_grid)
            if ax2 is not None:
                E = np.where(self.expected_counts > 0, self.expected_counts, 1.0)
                _pannello_pull(ax2, self.x, (self.y - self.expected_counts) / np.sqrt(E), "Pull")
                ax2.set_xlabel(self.xlabel)
                ax1.tick_params(labelbottom=False)
            else:
                ax1.set_xlabel(self.xlabel)
            if mostra and not esterno:
                plt.show()
        return fig, (ax1, ax2)


def fit(modello, x, y, sigma, p0, **kw):
    p, cov = optimize.curve_fit(modello, x, y, p0=p0, sigma=sigma, absolute_sigma=True, **kw)
    res = (y - modello(x, *p)) / sigma
    c2, ndf = float(np.sum(res ** 2)), len(x) - len(p)
    return dict(p=p, err=np.sqrt(np.diag(cov)), cov=cov, chi2=c2, ndf=ndf,
                pvalue=float(stats.chi2.sf(c2, ndf)), residui=res)


def soglia_laser(v, s, err, sotto, frazione=(0.10, 0.80)):
    v, s, err = (np.asarray(a, dtype=float) for a in (v, s, err))
    m_sotto = (v >= min(sotto)) & (v <= max(sotto))
    base = np.median(s[m_sotto]) if m_sotto.any() else 0.0
    sat = s[np.argmax(np.abs(s - base))]
    lo, hi = base + frazione[0] * (sat - base), base + frazione[1] * (sat - base)
    m_laser = (s - lo) * (s - hi) <= 0
    if m_sotto.sum() < 3 or m_laser.sum() < 3:
        raise ValueError(f"Servono almeno 3 punti per retta: {m_sotto.sum()} nell'intervallo 'sotto' "
                         f"{sotto}, {m_laser.sum()} nel tratto laser. Controllate 'sotto' sul grafico.")
    (a1, b1), c1 = np.polyfit(v[m_sotto], s[m_sotto], 1, w=1 / err[m_sotto], cov="unscaled")
    (a2, b2), c2 = np.polyfit(v[m_laser], s[m_laser], 1, w=1 / err[m_laser], cov="unscaled")
    vth = (b1 - b2) / (a2 - a1)
    J = np.array([vth, 1.0]) / (a2 - a1)
    return vth, float(np.sqrt(J @ c1 @ J + J @ c2 @ J)), (a1, b1), (a2, b2)


def soglia_laser_fit(v, s, err, sotto, frazione=(0.10, 0.80), metodo="LeastSquares", grafico=True):
    v, s, err = (np.asarray(a, dtype=float) for a in (v, s, err))
    vth0, _, (a1, b1), (a2, b2) = soglia_laser(v, s, err, sotto, frazione)
    m_sotto = (v >= min(sotto)) & (v <= max(sotto))
    base = np.median(s[m_sotto])
    sat = s[np.argmax(np.abs(s - base))]
    lo, hi = base + frazione[0] * (sat - base), base + frazione[1] * (sat - base)
    m_laser = (s - lo) * (s - hi) <= 0
    F1 = FitBomberone2(retta, dict(x=v[m_sotto], y=s[m_sotto], sigma_y=err[m_sotto]), dict(a=a1, b=b1),
                       metodo, title="sotto soglia").perform_fit(verbose=False)
    F2 = FitBomberone2(retta, dict(x=v[m_laser], y=s[m_laser], sigma_y=err[m_laser]), dict(a=a2, b=b2),
                       metodo, title="regime laser").perform_fit(verbose=False)
    vth, evth = soglia_da_fit(F1, F2)
    if grafico:
        from uomo_lucertola_graph import plot_curva_LV
        plot_curva_LV(v, s, err, soglia=(vth, evth, (F1.valori[0], F1.valori[1]), (F2.valori[0], F2.valori[1])))
    return vth, evth, F1, F2


def gaussiana(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def pseudo_voigt(x, A, mu, sigma, eta):
    z = ((x - mu) / sigma) ** 2
    return A * ((1 - eta) * np.exp(-0.5 * z) + eta / (1 + z))


def cb_cdf(x, Area, mu, w, a, b):
    from scipy.stats import crystalball
    return Area * (1.0 - crystalball.cdf((mu - x) / abs(w), abs(a), 1.0 + b * b))


def cb_pdf(x, Area, mu, w, a, b):
    from scipy.stats import crystalball
    return Area * crystalball.pdf((mu - x) / abs(w), abs(a), 1.0 + b * b) / abs(w)


def campiona_pdf_reiezione(n_campioni, pdf_func, x_min, x_max, y_max, rng=None):
    rng = np.random.default_rng(rng)
    out = np.empty(n_campioni)
    mancanti = np.arange(n_campioni)
    while len(mancanti):
        xc = rng.uniform(x_min, x_max, len(mancanti))
        pc = pdf_func(xc)
        if np.any(pc > y_max):
            raise ValueError(f"La pdf supera y_max ({np.max(pc):.3g} > {y_max:.3g}): aumentate y_max.")
        ok = rng.uniform(0, y_max, len(mancanti)) <= pc
        out[mancanti[ok]] = xc[ok]
        mancanti = mancanti[~ok]
    return out


def noise_generator_uniform(x_true, y_true, sigma_x, sigma_y, rng=None):
    rng = np.random.default_rng(rng)
    y_true = np.asarray(y_true, dtype=float)
    a_y = np.asarray(sigma_y, dtype=float) * np.sqrt(3)
    y = y_true + rng.uniform(-a_y, a_y, size=len(y_true))
    x_true = np.asarray(x_true, dtype=float)
    if sigma_x is None or not np.any(np.asarray(sigma_x) > 0):
        return x_true.copy(), y
    a_x = np.asarray(sigma_x, dtype=float) * np.sqrt(3)
    return x_true + rng.uniform(-a_x, a_x, size=len(x_true)), y


def bootstrap_noise_generator(residui, rng=None):
    residui = np.asarray(residui, dtype=float)
    gen = np.random.default_rng(rng)

    def _generator(x_true, y_true, sigma_x, sigma_y):
        return np.asarray(x_true, float), np.asarray(y_true, float) + gen.choice(residui, size=len(y_true))
    return _generator


def _raccogli(fit_toy, nomi, valori, errori, chi2_lista):
    for n in nomi:
        v, e = fit_toy.fit_result[n]
        valori[n].append(v)
        errori[n].append(e)
    chi2_lista.append(fit_toy.chi2_val)


def _risultato_mc(true_params, valori, errori, chi2_lista, ndof, N, falliti):
    if falliti:
        print(f"Attenzione: {falliti}/{N} toy non convergenti esclusi ({100 * falliti / N:.1f}%).")
    return {"params_values": valori, "params_errors": errori, "chi2": np.array(chi2_lista),
            "true_params": true_params, "ndof": ndof, "n_successi": len(chi2_lista),
            "n_richiesti": N, "n_falliti": falliti}


def verifica_montecarlo(modello, x, sigma_x, sigma_y, N, true_params, fit_method="LeastSquares",
                        noise_generator=None, initial_params=None, initial_params_generator=None,
                        silent=True, seed=None, limiti=None, fissi=None):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    sigma_y = np.asarray(sigma_y, dtype=float)
    if noise_generator is None:
        def noise_generator(xa, ya, sx, sy):
            yr = ya + rng.normal(0, sy, size=len(ya))
            xr = xa + rng.normal(0, sx, size=len(xa)) if (sx is not None and np.any(np.asarray(sx) > 0)) else xa
            return xr, yr
    nomi = list(true_params)
    valori, errori, chi2_lista = {n: [] for n in nomi}, {n: [] for n in nomi}, []
    y_attesa = modello(x, **true_params)
    falliti, ndof = 0, len(x) - len(nomi) + len(fissi or [])
    buf = io.StringIO()
    with (contextlib.redirect_stdout(buf) if silent else contextlib.nullcontext()):
        for i in range(N):
            xr, yr = noise_generator(x, y_attesa, sigma_x, sigma_y)
            dati = {"x": xr, "y": yr, "sigma_y": sigma_y}
            if sigma_x is not None:
                dati["sigma_x"] = np.asarray(sigma_x, dtype=float)
            init = initial_params_generator(i) if initial_params_generator else (initial_params or true_params)
            F = FitBomberone2(modello, dati, dict(init), fit_method, title=f"Toy #{i + 1}",
                              limiti=limiti, fissi=fissi).perform_fit(verbose=False)
            if F.is_fit_valid:
                _raccogli(F, nomi, valori, errori, chi2_lista)
                ndof = F.dof
            else:
                falliti += 1
    return _risultato_mc(true_params, valori, errori, chi2_lista, ndof, N, falliti)


def verifica_montecarlo_binned(modello_cdf, modello_pdf, canali, true_params, N, initial_params=None,
                               initial_params_generator=None, silent=True, bin_edges=None, limiti=None,
                               fissi=None, statistica="baker-cousins", seed=None):
    rng = np.random.default_rng(seed)
    canali = np.asarray(canali, dtype=float)
    if bin_edges is None:
        step = canali[1] - canali[0]
        bin_edges = np.append(canali - step / 2, canali[-1] + step / 2)
    attesi = np.diff(modello_cdf(np.asarray(bin_edges, float), **true_params))
    if np.any(attesi < 0):
        raise ValueError("Conteggi attesi negativi: modello_cdf non e' monotona con questi true_params.")
    nomi = list(true_params)
    valori, errori, chi2_lista = {n: [] for n in nomi}, {n: [] for n in nomi}, []
    falliti, ndof = 0, None
    for i in range(N):
        init = initial_params_generator(i) if initial_params_generator else (initial_params or true_params)
        F = FitLikelihoodBomberone(canali, rng.poisson(attesi), modello_cdf, modello_pdf, dict(init),
                                   title=f"Toy #{i + 1}", bin_edges=bin_edges, limiti=limiti, fissi=fissi,
                                   statistica=statistica).perform_fit(silent=silent)
        if F.is_fit_valid:
            _raccogli(F, nomi, valori, errori, chi2_lista)
            ndof = F.ndof
        else:
            falliti += 1
    if ndof is None:
        ndof = len(canali) - len(nomi)
    return _risultato_mc(true_params, valori, errori, chi2_lista, ndof, N, falliti)


def verifica_montecarlo_nonbinnata(modello_pdf, true_params, n_eventi, N, x_min, x_max, y_max=None,
                                   initial_params=None, bins=50, limiti=None, fissi=None, seed=None):
    rng = np.random.default_rng(seed)
    pdf_vera = lambda x: modello_pdf(x, **true_params)
    if y_max is None:
        y_max = 1.2 * np.max(pdf_vera(np.linspace(x_min, x_max, 5001)))
    nomi = list(true_params)
    valori, errori, chi2_lista = {n: [] for n in nomi}, {n: [] for n in nomi}, []
    falliti, ndof = 0, bins - len(nomi)
    for i in range(N):
        dati = campiona_pdf_reiezione(n_eventi, pdf_vera, x_min, x_max, y_max, rng)
        F = FitLikelihoodNonBinnata(dati, modello_pdf, dict(initial_params or true_params), bins=bins,
                                    range=(x_min, x_max), limiti=limiti, fissi=fissi).perform_fit(silent=True)
        if F.is_fit_valid:
            _raccogli(F, nomi, valori, errori, chi2_lista)
            ndof = F.ndof
        else:
            falliti += 1
    chi2_lista = [np.nan] * len(chi2_lista)
    return _risultato_mc(true_params, valori, errori, chi2_lista, ndof, N, falliti)


def _parametri_liberi(mc):
    return [n for n in mc["true_params"] if np.any(np.asarray(mc["params_errors"][n]) > 0)]


def plot_montecarlo_results(mc_results, mostra=True):
    tp = mc_results["true_params"]
    print(f"Toy MC riusciti: {mc_results['n_successi']} / {mc_results['n_richiesti']}")
    if mc_results["n_successi"] == 0:
        return None, None
    nomi = _parametri_liberi(mc_results)
    for n in nomi:
        v = np.asarray(mc_results["params_values"][n])
        print(f"  {n}: vero = {tp[n]:.5g} | media dei toy = {v.mean():.5g} ± {v.std(ddof=1):.3g}")
    with stile():
        fig, axes = plt.subplots(1, len(nomi) + 1, figsize=(4.8 * (len(nomi) + 1), 4), squeeze=False)
        axes = axes.ravel()
        xg = np.linspace(-4, 4, 200)
        for ax, n in zip(axes, nomi):
            v, e = np.asarray(mc_results["params_values"][n]), np.asarray(mc_results["params_errors"][n])
            ok = e > 0
            pull = (v[ok] - tp[n]) / e[ok]
            ax.hist(pull, bins=30, color="skyblue", edgecolor="black", density=True)
            ax.plot(xg, norm.pdf(xg), "r--", label="N(0,1) attesa")
            ax.set_title(f"Pull di {n}\n" + rf"$\mu = {pull.mean():.2f},\ \sigma = {pull.std(ddof=1):.2f}$")
            ax.set_xlabel(f"pull ({n})")
            ax.legend(fontsize=8)
        ax = axes[-1]
        c2 = np.asarray(mc_results["chi2"], dtype=float)
        c2 = c2[np.isfinite(c2)]
        ndof = mc_results["ndof"]
        if len(c2):
            ax.hist(c2, bins=30, color="lightgreen", edgecolor="black", density=True)
            xc = np.linspace(max(0, c2.min() - 5), c2.max() + 5, 300)
            ax.plot(xc, chi2.pdf(xc, ndof), "r--", label=f"χ² con {ndof} gdl")
            ax.set_title(rf"$\chi^2$ (ndof = {ndof})" + f"\nmedia = {c2.mean():.2f}")
            ax.set_xlabel(r"$\chi^2$")
            ax.legend(fontsize=8)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "χ² non usato\n(fit non binnato)", ha="center", va="center")
        fig.tight_layout()
        if mostra:
            plt.show()
    return fig, axes


def validate_toy_montecarlo(mc_results, alpha=0.05):
    if mc_results["n_successi"] == 0:
        return {"error": "Nessun toy MC completato con successo."}
    tp = mc_results["true_params"]
    res = {"parameters": {}, "goodness_of_fit": {}, "alpha": alpha}
    for n in _parametri_liberi(mc_results):
        v, e = np.asarray(mc_results["params_values"][n]), np.asarray(mc_results["params_errors"][n])
        ok = e > 0
        v, e = v[ok], e[ok]
        k = len(v)
        if k < 3:
            continue
        r = {}
        m, s = v.mean(), v.std(ddof=1)
        tt = (m - tp[n]) / (s / np.sqrt(k)) if s > 0 else 0.0
        p = 2 * stats.t.sf(abs(tt), k - 1)
        r["mean_test"] = dict(desc="Bias media (attesa: valore vero)", val=m, err=s / np.sqrt(k),
                              p_value=p, reject_H0=p < alpha)
        pull = (v - tp[n]) / e
        mp, sp = pull.mean(), pull.std(ddof=1)
        tp_ = mp / (sp / np.sqrt(k)) if sp > 0 else 0.0
        p = 2 * stats.t.sf(abs(tp_), k - 1)
        r["pull_mean"] = dict(desc="Media pull (attesa: 0)", val=mp, err=sp / np.sqrt(k), p_value=p,
                              reject_H0=p < alpha)
        c = (k - 1) * sp ** 2
        p = 2 * min(stats.chi2.cdf(c, k - 1), stats.chi2.sf(c, k - 1))
        r["pull_variance"] = dict(desc="Varianza pull (attesa: 1)", val=sp ** 2, p_value=p, reject_H0=p < alpha)
        st, p = stats.shapiro(pull) if k <= 5000 else stats.kstest(pull, "norm")
        r["pull_normality"] = dict(desc=f"Normalita' pull ({'Shapiro-Wilk' if k <= 5000 else 'KS'})",
                                   stat=st, p_value=p, reject_H0=p < alpha)
        dentro = int(np.sum((v - e <= tp[n]) & (tp[n] <= v + e)))
        p = min(1.0, 2 * min(stats.binom.cdf(dentro, k, 0.6827), stats.binom.sf(dentro - 1, k, 0.6827)))
        r["coverage_1sigma"] = dict(desc="Copertura 1σ (attesa: 68.3%)", val=100 * dentro / k, p_value=p,
                                    reject_H0=p < alpha)
        res["parameters"][n] = r
    c2 = np.asarray(mc_results["chi2"], dtype=float)
    c2 = c2[np.isfinite(c2)]
    ndof, nt = mc_results["ndof"], len(c2)
    if nt == 0:
        return res
    z = (c2.mean() - ndof) / np.sqrt(2 * ndof / nt)
    p = 2 * norm.sf(abs(z))
    res["goodness_of_fit"]["chi2_mean"] = dict(desc=f"Media χ² (attesa: {ndof})", val=c2.mean(),
                                               p_value=p, reject_H0=p < alpha)
    st, p = stats.kstest(c2, "chi2", args=(ndof,))
    res["goodness_of_fit"]["chi2_dist"] = dict(desc="Distribuzione χ² (KS)", stat=st, p_value=p,
                                               reject_H0=p < alpha)
    return res


def print_validation_report(val_results):
    if "error" in val_results:
        print(val_results["error"])
        return
    print("=" * 72)
    print("   REPORT VALIDAZIONE TOY MONTE CARLO")
    print("=" * 72)

    def riga(chiave, d):
        stato = "❌ FALLITO" if d["reject_H0"] else "✅ PASSATO"
        if "val" in d and "err" in d:
            vs = f"valore {d['val']:.4g} ± {d['err']:.2g} |"
        elif chiave == "coverage_1sigma":
            vs = f"valore {d['val']:.1f}% |"
        elif "val" in d:
            vs = f"valore {d['val']:.4g} |"
        else:
            vs = ""
        print(f"{stato} | {d['desc']:<36} | {vs} p = {d['p_value']:.3e}")

    for n, tests in val_results["parameters"].items():
        print(f"\n[{n}]")
        print("-" * 72)
        for k, d in tests.items():
            riga(k, d)
    print("\n[BONTA' DEL FIT]")
    print("-" * 72)
    for k, d in val_results["goodness_of_fit"].items():
        riga(k, d)
    tutti = [d for t in val_results["parameters"].values() for d in t.values()]
    tutti += list(val_results["goodness_of_fit"].values())
    alpha = val_results.get("alpha", 0.05)
    print("-" * 72)
    print(f"{sum(d['reject_H0'] for d in tutti)} test falliti su {len(tutti)}; per puro caso se ne "
          f"aspettano in media {alpha * len(tutti):.1f} (alpha = {alpha}).")
    print("=" * 72)


def test_compatibilita(*args, **kwargs):
    return Tstudent(*args, **kwargs)


def istogramma(x, bins="fd", range=None):
    conteggi, bordi = np.histogram(np.asarray(x, dtype=float), bins=bins, range=range)
    return 0.5 * (bordi[1:] + bordi[:-1]), conteggi, bordi


def fit_gauss_istogramma(x, bins="fd", range=None, xlabel="x", title="Distribuzione", grafico=True):
    c, n, e = istogramma(x, bins, range)
    x = np.asarray(x, dtype=float)
    F = FitLikelihoodBomberone(c, n, gauss_estesa_cdf, gauss_estesa_pdf,
                               dict(N=float(len(x)), mu=float(x.mean()), sigma=float(x.std())),
                               xlabel=xlabel, title=title, bin_edges=e).perform_fit(silent=not grafico)
    if grafico and F.is_fit_valid:
        F.plot_results()
    return F


@contextlib.contextmanager
def stile():
    nome = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    with plt.style.context(nome), plt.rc_context({"axes.titlesize": 13, "axes.labelsize": 12,
                                                  "legend.fontsize": 9, "figure.dpi": 100}):
        yield


def _coord_box(position="upper right", pad=0.05):
    pos = {"upper left": {"xy": (pad, 1 - pad), "ha": "left", "va": "top"},
           "upper right": {"xy": (1 - pad, 1 - pad), "ha": "right", "va": "top"},
           "lower left": {"xy": (pad, pad), "ha": "left", "va": "bottom"},
           "lower right": {"xy": (1 - pad, pad), "ha": "right", "va": "bottom"},
           "center": {"xy": (0.5, 0.5), "ha": "center", "va": "center"}}
    if isinstance(position, (tuple, list)) and len(position) == 2:
        return {"xy": tuple(position), "ha": "center", "va": "center"}
    return pos.get(str(position).lower().replace("_", " "), pos["upper right"])


def _pannello_pull(ax, x, pull, etichetta, bordo=False):
    ax.axhspan(-1, 1, color="#f0c27f", alpha=0.35, zorder=0)
    ax.axhspan(-2, 2, color="#d4e8b0", alpha=0.25, zorder=0)
    ax.axhline(0, color="#c0392b", ls="--", lw=1.0, zorder=2)
    if bordo:
        ax.plot(x, pull, "o", color="#2980b9", ms=4, mec="k", mew=0.4, lw=0, zorder=3)
    else:
        ax.plot(x, pull, "o", color="#2980b9", ms=3, lw=0, zorder=3)
    ax.set_ylabel(etichetta, fontsize=10)
    ax.set_ylim(-4, 4)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.grid(True, ls=":", lw=0.6, alpha=0.7)


def _griglia(ax, fitta=False):
    from matplotlib.ticker import AutoMinorLocator
    if fitta:
        if ax.get_xscale() == "linear":
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        if ax.get_yscale() == "linear":
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax.grid(True, which="major", ls="-", lw=0.8, color="darkgray")
        ax.grid(True, which="minor", ls="--", lw=0.4, color="silver")
    else:
        ax.grid(True, which="major", ls="--", lw=0.5, color="grey")
        ax.grid(True, which="minor", ls=":", lw=0.3, color="lightgrey")
    ax.minorticks_on()


def _riga_box(nome, v, e):
    nome_tex = nome.replace("_", r"\_") if nome.count("_") > 1 else nome
    return f"${nome_tex} = {formatta_misura(v, e, latex=True)}$"




def nuova_cartella_run(base="dati", etichetta=""):
    nome = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{etichetta}" if etichetta else "")
    p = Path(base) / nome
    p.mkdir(parents=True, exist_ok=True)
    return p


def cartella_del_giorno(base="dati"):
    """base/misure_G_M_AAAA (es. dati/misure_2_12_2026): una cartella per ogni giorno di misura, creata se manca."""
    oggi = datetime.now()
    p = Path(base) / f"misure_{oggi.day}_{oggi.month}_{oggi.year}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def nuova_cartella_misura(etichetta, base="dati"):
    """Cartella di una misura dentro quella del giorno: base/misure_G_M_AAAA/AAAAMMGG_hhmmss_etichetta."""
    return nuova_cartella_run(cartella_del_giorno(base), etichetta)


def ha_file(cartella, nomi):
    """True se nella cartella c'e' almeno un file che corrisponde a uno dei nomi (anche con *)."""
    for nome in nomi:
        if len(list(Path(cartella).glob(nome))) > 0:
            return True
    return False


def ultima_cartella(schema, base="dati", contiene=()):
    """La misura piu' recente il cui nome corrisponde a schema (es. "*_impulsi_LV"), cercata in base e in
    tutte le sottocartelle. contiene: file (anche con *, es. "onde_*.npz") di cui almeno uno deve esserci:
    scarta le misure fallite, rimaste vuote.
    I nomi iniziano con AAAAMMGG_hhmmss, quindi il nome piu' grande e' la misura piu' recente."""
    if isinstance(contiene, str):
        contiene = (contiene,)
    candidate = []
    for p in Path(base).rglob(schema):
        if not p.is_dir():
            continue
        if contiene and not ha_file(p, contiene):
            continue
        candidate.append(p)
    if not candidate:
        raise FileNotFoundError(f"Nessuna cartella {schema} in {base}/ (o nelle sue sottocartelle)")
    return max(candidate, key=lambda p: p.name)


def salva_parametri(cartella, **parametri):
    def conv(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else repr(v)
    with open(Path(cartella) / "parametri.json", "w") as fh:
        json.dump({k: conv(v) for k, v in parametri.items()}, fh, indent=2, ensure_ascii=False)


def carica_riassunto(cartella):
    with open(Path(cartella) / "riassunto.csv") as fh:
        righe = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in righe]) for k in righe[0]}


def carica_onde(file):
    d = dict(np.load(file))
    for k in list(d):
        if k.startswith("finestra_"):
            d[k] = slice(int(d[k][0]), int(d[k][1]))
    return d