#!/usr/bin/env python3
"""
analisi_LV.py -- Lab QT: analisi delle misure *_LV (acquisizione_LV.py e acquisizione_impulsi.py).
Curva: media tra ripetizioni (errore s/sqrt(k)), fit della retta sopra soglia y = a (x - td), soglia td con
sistematico dalla scelta del tratto, confronto salita/discesa. Stabilita': deriva e tempo di assestamento.

Configurazione principale: ASSE_X ("programmata", "meta", "B", "corrente"), FRAZIONE (tratto del fit).
Uso: python analisi_LV.py [dati/.../<cartella>]   (senza argomento: la misura *_LV piu' recente)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
CARTELLA = None             # None: l'ultima misura *_LV in dati/ e sottocartelle (o quella passata da riga di comando)
ASSE_X = "programmata"      # "programmata" (|V_prog|), "meta" (|V_prog|/2), "B" (|V_B|), "corrente" (mA)
FRAZIONE = (0.20, 0.80)     # tratto lineare: tra il 20% e l'80% del massimo (esclude ginocchio e tetto)
FRAZIONI_SISTEMATICO = [(0.15, 0.75), (0.25, 0.85), (0.20, 0.70), (0.30, 0.80)]   # tratti alternativi
R_GENERATORE = 50.0         # ohm interni del generatore
I_SOGLIA_DATASHEET = 10.1   # mA a 25 °C, per il confronto con ASSE_X = "corrente"
# ============================================================================

NOME_ASSE = {"programmata": ("|V programmata|", "V"), "meta": ("|V programmata| / 2", "V"),
             "B": ("|V sul laser| (canale B)", "V"), "corrente": ("corrente nel diodo", "mA")}


# ---------------------------------------------------------- lettura dei dati
def trova_cartella():
    """Argomento da riga di comando, poi CARTELLA, altrimenti la misura *_LV piu' recente in dati/ (anche nelle sottocartelle)."""
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    if CARTELLA:
        return Path(CARTELLA)
    return lq.ultima_cartella("*_LV", contiene=("punti.csv", "stabilita.csv"))


def leggi_parametri(cartella):
    with open(cartella / "parametri.json") as fh:
        return json.load(fh)


# ------------------------------------------------ grandezze di ogni misura
def vfd_netto(dati, par):
    """Luce dovuta al laser: canale A meno la base misurata a laser spento subito prima."""
    if par.get("MISURA_BASE", False):
        return dati["V_A"] - dati["base_A"]
    return dati["V_A"]


def corrente_mA(dati):
    """I = (|V_prog| - |V_B|) / 50 ohm, in mA. Senza canale B esce nan."""
    return (dati["V_prog"].abs() - dati["V_B"].abs()) / R_GENERATORE * 1e3


# ----------------------------------------------------------------- riepilogo
def media_ed_errore(valori):
    """Media ed errore della media s/sqrt(k) tra le ripetizioni (errore nan se k = 1)."""
    valori = np.asarray(valori, dtype=float)
    valori = valori[np.isfinite(valori)]
    if len(valori) == 0:
        return np.nan, np.nan
    if len(valori) == 1:
        return valori[0], np.nan
    r = lq.riassunto(valori)
    return r["media"], r["err_media"]


def riepilogo(dati):
    """Una riga per (verso, tensione): le k ripetizioni dello stesso punto mediate insieme."""
    righe = []
    for (verso, v), gruppo in dati.groupby(["verso", "V_prog"], sort=False):
        V_A, err_V_A = media_ed_errore(gruppo["netto"])
        V_B, err_V_B = media_ed_errore(gruppo["V_B"])
        I, err_I = media_ed_errore(gruppo["I_mA"])
        righe.append(dict(verso=verso, V_prog=v, n=len(gruppo), n_saturi=int(gruppo["sat_A"].sum()),
                          V_A=V_A, err_V_A=err_V_A, std_campioni=gruppo["sV_A"].mean(),
                          V_B=V_B, err_V_B=err_V_B, I_mA=I, err_I_mA=err_I))
    return pd.DataFrame(righe).sort_values(["verso", "V_prog"], ascending=[True, False])


# ---------------------------------------------------------- dati per il fit
def asse_x(r):
    """x (sempre positivo, cresce con il pilotaggio) e il suo errore, secondo ASSE_X."""
    if ASSE_X in ("B", "corrente") and r["V_B"].isna().all():
        raise ValueError(f'ASSE_X = "{ASSE_X}" richiede il canale B, che in questa misura non c\'era')
    if ASSE_X == "programmata":
        return r["V_prog"].abs().to_numpy(), np.zeros(len(r))
    if ASSE_X == "meta":
        return r["V_prog"].abs().to_numpy() / 2, np.zeros(len(r))
    if ASSE_X == "B":
        return r["V_B"].abs().to_numpy(), r["err_V_B"].fillna(0).to_numpy()
    return r["I_mA"].to_numpy(), r["err_I_mA"].fillna(0).to_numpy()


def luce_positiva(y):
    """Il fit vuole la luce che cresce: se il segnale piu' grande e' negativo, cambio segno a tutto."""
    return y if y[np.argmax(np.abs(y))] > 0 else -y


def errori_y(r, verso):
    """Errore di ripetibilita'. Con una sola ripetizione non esiste: uso la sigma dei campioni e avviso."""
    e = r["err_V_A"].to_numpy()
    if np.isnan(e).any():
        print(f"[{verso}] ATTENZIONE: una sola ripetizione, uso la sigma dei campioni come errore. "
              "NON e' l'errore giusto: solo per prove")
        e = np.where(np.isnan(e), r["std_campioni"].to_numpy(), e)
    return e


def tratto_lineare(y, saturi, frazione):
    """Punti tra frazione[0] e frazione[1] del massimo, saturi esclusi."""
    y_max = y[~saturi].max()
    return (~saturi) & (y >= frazione[0] * y_max) & (y <= frazione[1] * y_max)


# ---------------------------------------------------------------------- fit
def valori_iniziali(x, y):
    """Retta veloce non pesata, solo per far partire il fit vero: y = a x + b -> td = -b/a."""
    a, b = np.polyfit(x, y, 1)
    return dict(a=a, td=-b / a)


def fit_soglia(x, xe, y, ye, sel, titolo=""):
    """Fit di y = a (x - td) (lq.retta_ritardo) sui punti sel.
    Se x ha un errore (canale B, corrente) uso ODR, che lo tiene in conto; altrimenti minimi quadrati."""
    if sel.sum() < 3:
        return None
    dati = dict(x=x[sel], y=y[sel], sigma_y=ye[sel])
    metodo = "LeastSquares"
    if xe[sel].any():
        dati["sigma_x"] = xe[sel]
        metodo = "ODR"
    nome_x, unita = NOME_ASSE[ASSE_X]
    F = lq.FitBomberone2(lq.retta_ritardo, dati, valori_iniziali(x[sel], y[sel]), metodo,
                         xlabel=f"{nome_x} ({unita})", ylabel="VFD netto (V)", title=titolo)
    return F.perform_fit(verbose=False)


def soglia(F):
    """(valore, errore) della soglia: e' il parametro td di lq.retta_ritardo."""
    return F.fit_result["td"]


def errore_sistematico(x, xe, y, ye, saturi, td):
    """Massima variazione della soglia rifacendo il fit sui tratti di FRAZIONI_SISTEMATICO."""
    variazioni = []
    for frazione in FRAZIONI_SISTEMATICO:
        F = fit_soglia(x, xe, y, ye, tratto_lineare(y, saturi, frazione))
        if F is not None and F.is_fit_valid:
            variazioni.append(abs(soglia(F)[0] - td))
    return max(variazioni) if variazioni else np.nan


# --------------------------------------------------------- uscita e grafici
def salva_grafico(fig, cartella, nome):
    """Salva il grafico come PNG nella cartella della misura."""
    fig.savefig(cartella / f"{nome}.png", dpi=150, bbox_inches="tight")


def stampa_risultato(verso, F, sist):
    td, err = soglia(F)
    unita = NOME_ASSE[ASSE_X][1]
    print(f"[{verso}] soglia = {lq.formatta_misura(td, err, unita=unita)} (stat) ± {sist:.2g} {unita} (sist)")
    print(f"[{verso}]   chi2/ndf = {F.chi2_val:.1f}/{F.dof}, p-value = {F.p_value:.3g}")
    if F.dof > 0 and F.chi2_val / F.dof > 3:
        print(f"[{verso}]   chi2/ndf alto: errori sottostimati o tratto non lineare (guarda i residui)")
    if ASSE_X == "corrente":
        print(f"[{verso}]   datasheet: {I_SOGLIA_DATASHEET} mA a 25 °C (differenza {td - I_SOGLIA_DATASHEET:+.2f} mA)")


def grafico_fit(F, x, y, ye, saturi, sel):
    """Il grafico del fit di lq (dati del fit, retta, residui) piu': punti esclusi, saturi, estrapolazione."""
    fig, (ax, _) = F.plot_results(residui=True, mostra=False)
    esclusi = ~sel & ~saturi
    ax.errorbar(x[esclusi], y[esclusi], yerr=ye[esclusi], fmt="o", color="0.6", ms=3, label="non usati nel fit")
    if saturi.any():
        ax.plot(x[saturi], y[saturi], "x", color="k", ms=7, label="saturi")
    a, td = F.valori
    xx = np.array([td, x[sel].min()])
    ax.plot(xx, lq.retta_ritardo(xx, a, td), "--", color="crimson", lw=1, label="estrapolazione alla soglia")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(fontsize=9, loc="upper left")
    return fig


def confronta_salita_discesa(risultati):
    """Isteresi: le due soglie sono compatibili? (solo errori statistici: il sistematico e' comune)"""
    s, d = risultati["salita"], risultati["discesa"]
    T, p, compatibili = lq.Tstudent(s["soglia"], d["soglia"], s["err_stat"], d["err_stat"],
                                    "soglia in salita", "soglia in discesa")
    return dict(T=T, p_value=p, compatibili=bool(compatibili))


# ------------------------------------------------------------------- curva
def analizza_verso(r, verso, cartella):
    x, xe = asse_x(r)
    y = luce_positiva(r["V_A"].to_numpy())
    ye = errori_y(r, verso)
    saturi = r["n_saturi"].to_numpy() > 0
    sel = tratto_lineare(y, saturi, FRAZIONE)
    F = fit_soglia(x, xe, y, ye, sel, titolo=f"Soglia, {verso}")
    if F is None or not F.is_fit_valid:
        print(f"[{verso}] fit non riuscito (meno di 3 punti nel tratto {FRAZIONE}?)")
        return None
    td, err = soglia(F)
    sist = errore_sistematico(x, xe, y, ye, saturi, td)
    stampa_risultato(verso, F, sist)
    salva_grafico(grafico_fit(F, x, y, ye, saturi, sel), cartella, f"soglia_{verso}")
    return dict(soglia=td, err_stat=err, err_sist=sist, pendenza=F.fit_result["a"][0],
                err_pendenza=F.fit_result["a"][1], chi2=F.chi2_val, ndf=F.dof, p_value=F.p_value,
                n_punti=int(sel.sum()), metodo=F.fit_method)


def analisi_curva(cartella, par):
    dati = pd.read_csv(cartella / "punti.csv")
    dati["netto"] = vfd_netto(dati, par)
    dati["I_mA"] = corrente_mA(dati)
    R = riepilogo(dati)
    R.to_csv(cartella / "riepilogo.csv", index=False)
    print(f"{len(dati)} misure -> {len(R)} punti, fino a {R['n'].max()} ripetizioni per punto")

    risultati = {}
    for verso in ("salita", "discesa", "casuale"):
        r = R[R["verso"] == verso]
        if len(r):
            risultati[verso] = analizza_verso(r, verso, cartella)
    if risultati.get("salita") and risultati.get("discesa"):
        risultati["salita_contro_discesa"] = confronta_salita_discesa(risultati)

    with open(cartella / "risultati.json", "w") as fh:
        json.dump(dict(asse_x=ASSE_X, unita=NOME_ASSE[ASSE_X][1], frazione=FRAZIONE, risultati=risultati),
                  fh, indent=2, default=float)


# --------------------------------------------------------------- stabilita'
def t_assestamento(t, y, frazione=0.9):
    """Istante dopo il quale y resta oltre il 90% della variazione totale (nan: nessuna deriva)."""
    n = max(1, len(y) // 10)
    y_inizio, y_fine = y[:n].mean(), y[-n:].mean()
    if abs(y_fine - y_inizio) < 3 * np.std(y[-n:]):       # deriva piu' piccola del rumore
        return np.nan
    f = (y - y_inizio) / (y_fine - y_inizio)              # va da 0 (inizio) a 1 (fine)
    sotto = np.flatnonzero(f < frazione)
    if len(sotto) == 0 or sotto[-1] + 1 >= len(t):
        return float(t[0])
    return float(t[sotto[-1] + 1])


def grafico_stabilita(t, y, t90, par):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(t, y, "o", ms=3)
    if np.isfinite(t90):
        ax.axvline(t90, color="k", ls=":", label=f"90% della deriva a t = {t90:.1f} s")
        ax.legend()
    ax.set_xlabel("tempo dall'accensione (s)")
    ax.set_ylabel("VFD − base iniziale (V)")
    ax.set_title(f"Stabilità a V = {par.get('V_STABILITA', np.nan):+.3f} V programmati")
    ax.grid(True)
    return fig


def analisi_stabilita(cartella, par):
    s = pd.read_csv(cartella / "stabilita.csv")
    base_inizio = par.get("base_inizio_V", np.nan)
    base_fine = par.get("base_fine_V", np.nan)
    t = s["t_s"].to_numpy()
    y = s["V_A"].to_numpy() - (base_inizio if np.isfinite(base_inizio) else 0.0)
    n = max(1, len(y) // 10)
    deriva = y[-n:].mean() - y[:n].mean()
    t90 = t_assestamento(t, y)
    print(f"{len(y)} misure in {t[-1]:.0f} s: deriva {deriva * 1e3:+.1f} mV, "
          f"rumore finale {np.std(y[-n:], ddof=1) * 1e3:.1f} mV")
    print("Nessuna deriva apprezzabile" if np.isnan(t90) else f"90% della deriva raggiunto a t = {t90:.1f} s")
    print(f"Base: {base_inizio * 1e3:+.1f} mV prima, {base_fine * 1e3:+.1f} mV dopo")
    if s["sat_A"].any():
        print(f"ATTENZIONE: {int(s['sat_A'].sum())} misure con A saturo")
    with open(cartella / "risultati.json", "w") as fh:
        json.dump(dict(t90_s=t90, deriva_V=deriva, base_inizio_V=base_inizio, base_fine_V=base_fine),
                  fh, indent=2, default=float)
    salva_grafico(grafico_stabilita(t, y, t90, par), cartella, "stabilita_analisi")


# --------------------------------------------------------------------- main
def main():
    cartella = trova_cartella()
    par = leggi_parametri(cartella)
    print(f"Analisi di {cartella}")
    if (cartella / "punti.csv").exists():
        analisi_curva(cartella, par)
    elif (cartella / "stabilita.csv").exists():
        analisi_stabilita(cartella, par)
    else:
        raise FileNotFoundError(f"In {cartella} non c'e' ne' punti.csv ne' stabilita.csv")
    print(f"Risultati e grafici in {cartella.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
    