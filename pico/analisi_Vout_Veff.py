#!/usr/bin/env python3
"""
analisi_Vout_Veff.py -- Lab QT: dalle misure di acquisizione_impulsi.py, curva V_out vs V_eff e rapporto
R = V_eff / V_in, con V_in = |V_prog|, V_eff = |V_B| (sul laser), V_out = |V_A - base_A| (fotodiodo).
Errori: s/sqrt(k) tra ripetizioni; con una sola ripetizione solo statistico (sottostima, viene segnalato).
Salva Vout_Veff.csv e Vout_Veff.png/.pdf nella cartella della misura.

Configurazione principale: MOSTRA_ERRORI, MOSTRA_SATURI.
Uso: python analisi_Vout_Veff.py [dati/.../<cartella>]   (senza argomento: la misura *_impulsi_LV piu' recente)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq
import uomo_lucertola_graph as lg

# ============================== CONFIGURAZIONE ==============================
CARTELLA = None          # None: l'ultima misura *_impulsi_LV in dati/ e sottocartelle (o quella passata da riga di comando)
MOSTRA_ERRORI = True     # True: barre d'errore sui grafici; False: solo i punti
MOSTRA_SATURI = True     # True: i punti con A saturo compaiono come x nere; False: tolti dai grafici
COLORI = {"salita": "tab:blue", "discesa": "tab:orange", "casuale": "tab:green"}
# ============================================================================


# ---------------------------------------------------------- lettura dei dati
def trova_cartella(cartella=None):
    """Cartella passata, poi CARTELLA, altrimenti la misura *_impulsi_LV piu' recente (anche nelle sottocartelle)."""
    if cartella:
        return Path(cartella)
    if CARTELLA:
        return Path(CARTELLA)
    return lq.ultima_cartella("*_impulsi_LV", contiene="punti.csv")


def carica(cartella):
    """punti.csv e parametri.json della misura."""
    dati = pd.read_csv(cartella / "punti.csv")
    with open(cartella / "parametri.json") as fh:
        par = json.load(fh)
    if dati["V_B"].isna().all():
        raise ValueError("In questa misura non c'e' il canale B: V_eff non esiste")
    return dati, par


# ------------------------------------------------ grandezze di ogni misura
def grandezze(dati):
    """Aggiunge V_in, V_eff, V_out (moduli) a ogni riga di punti.csv."""
    dati = dati.copy()
    dati["V_in"] = dati["V_prog"].abs()
    dati["V_eff"] = dati["V_B"].abs()
    dati["V_out"] = (dati["V_A"] - dati["base_A"]).abs()
    return dati


def media_ed_errore(valori, s_catture, n_catture):
    """Media tra le ripetizioni ed errore s/sqrt(k); con k = 1 l'errore statistico s_catture/sqrt(N)."""
    valori = np.asarray(valori, dtype=float)
    if len(valori) > 1:
        r = lq.riassunto(valori)
        return r["media"], r["err_media"]
    return valori[0], float(np.asarray(s_catture)[0]) / np.sqrt(n_catture)


def riepilogo(dati, n_catture):
    """Una riga per (verso, V_in): ripetizioni mediate, errori, R e il suo errore."""
    righe = []
    for (verso, v_in), g in dati.groupby(["verso", "V_in"], sort=False):
        v_out, err_out = media_ed_errore(g["V_out"], g["sV_A"], n_catture)
        v_eff, err_eff = media_ed_errore(g["V_eff"], g["sV_B"], n_catture)
        righe.append(dict(verso=verso, V_in=v_in, n_ripetizioni=len(g), saturo=bool(g["sat_A"].any()),
                          V_eff=v_eff, err_V_eff=err_eff, V_out=v_out, err_V_out=err_out,
                          R=v_eff / v_in, err_R=err_eff / v_in))
    return pd.DataFrame(righe).sort_values(["verso", "V_in"]).reset_index(drop=True)


# ------------------------------------------------------------------ stampe
def stampa_riepilogo(r):
    """Quanti punti, quanti saturi, intervallo di V_eff e di R per ogni verso."""
    if (r["n_ripetizioni"] == 1).any():
        print("ATTENZIONE: punti con una sola ripetizione: l'errore e' solo statistico dentro il punto "
              "(sottostima, non contiene le derive)")
    for verso, g in r.groupby("verso"):
        print(f"[{verso}] {len(g)} punti ({int(g['saturo'].sum())} con A saturo) | "
              f"V_in {g['V_in'].min():.4f}-{g['V_in'].max():.4f} V | "
              f"V_eff {g['V_eff'].min():.4f}-{g['V_eff'].max():.4f} V | "
              f"R {g['R'].min():.4f}-{g['R'].max():.4f}")


# ------------------------------------------------------------------ grafici
def disegna(ax, x, y, ex, ey, colore, etichetta):
    """Punti con o senza barre d'errore, secondo MOSTRA_ERRORI."""
    if MOSTRA_ERRORI:
        ax.errorbar(x, y, xerr=ex, yerr=ey, fmt="o", ms=3, color=colore, elinewidth=0.8, capsize=0,
                    label=etichetta)
    else:
        ax.plot(x, y, "o", ms=3, color=colore, label=etichetta)


def grafico(r, titolo):
    """Sinistra: V_out vs V_eff. Destra: R = V_eff / V_in vs V_in. Un colore per verso."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for verso, g in r.groupby("verso"):
        buoni = g[~g["saturo"]]
        colore = COLORI.get(verso, "tab:gray")
        disegna(ax[0], buoni["V_eff"], buoni["V_out"], buoni["err_V_eff"], buoni["err_V_out"], colore, verso)
        disegna(ax[1], g["V_in"], g["R"], None, g["err_R"], colore, verso)
    saturi = r[r["saturo"]]
    if MOSTRA_SATURI and len(saturi):
        ax[0].plot(saturi["V_eff"], saturi["V_out"], "x", color="k", ms=6, label="A saturo (non vale)")
    ax[0].set(xlabel=r"$V_{eff} = |V_B|$ (V)", ylabel=r"$V_{out} = |V_A - base_A|$ (V)", title="V_out vs V_eff")
    ax[1].set(xlabel=r"$V_{in} = |V_{prog}|$ (V)", ylabel=r"$R = V_{eff} / V_{in}$", title="Rapporto R")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(titolo, fontsize=10)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- main
def main(cartella=None):
    cartella = trova_cartella(cartella)
    print(f"Analisi di {cartella}")
    dati, par = carica(cartella)
    r = riepilogo(grandezze(dati), par["N_CATTURE"])
    stampa_riepilogo(r)
    r.to_csv(cartella / "Vout_Veff.csv", index=False)
    fig = grafico(r, cartella.name)
    lg.salva_figura(fig, cartella / "Vout_Veff", formati=("png", "pdf"), dpi=150)
    print(f"Salvati Vout_Veff.csv e Vout_Veff.png/.pdf in {cartella.resolve()}")
    plt.show()
    return r


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
