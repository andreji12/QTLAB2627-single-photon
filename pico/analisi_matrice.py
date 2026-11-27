"""
analisi_matrice.py -- Lab QT: matrice ampiezza x durata degli impulsi (scansione con piu' ampiezze, di solito
da scansione_a_vuoto_matrice.py). Usa le funzioni di analisi_impulsi_A.py; riferimento = l'impulso piu' lungo
della stessa ampiezza. Salva matrice.csv e matrice.png (x = non quadro) e stampa la durata minima quadra.

Configurazione principale: CANALE, N_GRUPPI, SOGLIA_ALTEZZA.
Uso: python analisi_matrice.py [dati/.../<cartella>]   (senza argomento: la *_a_vuoto piu' recente)
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import analisi_impulsi_A as ai

# ============================== CONFIGURAZIONE ==============================
CARTELLA = None                # None: l'ultima misura *_a_vuoto in dati/ e sottocartelle (o quella passata da riga di comando)
CANALE = "A"                   # canale su cui c'e' l'impulso (A a vuoto = generatore, A con laser = luce)
N_GRUPPI = 10                  # gruppi di catture per l'errore (come in analisi_impulsi_A.py)
SOGLIA_ALTEZZA = 0.95          # "quadro" se il picco arriva almeno al 95% di quello dell'impulso lungo
# ============================================================================


def per_ampiezza(misure):
    """Divide le misure per tensione dell'impulso: {|V| programmata: [misure, dalla piu' lunga]}."""
    gruppi = {}
    for m in misure:
        gruppi.setdefault(round(abs(m["v_impulso"]), 4), []).append(m)
    return dict(sorted(gruppi.items()))


def analizza_ampiezze(gruppi):
    """Per ogni ampiezza: le righe di analisi_impulsi_A (riferimento = impulso piu' lungo di quell'ampiezza)."""
    ai.N_GRUPPI, ai.SOGLIA_ALTEZZA = N_GRUPPI, SOGLIA_ALTEZZA
    return {v: ai.analizza_canale(lista, CANALE) for v, lista in gruppi.items()}


def matrice(risultati, durate, grandezza):
    """Array (n_ampiezze, n_durate) di una grandezza; NaN dove la durata manca (trigger non arrivato)."""
    M = np.full((len(risultati), len(durate)), np.nan)
    for i, righe in enumerate(risultati.values()):
        for r in righe:
            M[i, durate.index(r["durata"])] = grandezza(r)
    return M


def mappa(ax, M, ampiezze, durate, titolo, formato, quadro, vmin=None, vmax=None):
    """Mappa a colori con il valore scritto in ogni casella; x sulle caselle non quadre."""
    im = ax.imshow(M, aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(durate)), [f"{d*1e9:.0f}" for d in durate])
    ax.set_yticks(range(len(ampiezze)), [f"{v:g}" for v in ampiezze])
    ax.set(xlabel="durata programmata (ns)", ylabel="ampiezza programmata (V)", title=titolo)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, format(M[i, j], formato), ha="center", va="center", fontsize=7, color="w")
            if not quadro[i, j]:
                ax.plot(j, i, "rx", ms=14, alpha=0.6)
    plt.colorbar(im, ax=ax)


def durata_minima_quadra(risultati):
    """Per ogni ampiezza, la durata piu' corta ancora quadra (None se nessuna)."""
    out = {}
    for v, righe in risultati.items():
        quadre = [r["durata"] for r in righe if r["quadro"]]
        out[v] = min(quadre) if quadre else None
    return out


def stampa(minime):
    print(f"Criterio: picco >= {SOGLIA_ALTEZZA:.0%} di quello dell'impulso piu' lungo della stessa ampiezza")
    for v, d in minime.items():
        print(f"  {v:5.2f} V: durata minima ancora quadra = {'nessuna' if d is None else f'{d*1e9:.0f} ns'}")


def salva_csv(risultati, cartella):
    colonne = ["durata", "rapporto_altezze", "err_rapporto_altezze", "rapporto_aree", "err_rapporto_aree",
               "fwhm", "err_fwhm", "salita", "err_salita", "discesa", "err_discesa", "picco", "err_picco", "quadro"]
    with open(Path(cartella) / "matrice.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ampiezza_V"] + colonne)
        for v, righe in risultati.items():
            for r in righe:
                w.writerow([v] + [r[c] for c in colonne])


def grafico(risultati, cartella):
    ampiezze = list(risultati)
    durate = sorted({r["durata"] for righe in risultati.values() for r in righe}, reverse=True)
    quadro = matrice(risultati, durate, lambda r: r["quadro"]) == 1
    fig, ax = plt.subplots(1, 3, figsize=(20, 1.0 * len(ampiezze) + 3.5))
    mappa(ax[0], matrice(risultati, durate, lambda r: r["rapporto_altezze"]), ampiezze, durate,
          "altezza / altezza dell'impulso lungo", ".2f", quadro, vmin=0.8, vmax=1.0)
    mappa(ax[1], matrice(risultati, durate, lambda r: r["fwhm"] / r["durata"]), ampiezze, durate,
          "FWHM / durata programmata", ".2f", quadro, vmin=0.9, vmax=1.3)
    mappa(ax[2], matrice(risultati, durate, lambda r: r["salita"] * 1e9), ampiezze, durate,
          "tempo di salita 10-90% (ns)", ".1f", quadro)
    fig.tight_layout()
    fig.savefig(Path(cartella) / "matrice.png", dpi=150)
    return fig


def main(cartella=None):
    """Analizza la cartella data (da terminale: python script.py <cartella>; da notebook: main("dati/..."))."""
    cartella = ai.trova_cartella(cartella or CARTELLA, "*_a_vuoto")
    print(f"Analisi di {cartella}")
    risultati = analizza_ampiezze(per_ampiezza(ai.carica(cartella)))
    stampa(durata_minima_quadra(risultati))
    salva_csv(risultati, cartella)
    grafico(risultati, cartella)
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)