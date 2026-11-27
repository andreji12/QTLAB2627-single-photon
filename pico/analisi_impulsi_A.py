"""
analisi_impulsi_A.py -- Lab QT: forma degli impulsi (A ed eventualmente B) al variare della durata, da una
cartella di scansione_onde_quadre.py. Per ogni durata: picco, salita 10-90, discesa 90-10, FWHM, area,
plateau (media su N_GRUPPI gruppi, errore std/sqrt(N_GRUPPI)). "Quadro" se il picco arriva almeno a
SOGLIA_ALTEZZA di quello dell'impulso piu' lungo. Salva impulsi.csv e impulsi.png nella cartella.

Configurazione principale: N_GRUPPI, SOGLIA_ALTEZZA.
Uso: python analisi_impulsi_A.py [dati/.../<cartella>]   (senza argomento: la *_onde_quadre piu' recente)
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
CARTELLA = None                # None: l'ultima misura *_onde_quadre in dati/ e sottocartelle (o quella passata da riga di comando)
N_GRUPPI = 10                  # gruppi di catture: l'errore viene dalla dispersione tra i gruppi
SOGLIA_ALTEZZA = 0.95          # "quadro" se il picco arriva almeno al 95% di quello dell'impulso lungo
CANALI = ("A", "B")            # A = luce (fotodiodo), B = impulso elettrico; B si salta se non e' stato acquisito
# ============================================================================


# ------------------------------------------------------------------- lettura
def trova_cartella(cartella, schema="*_onde_quadre"):
    """La cartella data; se None, la misura piu' recente con quel nome in dati/ (anche nelle sottocartelle)."""
    if cartella:
        return Path(cartella)
    return lq.ultima_cartella(schema, contiene="onde_*.npz")


def carica(cartella):
    """Lista di dict (t, A, B, durata, n_pre, v_impulso), dalla durata piu' lunga alla piu' corta."""
    out = []
    for f in sorted(Path(cartella).glob("onde_*.npz")):
        d = np.load(f)
        if "A" not in d:
            raise ValueError(f"{f.name}: niente canale A. Rifate la scansione con RANGE_A impostato")
        B = d["B"] if "B" in d.files else None          # senza canale B nella scansione
        v_imp = float(d["v_impulso"]) if "v_impulso" in d.files else np.nan
        out.append(dict(t=d["t"], A=d["A"], B=B, durata=float(d["durata"]), n_pre=int(d["n_pre"]), v_impulso=v_imp))
    return sorted(out, key=lambda x: -x["durata"])


def medie_dei_gruppi(catture, n_pre, n_gruppi):
    """Divide le catture in n_gruppi, media di ogni gruppo meno la linea di base, impulso reso positivo.
    Restituisce un array (n_gruppi, n_campioni)."""
    gruppi = np.array_split(catture, n_gruppi)
    medie = np.array([g.mean(axis=0) for g in gruppi])
    medie = medie - medie[:, : n_pre * 3 // 4].mean(axis=1, keepdims=True)
    segno = np.sign(medie.mean(axis=0)[n_pre:].sum())        # B e' negativo: lo giro
    return segno * medie


# ---------------------------------------------------- misure su un impulso
def istante_salita(x, t, livello):
    """Primo istante in cui x supera livello (interpolazione lineare tra i due campioni)."""
    sopra = np.flatnonzero(x > livello)
    if len(sopra) == 0 or sopra[0] == 0:
        return np.nan
    i = sopra[0]
    return t[i - 1] + (livello - x[i - 1]) / (x[i] - x[i - 1]) * (t[i] - t[i - 1])


def istante_discesa(x, t, livello):
    """Ultimo istante in cui x torna sotto livello."""
    sopra = np.flatnonzero(x > livello)
    if len(sopra) == 0 or sopra[-1] == len(x) - 1:
        return np.nan
    i = sopra[-1]
    return t[i] + (x[i] - livello) / (x[i] - x[i + 1]) * (t[i + 1] - t[i])


def misura_impulso(t, x):
    """Picco, salita 10-90, discesa 90-10, FWHM e area di un impulso positivo."""
    picco = x.max()
    su = {p: istante_salita(x, t, p * picco) for p in (0.1, 0.5, 0.9)}
    giu = {p: istante_discesa(x, t, p * picco) for p in (0.1, 0.5, 0.9)}
    dt = t[1] - t[0]
    return dict(picco=picco,
                salita=su[0.9] - su[0.1],
                discesa=giu[0.1] - giu[0.9],
                fwhm=giu[0.5] - su[0.5],
                area=x.sum() * dt)                           # V*s, su tutta la finestra (base gia' tolta)


def media_ed_errore(valori):
    """Media e errore della media (std / sqrt(N)) di una lista di misure ripetute."""
    v = np.asarray(valori, dtype=float)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


# --------------------------------------------------------------- analisi
def analizza_canale(misure, ch):
    """Per ogni durata: grandezze misurate sui gruppi -> media +- errore, e i due rapporti."""
    righe = []
    for m in misure:
        gruppi = medie_dei_gruppi(m[ch], m["n_pre"], N_GRUPPI)
        per_gruppo = [misura_impulso(m["t"], g) for g in gruppi]
        r = dict(durata=m["durata"], t=m["t"], impulso=gruppi.mean(axis=0), medie=gruppi, gruppi=per_gruppo)
        for nome in per_gruppo[0]:
            r[nome], r["err_" + nome] = media_ed_errore([p[nome] for p in per_gruppo])
        righe.append(r)
    aggiungi_rapporti(righe)
    return righe


def plateau(t, x, livello):
    """Tempo (s) in cui l'impulso sta sopra livello; 0 se non ci arriva mai."""
    durata = istante_discesa(x, t, livello) - istante_salita(x, t, livello)
    return durata if np.isfinite(durata) else 0.0


def aggiungi_rapporti(righe):
    """Rapporti e plateau rispetto all'impulso piu' lungo, con errore calcolato gruppo per gruppo."""
    rif = righe[0]["picco"]
    for r in righe:
        altezze = [p["picco"] / rif for p in r["gruppi"]]
        aree = [p["area"] / (rif * r["durata"]) for p in r["gruppi"]]
        piatti = [plateau(r["t"], x, SOGLIA_ALTEZZA * rif) for x in r["medie"]]
        r["rapporto_altezze"], r["err_rapporto_altezze"] = media_ed_errore(altezze)
        r["rapporto_aree"], r["err_rapporto_aree"] = media_ed_errore(aree)
        r["plateau"], r["err_plateau"] = media_ed_errore(piatti)
        r["quadro"] = bool(r["rapporto_altezze"] >= SOGLIA_ALTEZZA)


# ---------------------------------------------------------- uscita
def stampa(righe, ch):
    print(f"\n=== canale {ch} ===")
    print(f"{'durata':>7} {'h/h_lungo':>15} {'area/attesa':>15} {'salita':>11} {'discesa':>11} "
          f"{'FWHM':>12} {'plateau':>9}  quadro?")
    for r in righe:
        print(f"{r['durata']*1e9:5.0f}ns "
              f"{r['rapporto_altezze']:7.3f}+-{r['err_rapporto_altezze']:.3f} "
              f"{r['rapporto_aree']:7.3f}+-{r['err_rapporto_aree']:.3f} "
              f"{r['salita']*1e9:5.1f}+-{r['err_salita']*1e9:3.1f}ns "
              f"{r['discesa']*1e9:5.1f}+-{r['err_discesa']*1e9:3.1f}ns "
              f"{r['fwhm']*1e9:6.1f}+-{r['err_fwhm']*1e9:3.1f}ns "
              f"{r['plateau']*1e9:7.1f}ns  {'si' if r['quadro'] else 'NO'}")
    quadri = [r["durata"] for r in righe if r["quadro"]]
    if quadri:
        print(f"Durata minima ancora quadra su {ch}: {min(quadri)*1e9:.0f} ns")


def salva_csv(risultati, cartella):
    colonne = ["canale", "durata", "rapporto_altezze", "err_rapporto_altezze", "rapporto_aree",
               "err_rapporto_aree", "picco", "err_picco", "area", "err_area", "salita", "err_salita",
               "discesa", "err_discesa", "fwhm", "err_fwhm", "plateau", "err_plateau", "quadro"]
    with open(Path(cartella) / "impulsi.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(colonne)
        for ch, righe in risultati.items():
            for r in righe:
                w.writerow([ch] + [r[c] for c in colonne[1:]])


def grafico(risultati):
    fig, ax = plt.subplots(len(risultati), 3, figsize=(16, 4.3 * len(risultati)), squeeze=False)
    for riga, (ch, righe) in enumerate(risultati.items()):
        d = np.array([r["durata"] for r in righe]) * 1e9
        for r in righe:
            ax[riga, 0].plot(r["t"] * 1e9, r["impulso"] / righe[0]["picco"], lw=1,
                             label=f"{r['durata']*1e9:.0f} ns")
        ax[riga, 0].set(xlabel="t dal trigger (ns)", ylabel=f"{ch}: impulso / picco lungo",
                        xlim=(-50, min(3 * d.max(), 600)))
        ax[riga, 0].legend(fontsize=6, ncol=2)
        for nome, etichetta in (("rapporto_altezze", "altezza / altezza lunga"),
                                ("rapporto_aree", "area / (altezza lunga x durata)")):
            ax[riga, 1].errorbar(d, [r[nome] for r in righe], yerr=[r["err_" + nome] for r in righe],
                                 fmt="o-", ms=4, capsize=2, label=etichetta)
        ax[riga, 1].axhline(SOGLIA_ALTEZZA, color="r", ls=":", label=f"soglia {SOGLIA_ALTEZZA:.0%}")
        ax[riga, 1].set(xscale="log", xlabel="durata programmata (ns)", ylabel=f"{ch}: rapporti")
        ax[riga, 1].legend(fontsize=7)
        for nome in ("salita", "discesa", "fwhm"):
            ax[riga, 2].errorbar(d, [r[nome] * 1e9 for r in righe], yerr=[r["err_" + nome] * 1e9 for r in righe],
                                 fmt="o-", ms=4, capsize=2, label=nome)
        ax[riga, 2].plot(d, d, "k:", label="= durata programmata")
        ax[riga, 2].set(xscale="log", yscale="log", xlabel="durata programmata (ns)", ylabel=f"{ch}: tempi (ns)")
        ax[riga, 2].legend(fontsize=7)
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main(cartella=None):
    """Analizza la cartella data (da terminale: python script.py <cartella>; da notebook: main("dati/..."))."""
    cartella = trova_cartella(cartella or CARTELLA)
    print(f"Analisi di {cartella}")
    misure = carica(cartella)
    if len({round(m["v_impulso"], 4) for m in misure if np.isfinite(m["v_impulso"])}) > 1:
        raise ValueError("La cartella contiene piu' ampiezze: per la matrice ampiezza x durata usate analisi_matrice.py")
    canali = [ch for ch in CANALI if misure[0][ch] is not None]
    risultati = {ch: analizza_canale(misure, ch) for ch in canali}
    for ch, righe in risultati.items():
        stampa(righe, ch)
    salva_csv(risultati, cartella)
    fig = grafico(risultati)
    fig.savefig(Path(cartella) / "impulsi.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)