"""
analisi_impulsi_A.py -- Lab QT: forma degli impulsi di luce (A) ed elettrici (B) al variare della durata, da una
cartella di scansione_onde_quadre.py. Ogni ampiezza e' analizzata a parte. Per ogni durata: picco, salita 10-90,
discesa 90-10, FWHM, area, R = picco / picco dell'impulso piu' lungo NON saturo, durata efficace = area / picco
lungo (quella da usare in N = P * dt_eff / (h c / lambda)) e, con B, il ritardo luce - impulso elettrico (al 50%).
Errori: dispersione tra le ripetizioni (giri) se ce ne sono piu' di una, altrimenti tra N_GRUPPI gruppi di catture
della stessa acquisizione (solo statistico: non contiene le derive). I rapporti sono fatti giro per giro.
Durate con A saturo: mai "quadre" (la saturazione taglia l'impulso e lo fa sembrare quadro).
Durate < FATTORE_LETTURA x salita dell'impulso lungo: forma dominata dalla lettura lenta del fotodiodo, non dal laser.
Salva impulsi.csv e impulsi_<ampiezza>V.png nella cartella.

Configurazione principale: SOGLIA_ALTEZZA, N_GRUPPI, FATTORE_LETTURA.
Uso: python analisi_impulsi_A.py [dati/.../<cartella>]   (senza argomento: la *_onde_quadre piu' recente)
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
CARTELLA = None                # None: l'ultima misura *_onde_quadre in dati/ e sottocartelle (o quella da riga di comando)
N_GRUPPI = 10                  # con una sola ripetizione: gruppi di catture per stimare l'errore (solo statistico)
SOGLIA_ALTEZZA = 0.95          # "quadro" se R = picco / picco lungo >= 0.95 (e A non saturo)
FATTORE_LETTURA = 2.0          # durate < 2 x salita dell'impulso lungo: forma limitata dal fotodiodo
LIMITE_LETTURA_V = 3.4         # V, |A| oltre cui il fotodiodo satura (se c'e', vale quello in parametri.json)
CANALI = ("A", "B")            # A = luce (fotodiodo), B = impulso elettrico sul laser; B si salta se non c'e'
# ============================================================================


# ------------------------------------------------------------------- lettura
def trova_cartella(cartella):
    """La cartella data; se None, la misura piu' recente *_onde_quadre in dati/ (anche nelle sottocartelle)."""
    if cartella:
        return Path(cartella)
    return lq.ultima_cartella("*_onde_quadre", contiene="onde_*.npz")


def limite_lettura(cartella):
    """LIMITE_LETTURA_V della misura (parametri.json), altrimenti quello della configurazione."""
    try:
        with open(Path(cartella) / "parametri.json") as fh:
            return float(json.load(fh).get("LIMITE_LETTURA_V", LIMITE_LETTURA_V))
    except FileNotFoundError:
        return LIMITE_LETTURA_V


def carica(cartella):
    """Lista di dict, uno per file onde_*.npz: t, A, B, durata, n_pre, ampiezza (|V| programmato), ripetizione."""
    out = []
    for f in sorted(Path(cartella).glob("onde_*.npz")):
        d = np.load(f)
        out.append(dict(t=d["t"], A=d["A"], B=d["B"] if "B" in d.files else None, durata=float(d["durata"]),
                        n_pre=int(d["n_pre"]), ampiezza=round(abs(float(d["v_impulso"])), 4),
                        ripetizione=int(d["ripetizione"]) if "ripetizione" in d.files else 1))
    if not out:
        raise FileNotFoundError(f"Nessun onde_*.npz in {cartella}")
    return out


def raggruppa(misure, chiave):
    """{valore della chiave: lista delle misure con quel valore}."""
    gruppi = {}
    for m in misure:
        gruppi.setdefault(m[chiave], []).append(m)
    return gruppi


# ------------------------------------------------------- impulsi medi
def togli_base_e_segno(medie, n_pre):
    """Toglie la linea di base (primi 3/4 del pre-trigger) e rende l'impulso positivo (A e B sono negativi)."""
    medie = lq.togli_base(medie, slice(0, max(n_pre * 3 // 4, 10)))
    return np.sign(medie.mean(axis=0)[n_pre:].sum()) * medie


def blocchi(prese, ch):
    """Impulsi medi indipendenti per una durata: uno per ripetizione, o N_GRUPPI gruppi se la ripetizione e' una."""
    if len(prese) > 1:
        n = min(p[ch].shape[1] for p in prese)
        medie = np.array([p[ch][:, :n].mean(axis=0) for p in prese])
        tipo = "ripetizioni"
    else:
        n = prese[0][ch].shape[1]
        medie = np.array([g.mean(axis=0) for g in np.array_split(prese[0][ch], N_GRUPPI)])
        tipo = "gruppi"
    return prese[0]["t"][:n], togli_base_e_segno(medie, prese[0]["n_pre"]), tipo


# ---------------------------------------------------- misure su un impulso
def misura_impulso(t, x):
    """Picco, salita 10-90, discesa 90-10, FWHM, area e istante del 50% in salita di un impulso positivo."""
    picco = x.max()
    tagli = {p: lq.attraversamenti(t, x, p * picco) for p in (0.1, 0.5, 0.9)}
    if min(len(v) for v in tagli.values()) == 0:
        return dict(picco=picco, salita=np.nan, discesa=np.nan, fwhm=np.nan, area=x.sum() * (t[1] - t[0]),
                    t50=np.nan)
    return dict(picco=picco,
                salita=tagli[0.9][0] - tagli[0.1][0],
                discesa=tagli[0.1][-1] - tagli[0.9][-1],
                fwhm=tagli[0.5][-1] - tagli[0.5][0],
                area=x.sum() * (t[1] - t[0]),                # V*s, su tutta la finestra (base gia' tolta)
                t50=tagli[0.5][0])


def media_ed_errore(valori):
    """Media e errore della media (std / sqrt(N)) di misure indipendenti; nan ignorati."""
    v = np.asarray(valori, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (v[0] if len(v) else np.nan), np.nan
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


# --------------------------------------------------------------- analisi
def analizza_durate(prese_amp, ch, limite):
    """Per ogni durata (dalla piu' lunga): misure blocco per blocco, saturazione, media +- errore."""
    righe = []
    for durata, prese in sorted(raggruppa(prese_amp, "durata").items(), reverse=True):
        t, medie, tipo = blocchi(prese, ch)
        per_blocco = [misura_impulso(t, x) for x in medie]
        r = dict(durata=durata, t=t, impulso=medie.mean(axis=0), blocchi=per_blocco, n_blocchi=len(medie),
                 errore_da=tipo, saturo=ch == "A" and any(np.abs(p["A"]).max() >= limite for p in prese))
        for nome in per_blocco[0]:
            r[nome], r["err_" + nome] = media_ed_errore([p[nome] for p in per_blocco])
        righe.append(r)
    return righe


def riferimento(righe):
    """Riga della durata piu' lunga non satura (None se sono tutte sature)."""
    buone = [r for r in righe if not r["saturo"]]
    return buone[0] if buone else None


def aggiungi_rapporti(righe):
    """R = picco / picco di riferimento e durata efficace = area / picco di riferimento, blocco per blocco
    (stesso giro: le derive tra un giro e l'altro si cancellano), piu' quadro? e limite della lettura."""
    rif = riferimento(righe)
    for r in righe:
        if rif is None:
            r.update(R=np.nan, err_R=np.nan, durata_efficace=np.nan, err_durata_efficace=np.nan, quadro=False,
                     limitato_lettura=False)
            continue
        coppie = list(zip(r["blocchi"], rif["blocchi"]))
        r["R"], r["err_R"] = media_ed_errore([b["picco"] / c["picco"] for b, c in coppie])
        r["durata_efficace"], r["err_durata_efficace"] = media_ed_errore([b["area"] / c["picco"] for b, c in coppie])
        r["quadro"] = bool(r["R"] >= SOGLIA_ALTEZZA and not r["saturo"])
        r["limitato_lettura"] = bool(r["durata"] < FATTORE_LETTURA * rif["salita"])
    return rif


def aggiungi_ritardo(righe_A, righe_B):
    """Ritardo (s) tra il 50% della luce e il 50% dell'impulso elettrico, blocco per blocco."""
    for a, b in zip(righe_A, righe_B):
        a["ritardo"], a["err_ritardo"] = media_ed_errore([x["t50"] - y["t50"] for x, y in zip(a["blocchi"], b["blocchi"])])


def analizza_ampiezza(prese_amp, limite):
    """Tutti i canali presenti per una ampiezza: {canale: righe}."""
    risultati = {}
    for ch in CANALI:
        if prese_amp[0][ch] is None:
            continue
        righe = analizza_durate(prese_amp, ch, limite)
        if riferimento(righe) is None:
            print(f"ATTENZIONE: canale {ch}, tutte le durate con A saturo: rapporti non calcolabili")
        aggiungi_rapporti(righe)
        risultati[ch] = righe
    if "A" in risultati and "B" in risultati:
        aggiungi_ritardo(risultati["A"], risultati["B"])
    return risultati


# ---------------------------------------------------------- uscita
def stampa(righe, ch, ampiezza):
    print(f"\n=== {ampiezza:.4f} V, canale {ch} (errori da {righe[0]['errore_da']}, {righe[0]['n_blocchi']} blocchi) ===")
    print(f"{'durata':>7} {'R':>13} {'dt_eff':>14} {'salita':>11} {'discesa':>12} {'FWHM':>13} {'ritardo':>11}  note")
    for r in righe:
        note = ("SATURO " if r["saturo"] else "") + ("quadro " if r["quadro"] else "") + \
               ("(lettura lenta)" if r["limitato_lettura"] else "")
        rit = f"{r['ritardo']*1e9:5.1f}+-{r['err_ritardo']*1e9:3.1f}" if "ritardo" in r else " " * 11
        print(f"{r['durata']*1e9:5.0f}ns {r['R']:6.3f}+-{r['err_R']:.3f} "
              f"{r['durata_efficace']*1e9:7.1f}+-{r['err_durata_efficace']*1e9:4.1f} "
              f"{r['salita']*1e9:5.1f}+-{r['err_salita']*1e9:3.1f} {r['discesa']*1e9:6.1f}+-{r['err_discesa']*1e9:3.1f} "
              f"{r['fwhm']*1e9:6.1f}+-{r['err_fwhm']*1e9:4.1f} {rit}  {note}")
    quadri = [r["durata"] for r in righe if r["quadro"] and not r["limitato_lettura"]]
    if quadri:
        print(f"Durata minima quadra (e sopra il limite della lettura) su {ch}: {min(quadri)*1e9:.0f} ns")


COLONNE = ["ampiezza", "canale", "durata", "saturo", "quadro", "limitato_lettura", "errore_da", "n_blocchi",
           "R", "err_R", "durata_efficace", "err_durata_efficace", "picco", "err_picco", "area", "err_area",
           "salita", "err_salita", "discesa", "err_discesa", "fwhm", "err_fwhm", "ritardo", "err_ritardo"]


def salva_csv(tutti, cartella):
    with open(Path(cartella) / "impulsi.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLONNE)
        for ampiezza, risultati in tutti.items():
            for ch, righe in risultati.items():
                for r in righe:
                    w.writerow([ampiezza, ch] + [r.get(c, np.nan) for c in COLONNE[2:]])


def grafico(risultati, ampiezza):
    """Per canale: impulsi medi normalizzati, R e durata efficace / durata, tempi (e ritardo) vs durata."""
    fig, ax = plt.subplots(len(risultati), 3, figsize=(16, 4.3 * len(risultati)), squeeze=False)
    for riga, (ch, righe) in enumerate(risultati.items()):
        d = np.array([r["durata"] for r in righe]) * 1e9
        rif = riferimento(righe) or righe[0]
        for r in righe:
            ax[riga, 0].plot(r["t"] * 1e9, r["impulso"] / rif["picco"], lw=1, label=f"{r['durata']*1e9:.0f} ns")
        ax[riga, 0].set(xlabel="t dal trigger (ns)", ylabel=f"{ch}: impulso / picco lungo",
                        xlim=(-50, min(1.5 * d.max() + 200, 1500)))
        ax[riga, 0].legend(fontsize=6, ncol=2)
        R = np.array([r["R"] for r in righe])
        ax[riga, 1].errorbar(d, R, yerr=[r["err_R"] for r in righe], fmt="o-", ms=4, capsize=2, label="R")
        ax[riga, 1].errorbar(d, [r["durata_efficace"] / r["durata"] for r in righe],
                             yerr=[r["err_durata_efficace"] / r["durata"] for r in righe], fmt="s-", ms=4,
                             capsize=2, label="durata efficace / durata")
        sat = np.array([r["saturo"] for r in righe])
        if sat.any():
            ax[riga, 1].plot(d[sat], np.ones(sat.sum()), "kx", ms=9, label="A saturo (R non calcolato)")
        ax[riga, 1].axhline(SOGLIA_ALTEZZA, color="r", ls=":", label=f"soglia {SOGLIA_ALTEZZA:.0%}")
        lenti = [r["durata"] * 1e9 for r in righe if r["limitato_lettura"]]
        if lenti:
            ax[riga, 1].axvspan(min(d) * 0.9, max(lenti) * 1.05, color="0.9", label="limite della lettura")
        ax[riga, 1].set(xscale="log", xlabel="durata programmata (ns)", ylabel=f"{ch}: rapporti")
        ax[riga, 1].legend(fontsize=7)
        for nome in ("salita", "discesa", "fwhm", "ritardo"):
            if nome in righe[0]:
                ax[riga, 2].errorbar(d, [r[nome] * 1e9 for r in righe], yerr=[r["err_" + nome] * 1e9 for r in righe],
                                     fmt="o-", ms=4, capsize=2, label=nome)
        ax[riga, 2].plot(d, d, "k:", label="= durata programmata")
        ax[riga, 2].set(xscale="log", yscale="log", xlabel="durata programmata (ns)", ylabel=f"{ch}: tempi (ns)")
        ax[riga, 2].legend(fontsize=7)
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.suptitle(f"ampiezza {ampiezza:.4f} V", fontsize=10)
    fig.tight_layout()
    return fig


def main(cartella=None):
    """Analizza la cartella data (da terminale: python script.py <cartella>; da notebook: main("dati/..."))."""
    cartella = trova_cartella(cartella or CARTELLA)
    print(f"Analisi di {cartella}")
    limite = limite_lettura(cartella)
    tutti = {}
    for ampiezza, prese in sorted(raggruppa(carica(cartella), "ampiezza").items()):
        tutti[ampiezza] = analizza_ampiezza(prese, limite)
        for ch, righe in tutti[ampiezza].items():
            stampa(righe, ch, ampiezza)
        grafico(tutti[ampiezza], ampiezza).savefig(Path(cartella) / f"impulsi_{ampiezza:.4f}V.png", dpi=150)
    salva_csv(tutti, cartella)
    print(f"\nSalvati impulsi.csv e impulsi_<ampiezza>V.png in {Path(cartella).resolve()}")
    plt.show()
    return tutti


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
