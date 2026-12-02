#!/usr/bin/env python3
"""
acquisizione_LV.py -- Lab QT: luce del laser (fotodiodo su A) in funzione della tensione CONTINUA sul laser.
Salva i dati grezzi in dati/misure_G_M_AAAA/<data_ora>_<MODALITA>_LV/; medie, corrente e soglia in analisi_LV.py.

Configurazione principale: MODALITA ("curva" o "stabilita"), V_INIZIO / V_FINE / PASSO (o SEGMENTI),
N_RIPETIZIONI, RIPOSO_TRA_PUNTI, MISURA_BASE, USA_B, SIMULA (True = senza strumento, usa scope_finto.py).
Uso: python acquisizione_LV.py   (Ctrl+C: generatore a 0 V, i punti gia' misurati restano salvati)
"""

import csv
import os
import random
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
SIMULA = False              # True: niente strumento, dati finti (scope_finto.py)
MODALITA = "curva"          # "curva" oppure "stabilita"

# --- scansione (MODALITA = "curva") ---
V_INIZIO = -1.10           # V programmati, primo punto: il MENO negativo (laser spento)
V_FINE = -1.700            # V programmati, ultimo punto: il piu' negativo
PASSO = 0.05               # V
SEGMENTI = None             # oppure [(da, a, passo), ...] per passi diversi in tratti diversi, es.
                            # [(-1.20, -1.30, 0.01), (-1.30, -1.42, 0.002), (-1.42, -1.80, 0.01)]
                            # se non e' None, V_INIZIO, V_FINE e PASSO vengono ignorati
ORDINE = "salita_discesa"   # "salita", "salita_discesa" oppure "casuale"
N_RIPETIZIONI = 1           # scansioni complete: l'errore di ogni punto viene da qui (5 per la misura buona)
PAUSA_RIPETIZIONI = 10.0    # s a 0 V tra due ripetizioni
SEME = None                 # seme dell'ordine casuale (None: scelto a caso e salvato)

# --- riposo e linea di base prima di ogni punto ---
RIPOSO_TRA_PUNTI = 0      # s a 0 V prima di ogni punto (0 = laser sempre acceso)
MISURA_BASE = False         # misura A a laser spento prima di ogni punto
ATTESA_BASE = 0.3           # s a 0 V prima della misura della base

# --- stabilita' (MODALITA = "stabilita") ---
V_STABILITA = -1.380        # V programmati
DURATA_STABILITA = 120.0    # s
INTERVALLO_STABILITA = 0.5  # s tra l'inizio di due misure (almeno 0.25 s)

# --- acquisizione ---
ATTESA = 1.0                # s tra l'accensione e la misura
N_CAMPIONI = 2000           # campioni per misura
DT = 100e-6                 # s tra due campioni: 2000 x 100 us = 200 ms = 10 periodi dei 50 Hz
RANGE_A = "PS5000A_5V"      # fondo scala del canale A

# --- canale B (FACOLTATIVO: T BNC all'ingresso del laser) e sicurezza ---
USA_B = True               # True solo se il canale B e' collegato al T sul laser
V_LIMITE = 2.0              # |V| programmato massimo
V_LIMITE_B = 2.0            # con B: |V| massimo sul laser
I_LIMITE = 25e-3            # con B: corrente massima stimata, A (datasheet: 28 mA assoluti)
R_GENERATORE = 50.0         # ohm interni del generatore
# ============================================================================

BIT = 15 if USA_B else 16   # 16 bit: un solo canale acceso; 15 bit: due canali
CANALI = ("A", "B") if USA_B else ("A",)
RANGE_V = {"PS5000A_10MV": 0.01, "PS5000A_20MV": 0.02, "PS5000A_50MV": 0.05, "PS5000A_100MV": 0.1,
           "PS5000A_200MV": 0.2, "PS5000A_500MV": 0.5, "PS5000A_1V": 1.0, "PS5000A_2V": 2.0,
           "PS5000A_5V": 5.0, "PS5000A_10V": 10.0, "PS5000A_20V": 20.0}
SOGLIA_SAT = 0.98           # A "saturo" se un campione arriva al 98% del fondo scala


# --------------------------------------------------------------------- tempo
# In simulazione non si aspetta davvero: un orologio finto avanza e il modello termico lo segue.
_orologio_finto = [0.0]


def adesso():
    return _orologio_finto[0] if SIMULA else time.time()


def attendi(secondi):
    if secondi <= 0:
        return
    if SIMULA:
        _orologio_finto[0] += secondi
    else:
        time.sleep(secondi)


# ------------------------------------------------------ tensioni e piano
def tensioni():
    """Tensioni della scansione, dalla meno negativa alla piu' negativa, senza doppioni."""
    tratti = SEGMENTI if SEGMENTI is not None else [(V_INIZIO, V_FINE, PASSO)]
    v = [np.linspace(da, a, int(round(abs(a - da) / passo)) + 1) for da, a, passo in tratti]
    v = np.unique(np.round(np.concatenate(v), 6))     # round: evita valori come -1.3100000001
    return v[::-1]                                    # np.unique ordina in crescita: le giro


def controlla_configurazione():
    """Si ferma PRIMA di accendere il laser se la configurazione non ha senso."""
    if MODALITA not in ("curva", "stabilita"):
        raise ValueError('MODALITA deve essere "curva" oppure "stabilita"')
    if ORDINE not in ("salita", "salita_discesa", "casuale"):
        raise ValueError('ORDINE deve essere "salita", "salita_discesa" oppure "casuale"')
    if RANGE_A not in RANGE_V:
        raise ValueError(f"RANGE_A = {RANGE_A!r} non riconosciuto: scegli tra {list(RANGE_V)}")
    if INTERVALLO_STABILITA < N_CAMPIONI * DT + 0.05:
        raise ValueError("INTERVALLO_STABILITA piu' corto di una misura")
    tutte = list(tensioni()) + [V_STABILITA]
    if max(tutte) > 0:
        raise ValueError("Tensioni positive vietate: polarizzerebbero il diodo in inversa")
    if max(abs(v) for v in tutte) > min(V_LIMITE, 2.0):
        raise ValueError(f"Tensione oltre V_LIMITE = {V_LIMITE} V (o i 2 V del generatore)")


def piano_misura(seme):
    """Lista dei punti da misurare, in ordine: (ripetizione, verso, V)."""
    v = tensioni()
    rng = random.Random(seme)
    piano = []
    for rip in range(1, N_RIPETIZIONI + 1):
        if ORDINE == "casuale":
            mescolate = list(v)
            rng.shuffle(mescolate)
            piano += [(rip, "casuale", float(x)) for x in mescolate]
            continue
        piano += [(rip, "salita", float(x)) for x in v]
        if ORDINE == "salita_discesa":
            piano += [(rip, "discesa", float(x)) for x in v[::-1]]
    return piano


def stima_durata(piano):
    """Secondi previsti per tutto il piano (un po' ottimistica)."""
    t_misura = N_CAMPIONI * DT + 0.05
    t_base = ATTESA_BASE + t_misura if MISURA_BASE else 0.0
    t_punto = RIPOSO_TRA_PUNTI + t_base + ATTESA + t_misura
    return len(piano) * t_punto + (N_RIPETIZIONI - 1) * PAUSA_RIPETIZIONI


# ---------------------------------------------------------------- strumento
def range_B():
    """Il fondo scala piu' piccolo che contiene la tensione piu' alta usata, con il 20% di margine."""
    v_max = max(np.abs(tensioni()).max(), abs(V_STABILITA))
    for nome, valore in sorted(RANGE_V.items(), key=lambda kv: kv[1]):
        if valore >= 1.2 * v_max:
            return nome
    return "PS5000A_5V"


def spegni_in_sicurezza(scope):
    """Generatore a 0 V e strumento chiuso; se non risponde, avvisa invece di bloccarsi."""
    try:
        scope.gen_dc(0.0)
        scope.chiudi()
    except Exception as e:
        print(f"ATTENZIONE: non riesco a portare il generatore a 0 V ({e}): scollegate la USB")


def apri_strumento():
    if SIMULA:
        from scope_finto import ScopeFinto
        return ScopeFinto(adesso, attendi, DT)
    if os.name == "nt":                     # Windows: le DLL del driver sono nella cartella dello script
        os.add_dll_directory(os.path.abspath(os.path.dirname(__file__)))
    from labqt_pico import PicoScope
    scope = PicoScope(bit=BIT)
    print(scope.info())
    scope.canale("A", RANGE_A)
    if USA_B:
        scope.canale("B", range_B())
    return scope


# ------------------------------------------------------------------- misura
def misura(scope, tb, n=N_CAMPIONI):
    """Una acquisizione di n campioni: media e deviazione standard di A (e di B); A saturo o no."""
    _, d = scope.blocco(0, n, tb, CANALI)
    m = dict(A=d["A"].mean(), sA=d["A"].std(ddof=1),
             sat=bool(np.abs(d["A"]).max() >= SOGLIA_SAT * RANGE_V[RANGE_A]),
             B=np.nan, sB=np.nan, maxB=np.nan)
    if USA_B:
        m.update(B=d["B"].mean(), sB=d["B"].std(ddof=1), maxB=np.abs(d["B"]).max())
    return m


def corrente_stimata(v_prog, v_B):
    """I = (|V_prog| - |V_B|) / 50 ohm: la tensione che manca al laser cade sui 50 ohm interni."""
    return (abs(v_prog) - abs(v_B)) / R_GENERATORE


def controlla_sicurezza(scope, v, m):
    """Solo con B: generatore a 0 V e stop se B e' scollegato o se tensione/corrente sono troppo alte."""
    if not USA_B:
        return
    i = corrente_stimata(v, m["B"])
    motivo = None
    if abs(v) > 0.1 and abs(m["B"]) < 0.25 * abs(v):
        motivo = f"su B solo {m['B']:+.4f} V: B non vede il generatore (T scollegato?)"
    elif m["maxB"] > V_LIMITE_B:
        motivo = f"|V| su B = {m['maxB']:.3f} V oltre V_LIMITE_B"
    elif i > I_LIMITE:
        motivo = f"corrente stimata {i * 1e3:.1f} mA oltre I_LIMITE"
    if motivo:
        scope.gen_dc(0.0)
        raise RuntimeError(f"V = {v:+.4f} V: {motivo}. Generatore a 0 V, mi fermo")


def spegni_e_misura_base(scope, tb):
    """Laser a 0 V, riposo, poi (se richiesta) la linea di base di A a laser spento.
    Con RIPOSO_TRA_PUNTI = 0 e MISURA_BASE = False non tocca il generatore: il laser resta acceso."""
    if RIPOSO_TRA_PUNTI <= 0 and not MISURA_BASE:
        return np.nan, np.nan
    scope.gen_dc(0.0)
    attendi(RIPOSO_TRA_PUNTI)
    if not MISURA_BASE:
        return np.nan, np.nan
    attendi(ATTESA_BASE)
    m = misura(scope, tb)
    return m["A"], m["sA"]


def accendi(scope, tb, v):
    """Generatore a v; con B, 10 ms di controllo subito, prima di aspettare."""
    scope.gen_dc(v)
    t_on = adesso()
    if USA_B:
        controlla_sicurezza(scope, v, misura(scope, tb, 100))
    return t_on


def misura_punto(scope, tb, v):
    """Base a laser spento -> accensione -> attesa -> misura -> controlli."""
    base, s_base = spegni_e_misura_base(scope, tb)
    t_on = accendi(scope, tb, v)
    attendi(ATTESA)
    m = misura(scope, tb)
    controlla_sicurezza(scope, v, m)
    return m, base, s_base, t_on


# ----------------------------------------------------------------- modalita'
def stampa_punto(r, n_punti):
    testo = f"[{r['indice']:4d}/{n_punti}] rip {r['ripetizione']} {r['verso']:8s} V = {r['V_prog']:+.4f} V"
    testo += f" | A {r['V_A']:+.4f} V"
    if MISURA_BASE:
        testo += f" | base {r['base_A'] * 1e3:+6.1f} mV"
    if USA_B:
        testo += f" | B {r['V_B']:+.4f} V"
    if r["sat_A"]:
        testo += "  <-- A SATURO"
    print(testo)


def esegui_curva(scope, tb, piano, righe):
    """Misura i punti del piano e li aggiunge SUBITO a `righe`: con Ctrl+C restano salvati."""
    t0 = adesso()
    for k, (rip, verso, v) in enumerate(piano, start=1):
        if k > 1 and rip != piano[k - 2][0]:            # e' iniziata una nuova ripetizione
            scope.gen_dc(0.0)
            print(f"--- pausa di {PAUSA_RIPETIZIONI:.0f} s a 0 V ---")
            attendi(PAUSA_RIPETIZIONI)
        m, base, s_base, t_on = misura_punto(scope, tb, v)
        righe.append(dict(indice=k, ripetizione=rip, verso=verso, V_prog=v, t_s=round(t_on - t0, 3),
                          ora=datetime.now().strftime("%H:%M:%S"), V_A=m["A"], sV_A=m["sA"],
                          sat_A=m["sat"], base_A=base, sbase_A=s_base, V_B=m["B"], sV_B=m["sB"]))
        stampa_punto(righe[-1], len(piano))


def esegui_stabilita(scope, tb, righe, extra):
    """Tensione fissa: una misura ogni INTERVALLO_STABILITA s; le basi prima e dopo vanno in `extra`."""
    extra["base_inizio_V"] = spegni_e_misura_base(scope, tb)[0]
    t_on = accendi(scope, tb, V_STABILITA)
    while adesso() - t_on < DURATA_STABILITA:
        t_inizio = adesso()
        m = misura(scope, tb)
        controlla_sicurezza(scope, V_STABILITA, m)
        righe.append(dict(t_s=round(t_inizio - t_on, 3), ora=datetime.now().strftime("%H:%M:%S"),
                          V_A=m["A"], sV_A=m["sA"], sat_A=m["sat"], V_B=m["B"], sV_B=m["sB"]))
        print(f"t = {righe[-1]['t_s']:7.2f} s | A {m['A']:+.4f} V")
        attendi(INTERVALLO_STABILITA - (adesso() - t_inizio))
    extra["base_fine_V"] = spegni_e_misura_base(scope, tb)[0]


# --------------------------------------------------- salvataggio e grafici
def configurazione():
    """Tutti i parametri in MAIUSCOLO di questo file (finiscono in parametri.json)."""
    return {k: v for k, v in globals().items()
            if k.isupper() and k != "RANGE_V" and isinstance(v, (int, float, str, bool, tuple, list, type(None)))}


def salva_csv(cartella, nome, righe):
    with open(cartella / nome, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(righe[0]))
        w.writeheader()
        w.writerows(righe)


def vfd_misurato(righe):
    """VFD di ogni misura, meno la base a laser spento se e' stata misurata."""
    a = np.array([r["V_A"] for r in righe])
    if MISURA_BASE:
        a = a - np.array([r["base_A"] for r in righe])
    return a


def grafico_curva(righe):
    """Ogni misura e' un punto: nessuna media, nessuna linea. Colore = verso, x nere = A saturo."""
    v = np.array([r["V_prog"] for r in righe])
    a = abs(vfd_misurato(righe))
    verso = np.array([r["verso"] for r in righe])
    saturi = np.array([r["sat_A"] for r in righe])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for nome in ("salita", "discesa", "casuale"):
        scelti = verso == nome
        if scelti.any():
            ax.plot(v[scelti], a[scelti], "o", ms=3, label=nome)
    if saturi.any():
        ax.plot(v[saturi], a[saturi], "x", color="k", ms=7, label="A saturo")
    ax.set_xlabel("V programmata (V)")
    ax.set_ylabel("VFD − base (V)" if MISURA_BASE else "VFD (V)")
    ax.grid(True)
    ax.legend()
    return fig


def grafico_stabilita(righe, base):
    """VFD nel tempo a tensione fissa, rispetto alla base misurata prima di accendere."""
    t = np.array([r["t_s"] for r in righe])
    a = np.array([r["V_A"] for r in righe]) - (base if MISURA_BASE else 0.0)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(t, a, "o", ms=3)
    ax.set_xlabel("tempo dall'accensione (s)")
    ax.set_ylabel("VFD − base (V)" if MISURA_BASE else "VFD (V)")
    ax.set_title(f"Stabilità a V = {V_STABILITA:+.3f} V programmati")
    ax.grid(True)
    return fig


def salva_grafico(fig, cartella, nome):
    """Salva il grafico come PNG nella cartella della misura."""
    fig.savefig(cartella / f"{nome}.png", dpi=150, bbox_inches="tight")


# --------------------------------------------------------------------- main
def main():
    controlla_configurazione()
    seme = SEME if SEME is not None else random.randrange(10 ** 6)
    cartella = lq.nuova_cartella_misura(f"{MODALITA}_LV")
    if MODALITA == "curva":
        piano = piano_misura(seme)
        print(f"Curva: {len(piano)} punti, circa {stima_durata(piano) / 60:.1f} min. Uscita: {cartella}")
    else:
        print(f"Stabilita': {DURATA_STABILITA:.0f} s a V = {V_STABILITA:+.3f} V. Uscita: {cartella}")

    scope = apri_strumento()
    righe, extra = [], dict(seme_usato=seme)
    try:
        tb, dt = scope.timebase(DT, N_CAMPIONI)
        scope.trigger_off()                     # in continua niente trigger: acquisisce subito
        extra.update(dt_reale=dt, timebase=tb)
        if MODALITA == "curva":
            esegui_curva(scope, tb, piano, righe)
        else:
            esegui_stabilita(scope, tb, righe, extra)
    finally:                                    # SEMPRE: fine normale, errore o Ctrl+C
        spegni_in_sicurezza(scope)
        lq.salva_parametri(cartella, **configurazione(), **extra)
        if righe:
            salva_csv(cartella, "punti.csv" if MODALITA == "curva" else "stabilita.csv", righe)
        print(f"{len(righe)} misure salvate in {cartella.resolve()}")

    n_saturi = sum(r["sat_A"] for r in righe)
    if n_saturi:
        print(f"ATTENZIONE: {n_saturi} misure con A saturo (colonna sat_A)")
    if MODALITA == "curva":
        fig = grafico_curva(righe)
    else:
        fig = grafico_stabilita(righe, extra["base_inizio_V"])
    salva_grafico(fig, cartella, "dati")
    plt.show()


if __name__ == "__main__":
    main()