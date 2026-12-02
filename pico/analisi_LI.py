#!/usr/bin/env python3
"""
acquisizione_LI.py -- Lab QT: luce del laser (fotodiodo, V_out su A) in funzione della CORRENTE nel laser, in continua.
La corrente si ricava da B (T BNC sull'uscita del generatore): I = (|V_in| - |V_B|) / 50 ohm, con V_in la tensione
programmata (a vuoto) e 50 ohm interni del generatore. Scala di I NON calibrata (V_in e 50 ohm presi per esatti).

Salva in dati/misure_G_M_AAAA/<data_ora>_LI_LV/ (punti.csv, parametri.json, LI.png) e disegna i punti dal vivo.
Il formato di punti.csv e' quello di acquisizione_LV.py: si analizza con analisi_LV.py (ASSE_X = "corrente").
Nella cartella servono labqt_pico.py, uomo_lucertola_freddo.py e, solo con SIMULA = True, scope_finto.py.
Uso: python acquisizione_LI.py   (Ctrl+C: generatore a 0 V, i punti gia' misurati restano salvati)
"""

import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
SIMULA = False              # True: niente strumento, dati finti (scope_finto.py)

# --- scansione ---
V_INIZIO = -1.250           # V programmati, primo punto: il MENO negativo (laser spento)
V_FINE = -1.450             # V programmati, ultimo punto: il piu' negativo
PASSO = 0.002               # V
SALITA_DISCESA = True       # True: ogni ripetizione va da V_INIZIO a V_FINE e torna indietro
N_RIPETIZIONI = 3           # scansioni complete: l'errore di ogni punto viene da qui
PAUSA_RIPETIZIONI = 10.0    # s a 0 V tra due ripetizioni
MISURA_BASE = True          # A a laser spento all'inizio di ogni ripetizione (la usa anche analisi_LV.py)

# --- acquisizione ---
ATTESA = 1.0                # s tra il cambio di tensione e la misura
N_CAMPIONI = 2000           # campioni per misura
DT = 100e-6                 # s: 2000 x 100 us = 200 ms = 10 periodi dei 50 Hz (il ronzio si media via)
RANGE_A = "PS5000A_5V"      # fondo scala del fotodiodo
N_TACCHE_V_IN = 8           # tacche con il valore di |V_in| sull'asse x in alto del grafico
LIMITE_LETTURA_V = 3.4      # V: oltre questo |valore| e' l'amplificatore del fotodiodo a saturare (-3.45/-3.6 V)

# --- sicurezza (NON alzare) ---
V_LIMITE = 2.0              # |V| programmato massimo
V_LIMITE_B = 2.0            # |V| massimo sul laser (canale B)
I_LIMITE = 25e-3            # A, corrente massima (datasheet: 28 mA assoluti)
R_GENERATORE = 50.0         # ohm interni del generatore
V_DIODO_MIN = 0.8           # V, tensione minima del laser acceso: stima della corrente prima di partire
# ============================================================================

BIT = 15                    # 15 bit: la risoluzione piu' alta con due canali accesi
CANALI = ("A", "B")
RANGE_V = {"PS5000A_500MV": 0.5, "PS5000A_1V": 1.0, "PS5000A_2V": 2.0, "PS5000A_5V": 5.0, "PS5000A_10V": 10.0}
SOGLIA_SAT = 0.98           # A "saturo" anche se un campione arriva al 98% del fondo scala del PicoScope
_orologio_finto = [0.0]     # in simulazione il tempo avanza senza aspettare davvero


# ------------------------------------------------------------------ tempo
def adesso():
    return _orologio_finto[0] if SIMULA else time.time()


def attendi(secondi):
    """Aspetta tenendo viva la finestra del grafico (con time.sleep Windows la dichiara 'non risponde')."""
    if secondi <= 0:
        return
    if SIMULA:
        _orologio_finto[0] += secondi
    else:
        plt.pause(secondi)


# ------------------------------------------------------ tensioni e piano
def tensioni():
    """Tensioni dalla meno negativa alla piu' negativa, con passo esatto PASSO."""
    n = int(round(abs(V_FINE - V_INIZIO) / PASSO))
    return np.round(V_INIZIO - np.sign(V_INIZIO - V_FINE) * PASSO * np.arange(n + 1), 6)


def piano_misura():
    """Lista dei punti in ordine di misura: (ripetizione, verso, V)."""
    v = tensioni()
    piano = []
    for rip in range(1, N_RIPETIZIONI + 1):
        piano += [(rip, "salita", float(x)) for x in v]
        if SALITA_DISCESA:
            piano += [(rip, "discesa", float(x)) for x in v[::-1]]
    return piano


def controlla_configurazione():
    """Si ferma PRIMA di accendere il laser se la configurazione non ha senso o non e' sicura."""
    v = tensioni()
    if v.max() > 0:
        raise ValueError("Tensioni positive vietate: polarizzerebbero il diodo in inversa")
    if np.abs(v).max() > min(V_LIMITE, 2.0):
        raise ValueError(f"Tensione oltre V_LIMITE = {V_LIMITE} V (o i 2 V del generatore)")
    i_max = (np.abs(v).max() - V_DIODO_MIN) / R_GENERATORE
    if i_max > I_LIMITE:
        raise ValueError(f"Con {np.abs(v).max()} V la corrente puo' arrivare a {i_max * 1e3:.1f} mA, oltre I_LIMITE")


# ---------------------------------------------------------------- strumento
def range_B():
    """Fondo scala piu' piccolo che contiene la tensione piu' alta (laser spento: B = V programmata), +20%."""
    for nome, valore in sorted(RANGE_V.items(), key=lambda kv: kv[1]):
        if valore >= 1.2 * np.abs(tensioni()).max():
            return nome
    return "PS5000A_5V"


def apri_strumento():
    if SIMULA:
        from scope_finto import ScopeFinto
        return ScopeFinto(adesso, attendi, DT)
    if os.name == "nt":                     # Windows: le DLL del driver nella cartella dello script
        os.add_dll_directory(os.path.abspath(os.path.dirname(__file__)))
    from labqt_pico import PicoScope
    scope = PicoScope(bit=BIT)
    print(scope.info())
    scope.canale("A", RANGE_A)
    scope.canale("B", range_B())
    return scope


def spegni_in_sicurezza(scope):
    """Generatore a 0 V e strumento chiuso; se non risponde, avvisa invece di bloccarsi."""
    try:
        scope.gen_dc(0.0)
        scope.chiudi()
    except Exception as e:
        print(f"ATTENZIONE: non riesco a portare il generatore a 0 V ({e}): scollegate la USB")


# ------------------------------------------------------------------- misura
def misura(scope, tb, n=N_CAMPIONI):
    """Una acquisizione: media e deviazione standard dei campioni di A e di B, massimo di |B|, A saturo o no."""
    _, d = scope.blocco(0, n, tb, CANALI)
    return dict(A=d["A"].mean(), sA=d["A"].std(ddof=1), B=d["B"].mean(), sB=d["B"].std(ddof=1),
                maxB=np.abs(d["B"]).max(), sat=saturo(d["A"]))


def saturo(A):
    """True se A arriva al tetto dell'amplificatore del fotodiodo o al fondo scala del PicoScope."""
    return bool(np.abs(A).max() >= min(LIMITE_LETTURA_V, SOGLIA_SAT * RANGE_V[RANGE_A]))


def corrente(v_in, v_B):
    """I = (|V_in| - |V_B|) / R_GENERATORE: la tensione che manca al laser cade sui 50 ohm interni (A)."""
    return (abs(v_in) - abs(v_B)) / R_GENERATORE


def controlla_sicurezza(scope, v, m):
    """Generatore a 0 V e stop se B non vede il generatore o se tensione/corrente sono troppo alte."""
    motivo = None
    if abs(v) > 0.1 and abs(m["B"]) < 0.25 * abs(v):
        motivo = f"su B solo {m['B']:+.4f} V: B non vede il generatore (T scollegato?)"
    elif m["maxB"] > V_LIMITE_B:
        motivo = f"|V| su B = {m['maxB']:.3f} V oltre V_LIMITE_B"
    elif corrente(v, m["B"]) > I_LIMITE:
        motivo = f"corrente {corrente(v, m['B']) * 1e3:.1f} mA oltre I_LIMITE"
    if motivo:
        scope.gen_dc(0.0)
        raise RuntimeError(f"V = {v:+.4f} V: {motivo}. Generatore a 0 V, mi fermo")


def misura_base(scope, tb):
    """A a laser spento (generatore a 0 V): l'offset della lettura del fotodiodo."""
    scope.gen_dc(0.0)
    attendi(ATTESA)
    return misura(scope, tb)["A"]


def misura_punto(scope, tb, v):
    """Generatore a v -> controllo rapido (10 ms) -> attesa -> misura -> controllo."""
    scope.gen_dc(v)
    controlla_sicurezza(scope, v, misura(scope, tb, 100))
    attendi(ATTESA)
    m = misura(scope, tb)
    controlla_sicurezza(scope, v, m)
    return m


# ----------------------------------------------------------- grafico dal vivo
def prepara_grafico():
    """Una linea di soli punti per verso (aggiornata a ogni misura), una per A saturo e l'asse x in alto per V_in."""
    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    linee = {nome: ax.plot([], [], "o", ms=3, label=nome)[0] for nome in ("salita", "discesa")}
    linee["saturo"] = ax.plot([], [], "x", color="k", ms=7, label="A saturo")[0]
    ax.set_xlabel("corrente nel laser I = (|V_in| − |V_B|) / 50 Ω  (mA)")
    ax.set_ylabel("V_out − base (V)" if MISURA_BASE else "V_out (V)")
    ax.grid(True)
    ax.legend()
    ax_V_in = ax.twiny()                    # secondo asse x, in alto: stessa scala in mA, etichette in V_in
    ax_V_in.set_xlabel("|V_in| programmata (V)")
    return fig, ax, ax_V_in, linee


def tacche_V_in(righe):
    """Per ogni V_in misurata finora: la corrente media (su ripetizioni e versi). Ne tiene N_TACCHE_V_IN equispaziate."""
    v_in = np.array([abs(r["V_prog"]) for r in righe])
    I = np.array([r["I_mA"] for r in righe])
    valori = np.unique(v_in)
    I_medie = np.array([I[v_in == v].mean() for v in valori])
    scelte = np.unique(np.linspace(0, len(valori) - 1, min(N_TACCHE_V_IN, len(valori))).round().astype(int))
    return I_medie[scelte], valori[scelte]


def aggiorna_asse_V_in(ax, ax_V_in, righe):
    """L'asse in alto ha gli stessi limiti di quello in basso; le tacche stanno alla corrente di ogni V_in."""
    I_tacche, v_tacche = tacche_V_in(righe)
    ax_V_in.set_xlim(ax.get_xlim())
    ax_V_in.set_xticks(I_tacche)
    ax_V_in.set_xticklabels([f"{v:.3f}" for v in v_tacche])


def aggiorna_grafico(ax, ax_V_in, linee, righe):
    """Ridisegna tutti i punti misurati finora: x = I, y = A (meno la base della ripetizione)."""
    I = np.array([r["I_mA"] for r in righe])
    y = np.array([r["V_A"] - (r["base_A"] if MISURA_BASE else 0.0) for r in righe])
    verso = np.array([r["verso"] for r in righe])
    sat_A = np.array([r["sat_A"] for r in righe])
    for nome in ("salita", "discesa"):
        linee[nome].set_data(I[verso == nome], y[verso == nome])
    linee["saturo"].set_data(I[sat_A], y[sat_A])
    ax.relim()
    ax.autoscale_view()
    aggiorna_asse_V_in(ax, ax_V_in, righe)
    plt.pause(0.01)


# ------------------------------------------------------------------- scansione
def esegui(scope, tb, piano, righe, ax, ax_V_in, linee):
    """Misura i punti del piano e li aggiunge SUBITO a righe: con Ctrl+C restano salvati."""
    t0, base = adesso(), np.nan
    for k, (rip, verso, v) in enumerate(piano, start=1):
        if k == 1 or rip != piano[k - 2][0]:            # inizia una ripetizione
            if k > 1:
                scope.gen_dc(0.0)
                attendi(PAUSA_RIPETIZIONI)
            base = misura_base(scope, tb) if MISURA_BASE else np.nan
        m = misura_punto(scope, tb, v)
        righe.append(dict(indice=k, ripetizione=rip, verso=verso, V_prog=v, t_s=round(adesso() - t0, 3),
                          V_A=m["A"], sV_A=m["sA"], sat_A=m["sat"], base_A=base, V_B=m["B"], sV_B=m["sB"],
                          I_mA=corrente(v, m["B"]) * 1e3))
        r = righe[-1]
        print(f"[{k:4d}/{len(piano)}] rip {rip} {verso:8s} V_in {v:+.4f} V | B {r['V_B']:+.4f} V | "
              f"I {r['I_mA']:6.3f} mA | A {r['V_A']:+.4f} V{'  <-- A SATURO' if r['sat_A'] else ''}")
        aggiorna_grafico(ax, ax_V_in, linee, righe)


# ------------------------------------------------------------------ salvataggio
def configurazione():
    """Tutti i parametri in MAIUSCOLO di questo file (finiscono in parametri.json)."""
    return {k: v for k, v in globals().items()
            if k.isupper() and k != "RANGE_V" and isinstance(v, (int, float, str, bool, tuple, list))}


def salva_csv(cartella, righe):
    with open(cartella / "punti.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(righe[0]))
        w.writeheader()
        w.writerows(righe)


# --------------------------------------------------------------------- main
def main():
    controlla_configurazione()
    piano = piano_misura()
    cartella = lq.nuova_cartella_misura("LI_LV")
    print(f"{len(piano)} punti ({N_RIPETIZIONI} ripetizioni), circa {len(piano) * (ATTESA + 0.3) / 60:.0f} min. "
          f"Uscita: {cartella}")
    fig, ax, ax_V_in, linee = prepara_grafico()
    scope = apri_strumento()
    righe, extra = [], {}
    try:
        tb, dt = scope.timebase(DT, N_CAMPIONI)
        scope.trigger_off()                     # in continua niente trigger: acquisisce subito
        extra = dict(dt_reale=dt, timebase=tb, RANGE_B=range_B())
        esegui(scope, tb, piano, righe, ax, ax_V_in, linee)
    except KeyboardInterrupt:
        print("\nFermato con Ctrl+C")
    finally:                                    # SEMPRE: fine normale, errore o Ctrl+C
        spegni_in_sicurezza(scope)
        lq.salva_parametri(cartella, **configurazione(), **extra)
        if righe:
            salva_csv(cartella, righe)
            fig.savefig(cartella / "LI.png", dpi=150, bbox_inches="tight")
        print(f"Generatore a 0 V. {len(righe)} punti salvati in {cartella.resolve()}")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()