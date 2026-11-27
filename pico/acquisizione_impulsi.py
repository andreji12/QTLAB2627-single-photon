#!/usr/bin/env python3
"""
acquisizione_impulsi.py -- Lab QT: curva luce-tensione del laser a IMPULSI. Per ogni ampiezza programmata misura
il plateau della luce (A, fotodiodo) e dell'impulso sul laser (B, dal T sull'uscita del generatore).
Salva in dati/misure_G_M_AAAA/<data_ora>_impulsi_LV/ (punti.csv scritto a ogni punto, parametri.json, dati.png).
Analisi: analisi_Vout_Veff.py (V_out vs V_eff, R = V_eff/V_in) oppure analisi_LV.py (soglia).

Configurazione principale: V_INIZIO / V_FINE / PASSO (o SEGMENTI), N_RIPETIZIONI, DURATA e FREQUENZA degli
impulsi, N_CATTURE, SIMULA (True = senza strumento). Limiti di sicurezza: V_LIMITE, V_LIMITE_B, I_LIMITE.
Uso: python acquisizione_impulsi.py   (Ctrl+C: generatore a 0 V, i punti gia' misurati restano salvati)
"""

import csv
import faulthandler
import os
import random
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

faulthandler.enable()   # se il processo muore (segmentation fault) stampa la riga Python in cui e' successo

# ============================== CONFIGURAZIONE ==============================
SIMULA = False              # True: niente strumento, dati finti

# --- tensioni (ampiezza dell'impulso, programmata, negativa) ---
V_INIZIO = -1.25            # V, primo punto: il MENO negativo
V_FINE = -1.45              # V, ultimo punto: il piu' negativo
PASSO = 0.002               # V
SEGMENTI = None             # oppure [(da, a, passo), ...], es. [(-1.25, -1.32, 0.002), (-1.32, -1.36, 0.001), (-1.36, -1.45, 0.002)]
ORDINE = "salita_discesa"   # "salita", "salita_discesa" oppure "casuale"
N_RIPETIZIONI = 1           # scansioni complete: l'errore di ogni punto viene da qui (3 per la misura buona)
PAUSA_RIPETIZIONI = 10.0    # s a 0 V tra due ripetizioni
SEME = None                 # seme dell'ordine casuale (None: scelto a caso e salvato)

# --- impulsi ---
FREQUENZA = 10e3            # Hz
DURATA = 1000e-9            # s: lunga rispetto alla salita della lettura (~50 ns), per avere un plateau
FINESTRA_PLATEAU = (0.5, 0.95)   # tratto dell'impulso (frazioni di DURATA dal trigger) in cui si media il livello
ATTESA = 0.5                # s tra il cambio di ampiezza e la misura

# --- acquisizione ---
N_CATTURE = 200             # impulsi mediati per punto
BIT = 12                    # 12 bit con A e B: un campione ogni 4 ns
DT = 4e-9                   # s, passo voluto (si usa il piu' lungo disponibile che non lo supera)
MARGINE_PRIMA = 500e-9      # s di linea di base prima del trigger
MARGINE_DOPO = 1000e-9      # s dopo la fine dell'impulso (coda)
FRAZIONE_TRIGGER_B = 0.25   # trigger su B quando l'impulso elettrico arriva a questa frazione della tensione programmata
TIMEOUT_TRIGGER = 3.0       # s: senza trigger il punto viene saltato
RANGE_A = "PS5000A_5V"      # fondo scala del fotodiodo
LIMITE_LETTURA_V = 3.4      # V: oltre questo |valore| l'amplificatore del fotodiodo satura

# --- sicurezza (NON alzare: vedi CLAUDE.md) ---
V_LIMITE = 2.0              # |V| programmato massimo
V_LIMITE_B = 2.0            # |V| massimo misurato sul laser (canale B)
I_LIMITE = 25e-3            # A, corrente massima stimata (datasheet: 28 mA assoluti)
R_GENERATORE = 50.0         # ohm interni del generatore
# ============================================================================

MISURA_BASE = True          # la base di A (prima del trigger) c'e' sempre: analisi_LV.py usa V_A - base_A
CANALI = ("A", "B")
RANGE_V = {"PS5000A_50MV": 0.05, "PS5000A_100MV": 0.1, "PS5000A_200MV": 0.2, "PS5000A_500MV": 0.5,
           "PS5000A_1V": 1.0, "PS5000A_2V": 2.0, "PS5000A_5V": 5.0, "PS5000A_10V": 10.0}


# ------------------------------------------------------ tensioni e piano
def tensioni():
    """Ampiezze della scansione, dalla meno negativa alla piu' negativa, senza doppioni."""
    tratti = SEGMENTI if SEGMENTI is not None else [(V_INIZIO, V_FINE, PASSO)]
    v = [np.linspace(da, a, int(round(abs(a - da) / passo)) + 1) for da, a, passo in tratti]
    v = np.unique(np.round(np.concatenate(v), 6))
    return v[::-1]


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


def controlla_configurazione():
    """Si ferma PRIMA di accendere il generatore se la configurazione non ha senso."""
    if ORDINE not in ("salita", "salita_discesa", "casuale"):
        raise ValueError('ORDINE deve essere "salita", "salita_discesa" oppure "casuale"')
    v = tensioni()
    if v.max() >= 0:
        raise ValueError("Servono ampiezze negative (tensione positiva = diodo polarizzato in inversa)")
    if np.abs(v).max() > min(V_LIMITE, 2.0):
        raise ValueError(f"Ampiezza oltre V_LIMITE = {V_LIMITE} V (o i 2 V del generatore)")
    if not 0 < DURATA < 0.5 / FREQUENZA:
        raise ValueError("DURATA deve stare tra 0 e meta' periodo")
    if not 0 <= FINESTRA_PLATEAU[0] < FINESTRA_PLATEAU[1] <= 1:
        raise ValueError("FINESTRA_PLATEAU deve essere (inizio, fine) con 0 <= inizio < fine <= 1")


def range_B():
    """Fondo scala piu' piccolo che contiene l'ampiezza piu' grande, con il 20% di margine."""
    v_max = np.abs(tensioni()).max()
    for nome, valore in sorted(RANGE_V.items(), key=lambda kv: kv[1]):
        if valore >= 1.2 * v_max:
            return nome
    return "PS5000A_5V"


# ---------------------------------------------------------------- strumento
class ScopeFinto:
    """Laser + fotodiodo simulati: diodo 0.75 V + 7 ohm, soglia 10.1 mA (circa -1.33 V programmati),
    lettura negativa che satura a -3.6 V."""
    rng = np.random.default_rng(1)

    def info(self):
        return {"modello": "simulato"}

    def canale(self, *a, **k):
        pass

    def trigger(self, *a, **k):
        pass

    def timebase(self, dt, n, **k):
        self.dt = dt
        return 0, dt

    def gen_impulsi(self, f, durata, v_impulso, v_riposo=0.0, verbose=True):
        self.v, self.durata = abs(v_impulso), durata
        return f, durata

    def gen_off(self):
        self.v = 0.0

    def rapid_block(self, n_cat, n_pre, n_post, tb, canali, **k):
        t = (np.arange(n_pre + n_post) - n_pre) * self.dt
        corrente = max(0.0, (self.v - 0.75) / 57.0)
        v_laser = self.v - 50.0 * corrente
        luce = 600.0 * max(0.0, corrente - 0.0101) + 2.0 * corrente       # stimolata + spontanea (V su A)
        forma_B = (t >= 0) & (t < self.durata)
        forma_A = (1 - np.exp(-np.clip(t, 0, self.durata) / 15e-9)) * np.exp(-np.clip(t - self.durata, 0, None) / 15e-9)
        rumore = self.rng.standard_normal((2, n_cat, t.size))
        A = np.clip(-luce * forma_A + 0.013 * rumore[0], -3.6, None)
        B = -v_laser * forma_B + 0.002 * rumore[1]
        return t, {"A": A, "B": B}

    def chiudi(self):
        pass


def apri_strumento():
    """PicoScope (o quello finto) con A e B accesi."""
    if SIMULA:
        return ScopeFinto()
    if os.name == "nt":                     # Windows: DLL del driver nella cartella dello script
        os.add_dll_directory(os.path.abspath(os.path.dirname(__file__)))
    from labqt_pico import PicoScope
    scope = PicoScope(bit=BIT)
    try:
        print(scope.info())
        scope.canale("A", RANGE_A)
        scope.canale("B", range_B())
    except Exception:
        scope.chiudi()                      # altrimenti il PicoScope resta aperto e il run dopo non lo trova
        raise
    return scope


def spegni_in_sicurezza(scope):
    """Generatore a 0 V e strumento chiuso; se non risponde, avvisa invece di bloccarsi."""
    try:
        scope.chiudi()                      # chiudi() porta anche il generatore a 0 V
    except Exception as e:
        print(f"ATTENZIONE: non riesco a chiudere lo strumento ({e}): scollegate la USB")


def attendi(secondi):
    """Aspetta tenendo viva la finestra del grafico (con time.sleep Windows la dichiara 'non risponde')."""
    if not SIMULA:
        plt.pause(secondi)


# ------------------------------------------------------------------- misura
def prepara_acquisizione(scope):
    """Passo e numero di campioni, uguali per tutti i punti. Restituisce (tb, dt, n_pre, n_post)."""
    n_pre = int(round(MARGINE_PRIMA / DT))
    n_post = int(round((DURATA + MARGINE_DOPO) / DT))
    tb, dt = scope.timebase(DT, n_pre + n_post, non_oltre=True)
    return tb, dt, int(round(MARGINE_PRIMA / dt)), int(round((DURATA + MARGINE_DOPO) / dt))


def livelli(X, t, n_pre):
    """Per ogni cattura: base (primi 3/4 del pre-trigger) e livello medio nel plateau dell'impulso."""
    base = X[:, : max(n_pre * 3 // 4, 5)].mean(axis=1)
    nel_plateau = (t >= FINESTRA_PLATEAU[0] * DURATA) & (t <= FINESTRA_PLATEAU[1] * DURATA)
    return base, X[:, nel_plateau].mean(axis=1)


def misura(scope, v, acq):
    """Impulsi ad ampiezza v, N_CATTURE catture, livelli di A e B. None se il trigger non arriva."""
    tb, dt, n_pre, n_post = acq
    scope.gen_impulsi(FREQUENZA, DURATA, v, 0.0, verbose=False)
    scope.trigger("B", FRAZIONE_TRIGGER_B * v, "falling")
    attendi(ATTESA)
    try:
        t, d = scope.rapid_block(N_CATTURE, n_pre, n_post, tb, CANALI, timeout=TIMEOUT_TRIGGER)
    except TimeoutError:
        return None
    base_A, plateau_A = livelli(d["A"], t, n_pre)
    base_B, plateau_B = livelli(d["B"], t, n_pre)
    ampiezza_A = plateau_A - base_A
    ampiezza_B = plateau_B - base_B
    return dict(V_A=plateau_A.mean(), base_A=base_A.mean(), sV_A=ampiezza_A.std(ddof=1),
                V_B=ampiezza_B.mean(), sV_B=ampiezza_B.std(ddof=1), maxB=np.abs(d["B"]).max(),
                sat_A=bool(np.abs(d["A"]).max() >= LIMITE_LETTURA_V),
                t=t, media_A=d["A"].mean(axis=0), media_B=d["B"].mean(axis=0))


def corrente_stimata(v_prog, v_B):
    """I = (|V_prog| - |V_B|) / 50 ohm: la tensione che manca al laser cade sui 50 ohm interni."""
    return (abs(v_prog) - abs(v_B)) / R_GENERATORE


def controlla_sicurezza(scope, v, m):
    """Generatore a 0 V e stop se B non vede il generatore o se tensione/corrente sono troppo alte."""
    i = corrente_stimata(v, m["V_B"])
    motivo = None
    if abs(v) > 0.1 and abs(m["V_B"]) < 0.25 * abs(v):
        motivo = f"su B solo {m['V_B']:+.3f} V: B non vede il generatore (T scollegato?)"
    elif m["maxB"] > V_LIMITE_B:
        motivo = f"|V| su B = {m['maxB']:.3f} V oltre V_LIMITE_B"
    elif i > I_LIMITE:
        motivo = f"corrente stimata {i * 1e3:.1f} mA oltre I_LIMITE"
    if motivo:
        scope.gen_off()
        raise RuntimeError(f"V = {v:+.4f} V: {motivo}. Generatore a 0 V, mi fermo")


def rapporto_B_uscita(v_prog, v_B):
    """V_B / V_prog: frazione della tensione a vuoto del generatore che arriva al laser (1 = nessun carico)."""
    return v_B / v_prog if v_prog != 0 else np.nan


def resistenza_carico(v_prog, v_B):
    """R_carico = |V_B| / I = 50 ohm * r / (1 - r): resistenza statica vista dal generatore (non differenziale)."""
    i = corrente_stimata(v_prog, v_B)
    return abs(v_B) / i if i > 0 else np.nan


# ----------------------------------------------------------------- scansione
def riga(k, rip, verso, v, m, t0):
    return dict(indice=k, ripetizione=rip, verso=verso, V_prog=v, t_s=round(datetime.now().timestamp() - t0, 2),
                ora=datetime.now().strftime("%H:%M:%S"), V_A=m["V_A"], sV_A=m["sV_A"], sat_A=m["sat_A"],
                base_A=m["base_A"], V_B=m["V_B"], sV_B=m["sV_B"],
                I_mA=corrente_stimata(v, m["V_B"]) * 1e3, rapporto_B_uscita=rapporto_B_uscita(v, m["V_B"]),
                R_carico_ohm=resistenza_carico(v, m["V_B"]))


def stampa_punto(r, n_punti):
    print(f"[{r['indice']:4d}/{n_punti}] rip {r['ripetizione']} {r['verso']:8s} V = {r['V_prog']:+.4f} V | "
          f"A {(r['V_A'] - r['base_A']) * 1e3:+8.1f} mV | B {r['V_B']:+.3f} V | I {r['I_mA']:5.2f} mA | "
          f"B/usc {r['rapporto_B_uscita']:.4f} | R {r['R_carico_ohm']:6.1f} ohm{'  <-- A SATURO' if r['sat_A'] else ''}")


def esegui(scope, piano, acq, righe, grafico, cartella):
    """Misura i punti del piano; ogni punto va SUBITO in punti.csv: restano salvati anche se il processo muore."""
    t0 = datetime.now().timestamp()
    for k, (rip, verso, v) in enumerate(piano, start=1):
        if k > 1 and rip != piano[k - 2][0]:
            scope.gen_off()
            print(f"--- pausa di {PAUSA_RIPETIZIONI:.0f} s a 0 V ---")
            attendi(PAUSA_RIPETIZIONI)
        m = misura(scope, v, acq)
        if m is None:
            print(f"[{k:4d}/{len(piano)}] V = {v:+.4f} V: nessun trigger su B in {TIMEOUT_TRIGGER:g} s: salto")
            continue
        controlla_sicurezza(scope, v, m)
        righe.append(riga(k, rip, verso, v, m, t0))
        salva_csv(cartella, righe)
        stampa_punto(righe[-1], len(piano))
        aggiorna_grafico(grafico, m, righe)


# ------------------------------------------------------------------ grafici
def prepara_grafico():
    """Finestra dal vivo: impulsi medi dell'ultimo punto (A e B) e ampiezza di A vs |V programmata|."""
    plt.ion()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    plt.pause(0.1)
    return fig, ax


def aggiorna_grafico(grafico, m, righe):
    fig, ax = grafico
    ax[0].cla()
    ax[0].plot(m["t"] * 1e9, m["media_A"], label="A (luce)")
    ax[0].plot(m["t"] * 1e9, m["media_B"], label="B (sul laser)")
    ax[0].axvspan(FINESTRA_PLATEAU[0] * DURATA * 1e9, FINESTRA_PLATEAU[1] * DURATA * 1e9, color="0.9", label="plateau")
    ax[0].set(xlabel="t dal trigger (ns)", ylabel="V", title=f"V = {righe[-1]['V_prog']:+.4f} V")
    ax[0].legend(fontsize=8)
    ax[1].cla()
    v = np.array([abs(r["V_prog"]) for r in righe])
    a = np.array([r["V_A"] - r["base_A"] for r in righe])
    ax[1].plot(v, a, "o", ms=3)
    ax[1].set(xlabel="|V programmata| (V)", ylabel="ampiezza di A (V)")
    for x in ax:
        x.grid(alpha=0.3)
    fig.canvas.draw_idle()
    plt.pause(0.05)


def grafico_finale(righe):
    """Ampiezza di A, rapporto B/uscita e R_carico vs |V programmata|, per verso; x nere = A saturo."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for verso in ("salita", "discesa", "casuale"):
        sel = [r for r in righe if r["verso"] == verso]
        if not sel:
            continue
        v = np.array([abs(r["V_prog"]) for r in sel])
        ax[0].plot(v, [r["V_A"] - r["base_A"] for r in sel], "o", ms=3, label=verso)
        ax[1].plot(v, [r["rapporto_B_uscita"] for r in sel], "o", ms=3, label=verso)
        ax[2].plot(v, [r["R_carico_ohm"] for r in sel], "o", ms=3, label=verso)
    saturi = [r for r in righe if r["sat_A"]]
    if saturi:
        ax[0].plot([abs(r["V_prog"]) for r in saturi], [r["V_A"] - r["base_A"] for r in saturi], "x", color="k",
                   ms=7, label="A saturo")
    ax[0].set(xlabel="|V programmata| (V)", ylabel="ampiezza di A, base tolta (V)")
    ax[1].set(xlabel="|V programmata| (V)", ylabel="V_B / V_prog")
    ax[2].set(xlabel="|V programmata| (V)", ylabel="R_carico = |V_B| / I (ohm)", yscale="log")
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------- salvataggio
def configurazione():
    """Tutti i parametri in MAIUSCOLO di questo file (finiscono in parametri.json)."""
    return {k: v for k, v in globals().items()
            if k.isupper() and k != "RANGE_V" and isinstance(v, (int, float, str, bool, tuple, list, type(None)))}


def salva_csv(cartella, righe):
    with open(cartella / "punti.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(righe[0]))
        w.writeheader()
        w.writerows(righe)


# --------------------------------------------------------------------- main
def main():
    controlla_configurazione()
    seme = SEME if SEME is not None else random.randrange(10 ** 6)
    piano = piano_misura(seme)
    cartella = lq.nuova_cartella_misura("impulsi_LV")
    print(f"{len(piano)} punti, impulsi da {DURATA*1e9:.0f} ns a {FREQUENZA/1e3:g} kHz, "
          f"circa {len(piano) * (ATTESA + 0.3) / 60:.1f} min. Uscita: {cartella}")
    scope = apri_strumento()
    righe, extra = [], dict(seme_usato=seme)
    try:
        acq = prepara_acquisizione(scope)
        extra.update(dt_reale=acq[1], n_pre=acq[2], n_post=acq[3])
        lq.salva_parametri(cartella, **configurazione(), **extra)   # subito: c'e' anche se il processo muore
        esegui(scope, piano, acq, righe, prepara_grafico(), cartella)
    except KeyboardInterrupt:
        print("\nFermato con Ctrl+C")
    finally:                                # SEMPRE: fine normale, errore o Ctrl+C
        spegni_in_sicurezza(scope)
        lq.salva_parametri(cartella, **configurazione(), **extra)
        if righe:
            salva_csv(cartella, righe)
        print(f"Generatore a 0 V. {len(righe)} punti salvati in {cartella.resolve()}")

    if righe:
        n_saturi = sum(r["sat_A"] for r in righe)
        if n_saturi:
            print(f"ATTENZIONE: {n_saturi} punti con A saturo (colonna sat_A): attenuate la luce")
        grafico_finale(righe).savefig(cartella / "dati.png", dpi=150, bbox_inches="tight")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()