#!/usr/bin/env python3
"""
scansione_onde_quadre.py -- Lab QT: catena completa generatore -> laser -> fotodiodo (solo canale A).
Impulsi a ampiezza fissa e durate diverse; per ogni durata N_CATTURE impulsi con trigger sulla luce.
Salva in dati/misure_G_M_AAAA/<data_ora>_onde_quadre/ (onde_XX.npz, riassunto.csv/png, vivo_XX.png).
Analisi: analisi_impulsi_A.py.

Configurazione principale: AMPIEZZA_VPP, DURATE, FREQUENZA, SOGLIA_TRIGGER_A, N_CATTURE, SIMULA.
Uso: python scansione_onde_quadre.py   (Ctrl+C: generatore a 0 V, le durate gia' misurate restano salvate)
"""

import csv
import json
import math
import os

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
SIMULA = False

# --- generatore ---
FREQUENZA = 10e3                        # Hz: fissa, cambia solo la durata (duty cycle = durata x FREQUENZA)
AMPIEZZA_VPP = 1.40                     # V programmati: impulso a -1.40 V, riposo a 0 V (soglia DC ~1.335 V)
DURATE = np.array([1000, 900, 800, 700, 600, 500, 400, 300, 200])*1e-9   # s, multipli di 5 ns (passo del generatore a 10 kHz)

# --- canale A e trigger ---
RANGE_A = "PS5000A_5V"                  # fondo scala del fotodiodo (la lettura arriva a circa -3.6 V)
LIMITE_LETTURA_V = 3.4                  # V: oltre questo |valore| l'amplificatore del fotodiodo satura (tetto -3.45/-3.6 V)
SOGLIA_TRIGGER_A = -0.15                # V: il trigger scatta quando la luce scende sotto questo valore...
DIREZIONE_TRIGGER_A = "falling"         # ...scendendo (impulso di luce negativo). Rumore: ~13 mV rms, picchi ~80 mV
TIMEOUT_TRIGGER = 3.0                   # s: senza trigger entro questo tempo, la durata viene saltata
AUTO_TRIGGER_MS = 0                     # 0 per le misure vere. Solo per provare senza segnale: 1 (catture
                                        # NON allineate all'impulso, la media non ha senso)

# --- acquisizione ---
N_CATTURE = 500                         # impulsi per durata: la media toglie il rumore
BIT = 12                                # 12 bit con il solo A: un campione ogni 2 ns
DT_MIN = 2e-9                           # s, passo di campionamento piu' fine
PUNTI_PER_IMPULSO = 200                 # almeno tanti punti sull'impulso (passo <= durata / 200), se lo strumento ci arriva
N_MARGINE = 250                         # margine prima e dopo l'impulso = N_MARGINE x max(DT_MIN, durata / PUNTI_PER_IMPULSO),
                                        # cioe' 1.25 x durata (minimo 500 ns): linea di base e coda
T_ASSESTAMENTO = 0.5                    # s dopo ogni cambio del generatore
N_TRACCE_VISTE = 20                     # tracce singole nel grafico dal vivo (oltre alla media)
# ============================================================================

RANGE_V = {"PS5000A_10MV": 0.01, "PS5000A_20MV": 0.02, "PS5000A_50MV": 0.05, "PS5000A_100MV": 0.1,
           "PS5000A_200MV": 0.2, "PS5000A_500MV": 0.5, "PS5000A_1V": 1.0, "PS5000A_2V": 2.0,
           "PS5000A_5V": 5.0, "PS5000A_10V": 10.0, "PS5000A_20V": 20.0}
SOGLIA_SATURAZIONE = 0.98               # A "saturo" anche se un campione arriva al 98% del fondo scala del PicoScope


# ------------------------------------------------------------- controlli
def controlla_configurazione():
    """Si ferma PRIMA di accendere il generatore se qualcosa non ha senso."""
    if RANGE_A not in RANGE_V:
        raise ValueError(f"RANGE_A = {RANGE_A!r} non riconosciuto: scegli tra {list(RANGE_V)}")
    if not 0 < AMPIEZZA_VPP <= 2.0:
        raise ValueError("AMPIEZZA_VPP deve stare in (0, 2] V: il generatore esce al massimo a 2 V")
    for durata in DURATE:
        if not 0 < durata < 1 / FREQUENZA:
            raise ValueError(f"durata {durata} s fuori dal periodo 1/FREQUENZA = {1 / FREQUENZA} s")
    if abs(SOGLIA_TRIGGER_A) >= min(RANGE_V[RANGE_A], LIMITE_LETTURA_V):
        raise ValueError("SOGLIA_TRIGGER_A fuori dal fondo scala di A")


# ------------------------------------------------------------- strumento
class ScopeFinto:
    """Stessa interfaccia di labqt_pico.PicoScope, con impulsi di luce simulati."""
    rng = np.random.default_rng(0)

    def info(self):
        return {"modello": "simulato"}

    def canale(self, *a, **k):
        pass

    def gen_impulsi(self, f, durata, v_impulso, v_riposo=0.0, verbose=True):
        m = max(1, math.ceil(200e6 / (f * 32768)))
        n = int(round(200e6 / (f * m)))
        self.w = max(1, round(durata * 200e6 / m)) * m / 200e6
        if verbose:
            print(f"gen_impulsi (simulato): f = {200e6 / (n * m):.4g} Hz, durata = {self.w*1e9:.1f} ns")
        return 200e6 / (n * m), self.w

    def timebase(self, dt, n, **k):
        self.dt = dt
        return 0, dt

    def trigger(self, *a, **k):
        pass

    def rapid_block(self, n_cat, n_pre, n_post, tb, canali, **k):
        t = (np.arange(n_pre + n_post) - n_pre) * self.dt
        tau = 3e-9
        s = (1 - np.exp(-np.clip(t, 0, self.w) / tau)) * np.exp(-np.clip(t - self.w, 0, None) / tau)
        return t, {"A": -2.0 * s + 1e-2 * self.rng.standard_normal((n_cat, t.size))}

    def chiudi(self):
        pass


def apri_strumento():
    """PicoScope (o quello finto) con il solo canale A acceso."""
    if SIMULA:
        return ScopeFinto()
    if os.name == "nt":                     # solo Windows: DLL del driver nella cartella dello script
        os.add_dll_directory(os.path.abspath(os.path.dirname(__file__)))
    from labqt_pico import PicoScope
    scope = PicoScope(bit=BIT)
    try:
        print(scope.info())
        scope.canale("A", RANGE_A)
        scope.trigger("A", SOGLIA_TRIGGER_A, DIREZIONE_TRIGGER_A, auto_ms=AUTO_TRIGGER_MS)
    except Exception:
        scope.chiudi()                      # altrimenti il PicoScope resta aperto e il run dopo non lo trova
        raise
    return scope


def finestra(durata, f_reale):
    """Passo voluto e margine (s) prima/dopo l'impulso: fine per l'impulso, senza sconfinare nel successivo."""
    dt_voluto = max(DT_MIN, durata / PUNTI_PER_IMPULSO)
    margine_s = min(N_MARGINE * dt_voluto, 0.8 * (1 / f_reale - durata))
    return dt_voluto, margine_s


def campioni(durata, margine_s, dt):
    """Campioni prima del trigger (margine) e dopo (impulso + margine) con il passo dt."""
    n_pre = int(round(margine_s / dt))
    return n_pre, math.ceil(durata / dt) + n_pre


def acquisisci(scope, durata):
    """Imposta l'impulso, aspetta, acquisisce N_CATTURE impulsi. Restituisce (f_reale, durata, t, A, n_pre) o None."""
    f_reale, durata = scope.gen_impulsi(FREQUENZA, durata, -AMPIEZZA_VPP, 0.0)
    attendi(T_ASSESTAMENTO)
    dt_voluto, margine_s = finestra(durata, f_reale)
    n_pre, n_post = campioni(durata, margine_s, dt_voluto)
    tb, dt = scope.timebase(dt_voluto, n_pre + n_post, non_oltre=True)   # passo piu' lungo <= dt_voluto
    n_pre, n_post = campioni(durata, margine_s, dt)       # il driver puo' dare un passo piu' lungo
    try:
        t, d = scope.rapid_block(N_CATTURE, n_pre, n_post, tb, ("A",), timeout=TIMEOUT_TRIGGER)
    except TimeoutError:
        return None
    return f_reale, durata, t, d["A"], n_pre


# ------------------------------------------------------- misure veloci
def picco_A(A, n_pre):
    """Picco dell'impulso medio rispetto alla linea di base (V), con il segno: il punto piu' lontano
    dalla base. Controllo veloce: l'analisi vera e' in analisi_impulsi_A.py."""
    media = A.mean(axis=0)
    base = media[: max(n_pre * 3 // 4, 10)].mean()
    scarto = media - base
    return scarto[np.argmax(np.abs(scarto))], base


def saturo(A):
    """True se un campione arriva al fondo scala del PicoScope o al tetto dell'amplificatore del fotodiodo.
    In saturazione l'impulso sembra quadro e si allunga: quella durata non e' una misura valida."""
    limite = min(SOGLIA_SATURAZIONE * RANGE_V[RANGE_A], LIMITE_LETTURA_V)
    return bool(np.abs(A).max() >= limite)


# ------------------------------------------------------- grafico dal vivo
def prepara_vivo():
    """Finestra del grafico dal vivo, disegnata subito."""
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("in attesa della prima acquisizione...")
    plt.pause(0.1)
    return fig, ax


def attendi(secondi):
    """Aspetta tenendo viva la finestra del grafico (con time.sleep Windows la dichiara 'non risponde')."""
    if SIMULA:
        return
    plt.pause(secondi)


def mostra_vivo(fig, ax, t, A, titolo):
    """N_TRACCE_VISTE tracce singole in grigio e la media di tutte le catture in rosso."""
    ax.cla()
    for traccia in A[:N_TRACCE_VISTE]:
        ax.plot(t * 1e9, traccia * 1e3, color="0.75", lw=0.6)
    ax.plot(t * 1e9, A.mean(axis=0) * 1e3, "r-", lw=1.5, label=f"media di {len(A)}")
    ax.set(xlabel="t dal trigger (ns)", ylabel="A (mV)", title=titolo)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.canvas.draw_idle()
    plt.pause(0.05)


# ------------------------------------------------------------- salvataggio
def nuova_cartella():
    """dati/misure_G_M_AAAA/AAAAMMGG_hhmmss_onde_quadre (cartella del giorno, vedi uomo_lucertola_freddo)."""
    return lq.nuova_cartella_misura("onde_quadre")


def salva_parametri(cartella):
    """Tutti i parametri in MAIUSCOLO del file."""
    par = {k: v for k, v in globals().items()
           if k.isupper() and k != "RANGE_V" and isinstance(v, (int, float, str, bool, list, type(None)))}
    with open(cartella / "parametri.json", "w") as fh:
        json.dump(par, fh, indent=2, ensure_ascii=False)


def salva_onde(cartella, nome, t, A, f_reale, durata, n_pre):
    """Formato letto da analisi_impulsi_A.py."""
    np.savez_compressed(cartella / nome, t=t, A=A.astype(np.float32), frequenza=f_reale, durata=durata,
                        v_impulso=-AMPIEZZA_VPP, v_riposo=0.0, n_pre=n_pre)


def salva_riassunto(risultati, cartella):
    with open(cartella / "riassunto.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["durata_prog", "frequenza", "picco_A", "base_A", "saturo", "dt", "file"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(risultati)


def grafico_riassunto(risultati, cartella):
    """Picco dell'impulso medio vs durata, e impulsi medi normalizzati sovrapposti."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    durate = np.array([r["durata_prog"] for r in risultati]) * 1e9
    ax[0].plot(durate, [r["picco_A"] * 1e3 for r in risultati], "o-")
    ax[0].set(xscale="log", xlabel="durata programmata (ns)", ylabel="picco dell'impulso medio su A (mV)")
    for r in risultati:
        media = r["media"] - r["base_A"]
        scala = r["picco_A"] if r["picco_A"] != 0 else 1.0
        ax[1].plot(r["t"] * 1e9, media / scala, lw=1, label=f"{r['durata_prog']*1e9:.0f} ns")
    ax[1].set(xlabel="t dal trigger (ns)", ylabel="impulso medio / picco", xlim=(-50, min(1.3e3, 3 * durate.max())))
    ax[1].legend(fontsize=7, ncol=2)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cartella / "riassunto.png", dpi=150)
    return fig


# --------------------------------------------------------------------- main
def main():
    controlla_configurazione()
    out = nuova_cartella()
    print(f"{len(DURATE)} durate, {N_CATTURE} impulsi ciascuna, impulso a {-AMPIEZZA_VPP:+.2f} V programmati, "
          f"trigger su A a {SOGLIA_TRIGGER_A*1e3:+.0f} mV ({DIREZIONE_TRIGGER_A}). Uscita: {out}")
    scope = apri_strumento()
    fig, ax = prepara_vivo()
    risultati = []
    try:
        for i, durata in enumerate(DURATE):
            presa = acquisisci(scope, durata)
            if presa is None:
                print(f"[{i+1}/{len(DURATE)}] {durata*1e9:6.0f} ns: nessun trigger in {TIMEOUT_TRIGGER:g} s "
                      f"(niente luce, soglia o segno sbagliati?): salto")
                continue
            f_reale, durata, t, A, n_pre = presa
            h, base = picco_A(A, n_pre)
            sat = saturo(A)
            mostra_vivo(fig, ax, t, A, f"[{i+1}/{len(DURATE)}] durata {durata*1e9:.0f} ns: "
                                       f"picco {h*1e3:+.1f} mV{'   A SATURO' if sat else ''}")
            fig.savefig(out / f"vivo_{i:02d}.png", dpi=110)
            nome = f"onde_{i:02d}.npz"
            salva_onde(out, nome, t, A, f_reale, durata, n_pre)
            risultati.append(dict(durata_prog=durata, frequenza=f_reale, picco_A=h, base_A=base, saturo=sat,
                                  dt=t[1] - t[0], file=nome, t=t, media=A.mean(axis=0)))
            print(f"[{i+1}/{len(DURATE)}] {durata*1e9:6.0f} ns | picco {h*1e3:+7.1f} mV | base {base*1e3:+6.1f} mV"
                  f"{'  <-- A SATURO: attenuate la luce' if sat else ''}")
    except KeyboardInterrupt:
        print("\nFermato con Ctrl+C")
    finally:
        scope.chiudi()                      # generatore a 0 V e strumento chiuso
        salva_parametri(out)
        if risultati:
            salva_riassunto(risultati, out)
        print(f"Generatore a 0 V. {len(risultati)} durate salvate in {out.resolve()}")

    if risultati:
        grafico_riassunto(risultati, out)
    else:
        print("Nessuna durata acquisita: niente riassunto (guardate i messaggi sopra).")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
