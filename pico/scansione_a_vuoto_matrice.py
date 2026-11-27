#!/usr/bin/env python3
"""
scansione_a_vuoto_matrice.py -- Lab QT: il solo generatore collegato al canale A (niente laser): impulsi a
diverse AMPIEZZE e DURATE, per vedere fin dove il generatore li fa quadri.
Salva in dati/misure_G_M_AAAA/<data_ora>_a_vuoto/ (onde_XX.npz, riassunto.csv/png, vivo_XX.png).
Analisi: analisi_matrice.py (mappa ampiezza x durata).

Configurazione principale: AMPIEZZA_VPP, DURATE, SOGLIA_TRIGGER_A (None = segue l'ampiezza), N_CATTURE, SIMULA.
Uso: python scansione_a_vuoto_matrice.py   (Ctrl+C: generatore a 0 V, le configurazioni misurate restano salvate)
"""

import csv
import itertools
import json
import math
import os
import time

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
SIMULA = False

# --- generatore ---
FREQUENZE = [10e3]                      # Hz: frequenza fissa, cambia solo la durata dell'impulso
DUTY_CYCLE = [99.98]                    # ignorato: con DURATE impostato conta DURATE
AMPIEZZA_VPP = [0.5, 0.8, 1.1, 1.4, 1.8]  # V programmati: un impulso a -AMPIEZZA per ogni valore
OFFSET = [None]                         # None -> riposo a 0 V: niente luce tra un impulso e l'altro
DURATE = [1000e-9, 500e-9, 200e-9, 100e-9, 70e-9, 50e-9,
          40e-9, 30e-9, 25e-9, 20e-9, 15e-9, 10e-9]   # s, multipli di 5 ns (passo del generatore a 10 kHz)
SOLO_NEGATIVA = True                    # salta le configurazioni con un livello > 0 V

# --- canali e trigger ---
USA_B = False                           # True se B e' collegato con il T all'ingresso del laser (consigliato)
RANGE_A = "PS5000A_5V"
SOGLIA_TRIGGER_A = None                 # V; None -> FRAZIONE_TRIGGER x tensione dell'impulso (segue l'ampiezza)
FRAZIONE_TRIGGER = 0.25                 # con SOGLIA_TRIGGER_A = None: trigger a 1/4 dell'impulso programmato
DIREZIONE_TRIGGER_A = "falling"         # "falling" (e soglia negativa) se l'impulso di luce e' negativo
V_LIMITE_B = 1.5                        # V, solo con B: oltre, lo script si ferma (limite di sicurezza: 2 V)
TIMEOUT_TRIGGER = 3.0                   # s: se il trigger non arriva entro questo tempo, la durata viene saltata
AUTO_TRIGGER_MS = 0                     # 0 per le misure vere. Solo per provare a vuoto (niente segnale): 1 ->
                                        # acquisisce comunque dopo 1 ms, ma le catture NON sono allineate all'impulso

# --- acquisizione ---
N_CATTURE = 500                         # impulsi per durata: la media toglie il rumore
BIT = 12                                # 12 bit: un campione ogni 4 ns con A e B, 2 ns con il solo A
DT_MIN = 2e-9                           # s: con il solo A, un campione ogni 2 ns
PUNTI_PER_IMPULSO = 200                 # impulsi lunghi: dt = durata / 200
N_MARGINE = 250                         # campioni prima e dopo l'impulso
T_ASSESTAMENTO = 0.5                    # s dopo ogni cambio del generatore
MOSTRA_DAL_VIVO = True                  # grafico aggiornato a ogni durata
N_TRACCE_VISTE = 20                     # tracce singole mostrate (oltre alla media)
# ============================================================================

RANGE_V = {"PS5000A_50MV": 0.05, "PS5000A_100MV": 0.1, "PS5000A_200MV": 0.2, "PS5000A_500MV": 0.5,
           "PS5000A_1V": 1.0, "PS5000A_2V": 2.0, "PS5000A_5V": 5.0, "PS5000A_10V": 10.0}


def configurazioni():
    """Elenco delle configurazioni da misurare, con i controlli sui valori."""
    larghezze = DURATE if DURATE is not None else DUTY_CYCLE
    out = []
    for f, larg, vpp, off in itertools.product(FREQUENZE, larghezze, AMPIEZZA_VPP, OFFSET):
        durata = larg if DURATE is not None else (100 - larg) / 100 / f
        off = -vpp / 2 if off is None else off
        v_riposo, v_impulso = off + vpp / 2, off - vpp / 2          # livello alto / livello basso
        nome = f"f = {f:g} Hz, {'durata' if DURATE is not None else 'duty'} {larg:g}, {vpp:g} Vpp, offset {off:+g} V"
        if not 0 < durata < 1 / f:
            print(f"Salto {nome}: la durata dell'impulso {durata:.3g} s non sta nel periodo")
            continue
        if SOLO_NEGATIVA and max(v_riposo, v_impulso) > 1e-9:
            print(f"Salto {nome}: il livello alto e' {v_riposo:+.3f} V, l'onda non sarebbe tutta negativa")
            continue
        if max(abs(v_riposo), abs(v_impulso)) > 2.0:
            print(f"Salto {nome}: livelli {v_impulso:+.3f} / {v_riposo:+.3f} V oltre i +-2 V del generatore")
            continue
        out.append(dict(f=f, durata=durata, vpp=vpp, offset=off, v_impulso=v_impulso, v_riposo=v_riposo,
                        duty=None if DURATE is not None else larg))
    return out


def scegli_range(vmax):
    """Range piu' piccolo che contiene vmax con il 20% di margine."""
    for nome, v in sorted(RANGE_V.items(), key=lambda kv: kv[1]):
        if v >= 1.2 * vmax:
            return nome
    return "PS5000A_10V"


def larghezza_meta(r, dt):
    """Durata (s) a meta' altezza di ogni cattura, con interpolazione lineare sui due fronti.
    r: forme d'onda normalizzate (0 = riposo, 1 = livello dell'impulso), una riga per cattura."""
    out = np.full(len(r), np.nan)
    for i, x in enumerate(r):
        idx = np.flatnonzero(x > 0.5)
        if len(idx) == 0 or idx[0] == 0 or idx[-1] == len(x) - 1:
            continue                                   # impulso assente o tagliato dalla finestra
        a, b = idx[0], idx[-1]
        su = a - (x[a] - 0.5) / (x[a] - x[a - 1])
        giu = b + (x[b] - 0.5) / (x[b] - x[b + 1])
        out[i] = (giu - su) * dt
    return out


def misura_B(B, n_pre, n_imp, dt):
    """Linea di base, livello dell'impulso (rispetto al riposo) e durata a meta' altezza, per cattura."""
    base = B[:, : max(n_pre * 3 // 4, 10)].mean(axis=1, keepdims=True)
    b0 = B - base
    i0 = n_pre + n_imp // 4
    centro = slice(i0, max(n_pre + 3 * n_imp // 4, i0 + 1))     # meta' centrale dell'impulso
    livello = b0[:, centro].mean(axis=1)
    durata = larghezza_meta(b0 / livello[:, None], dt)
    return base.ravel(), livello, durata, b0


def picco_A(A, n_pre):
    """Picco dell'impulso medio su A rispetto alla linea di base (V), con il suo segno:
    il punto piu' lontano dalla base, sia per impulsi positivi sia negativi. Controllo veloce, non l'analisi."""
    media = A.mean(axis=0)
    base = media[: max(n_pre * 3 // 4, 10)].mean()
    scarto = media - base
    return scarto[np.argmax(np.abs(scarto))], base


class ScopeFinto:
    """Stessa interfaccia di labqt_pico.PicoScope, con impulsi simulati (carico da 50 ohm: tensione / 2)."""
    rng = np.random.default_rng(0)

    def info(self):
        return {"modello": "simulato"}

    def canale(self, *a, **k):
        pass

    def gen_impulsi(self, f, durata, v_impulso, v_riposo=0.0, verbose=True):
        m = max(1, math.ceil(200e6 / (f * 32768)))
        n = int(round(200e6 / (f * m)))
        f_r = 200e6 / (n * m)
        self.w = max(1, round(durata * 200e6 / m)) * m / 200e6
        self.v_imp, self.v_rip = v_impulso / 2, v_riposo / 2
        if verbose:
            print(f"gen_impulsi (simulato): f = {f_r:.4g} Hz, durata = {self.w*1e9:.1f} ns")
        return f_r, self.w

    def timebase(self, dt, n):
        self.dt = dt
        return 0, dt

    def trigger(self, *a, **k):
        pass

    def rapid_block(self, n_cat, n_pre, n_post, tb, canali, **k):
        t = (np.arange(n_pre + n_post) - n_pre) * self.dt
        tau = 3e-9
        s = (1 - np.exp(-np.clip(t, 0, self.w) / tau)) * np.exp(-np.clip(t - self.w, 0, None) / tau)
        dati = {"A": 0.05 * s + 1e-3 * self.rng.standard_normal((n_cat, t.size))}
        if "B" in canali:
            dati["B"] = self.v_rip + (self.v_imp - self.v_rip) * s + 2e-3 * self.rng.standard_normal((n_cat, t.size))
        return t, dati

    def chiudi(self):
        pass


def apri_strumento(range_B):
    """PicoScope (o quello finto) con A acceso e, se USA_B, anche B."""
    if SIMULA:
        return ScopeFinto()
    if os.name == "nt":                     # solo Windows: DLL del driver nella cartella dello script
        os.add_dll_directory(os.path.abspath(os.path.dirname(__file__)))
    from labqt_pico import PicoScope
    scope = PicoScope(bit=BIT)
    try:
        print(scope.info())
        scope.canale("A", RANGE_A)
        if USA_B:
            scope.canale("B", range_B)
    except Exception:
        scope.chiudi()                      # altrimenti il PicoScope resta aperto e il run dopo non lo trova
        raise
    return scope


def imposta_trigger(scope, c):
    """Con B: sul fronte dell'impulso elettrico (1/4 dell'ampiezza programmata). Senza B: sulla luce."""
    if USA_B:
        soglia = c["v_riposo"] + 0.25 * (c["v_impulso"] - c["v_riposo"])
        scope.trigger("B", soglia, "falling" if c["v_impulso"] < c["v_riposo"] else "rising", auto_ms=AUTO_TRIGGER_MS)
    elif SOGLIA_TRIGGER_A is None:          # a vuoto: A vede il generatore, la soglia segue l'ampiezza
        soglia = c["v_riposo"] + FRAZIONE_TRIGGER * (c["v_impulso"] - c["v_riposo"])
        scope.trigger("A", soglia, "falling" if c["v_impulso"] < c["v_riposo"] else "rising", auto_ms=AUTO_TRIGGER_MS)
    else:
        scope.trigger("A", SOGLIA_TRIGGER_A, DIREZIONE_TRIGGER_A, auto_ms=AUTO_TRIGGER_MS)


# --------------------------------------------------------- grafico dal vivo
def prepara_vivo():
    """Finestra con le tracce di A (sopra) e, se c'e', di B (sotto), aggiornata a ogni durata."""
    plt.ion()
    n = 2 if USA_B else 1
    fig, ax = plt.subplots(n, 1, figsize=(9, 3.5 * n + 1), sharex=True, squeeze=False)
    ax[0, 0].set_title("in attesa della prima acquisizione...")
    plt.pause(0.1)                          # disegna subito la finestra
    return fig, ax[:, 0]


def attendi(secondi):
    """Aspetta tenendo viva la finestra del grafico (con time.sleep Windows la dichiara 'non risponde')."""
    if SIMULA:
        return
    if MOSTRA_DAL_VIVO:
        plt.pause(secondi)
    else:
        time.sleep(secondi)


def mostra_vivo(fig, ax, t, d, titolo):
    """Ridisegna le ultime catture: N_TRACCE_VISTE tracce singole in grigio e la media in rosso."""
    for a, ch in zip(ax, ("A", "B")):
        a.cla()
        for traccia in d[ch][:N_TRACCE_VISTE]:
            a.plot(t * 1e9, traccia * 1e3, color="0.75", lw=0.6)
        a.plot(t * 1e9, d[ch].mean(axis=0) * 1e3, "r-", lw=1.5, label=f"media di {len(d[ch])}")
        a.set_ylabel(f"{ch} (mV)")
        a.grid(alpha=0.3)
        a.legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("t dal trigger (ns)")
    ax[0].set_title(titolo)
    fig.canvas.draw_idle()
    plt.pause(0.05)


# ---------------------------------------------------------- salvataggio
def salva_parametri(cartella):
    def conv(v):
        if isinstance(v, (np.generic,)):
            return v.item()
        return v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else repr(v)
    par = {k: conv(v) for k, v in globals().items() if k.isupper() and k != "RANGE_V"}
    with open(cartella / "parametri.json", "w") as fh:
        json.dump(par, fh, indent=2, ensure_ascii=False)


def salva_riassunto(risultati, cartella):
    with open(cartella / "riassunto.csv", "w", newline="") as fh:
        colonne = list(dict.fromkeys(k for r in risultati for k in r))   # tutte le colonne, anche se una riga non ha B
        w = csv.DictWriter(fh, fieldnames=colonne, restval="")
        w.writeheader()
        w.writerows(risultati)


def grafico_riassunto_A(risultati, cartella):
    """Senza B: picco dell'impulso medio su A al variare della durata, una curva per ampiezza."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for vpp in sorted({r["ampiezza_vpp"] for r in risultati}):
        righe = [r for r in risultati if r["ampiezza_vpp"] == vpp]
        durate = np.array([r["durata_prog"] for r in righe]) * 1e9
        picchi = np.array([r["picco_A"] for r in righe]) * 1e3
        ax.plot(durate, picchi, "o-", label=f"{vpp:g} V")
    ax.set(xscale="log", xlabel="durata programmata (ns)", ylabel="picco dell'impulso medio su A, con segno (mV)")
    ax.legend(title="ampiezza", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cartella / "riassunto.png", dpi=150)
    return fig


def grafico_riassunto(R, medie, cartella):
    """Con B: durata e livello dell'impulso elettrico, e impulsi medi su B."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for f in np.unique(R["frequenza"]):
        m = R["frequenza"] == f
        ax[0].errorbar(R["durata_prog"][m] * 1e9, R["durata_B"][m] * 1e9, yerr=R["durata_B_std"][m] * 1e9,
                       fmt="o", capsize=3, label=f"{f/1e3:.3g} kHz")
        ax[1].errorbar(R["ampiezza_vpp"][m], -R["livello_B"][m], yerr=R["livello_B_std"][m],
                       fmt="o", capsize=3, label=f"{f/1e3:.3g} kHz")
    lim = [R["durata_prog"].min() * 1e9 * 0.9, R["durata_prog"].max() * 1e9 * 1.1]
    ax[0].plot(lim, lim, "k:", lw=1, label="misurata = programmata")
    ax[0].set(xlabel="durata programmata (ns)", ylabel="durata misurata su B (ns)")
    if R["durata_prog"].max() > 10 * R["durata_prog"].min():
        ax[0].set(xscale="log", yscale="log")
    ax[1].set(xlabel="ampiezza programmata (Vpp)", ylabel="ampiezza dell'impulso misurata su B (V)")
    for (etichetta, t, media, durata) in medie:
        ax[2].plot(t / durata, media, lw=1, label=etichetta)
    ax[2].set(xlabel="t / durata programmata", ylabel="impulso medio su B (V)", xlim=(-0.5, 1.5))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(cartella / "riassunto.png", dpi=150)
    return fig


# --------------------------------------------------------------- main
def main():
    if not RANGE_A:
        raise ValueError("RANGE_A e' obbligatorio: senza, la luce (canale A) non viene acquisita")
    conf = configurazioni()
    if not conf:
        print("Nessuna configurazione valida.")
        return
    vmax = max(max(abs(c["v_impulso"]), abs(c["v_riposo"])) for c in conf)
    range_B = scegli_range(vmax)
    canali = ("A", "B") if USA_B else ("A",)
    out = lq.nuova_cartella_misura("a_vuoto")
    print(f"{len(conf)} configurazioni, {N_CATTURE} impulsi ciascuna, canali {canali}, "
          f"trigger su {'B' if USA_B else 'A (luce)'}. Uscita: {out}")

    scope = apri_strumento(range_B)
    fig_vivo, ax_vivo = prepara_vivo() if MOSTRA_DAL_VIVO else (None, None)
    risultati, medie = [], []
    try:
        for i, c in enumerate(conf):
            f_r, durata = scope.gen_impulsi(c["f"], c["durata"], c["v_impulso"], c["v_riposo"])
            attendi(T_ASSESTAMENTO)

            # campionamento: abbastanza fine per l'impulso, finestra che non sconfina nell'impulso dopo
            dt_voluto = max(DT_MIN, durata / PUNTI_PER_IMPULSO)
            n_marg = min(N_MARGINE, int(0.8 * (1 / f_r - durata) / dt_voluto))
            if n_marg < 30:
                print("  salto: tra un impulso e l'altro non c'e' spazio per la linea di base")
                continue
            tb, dt = scope.timebase(dt_voluto, 2 * n_marg + math.ceil(durata / dt_voluto))
            n_imp = math.ceil(durata / dt)
            n_pre, n_post = n_marg, n_imp + n_marg

            imposta_trigger(scope, c)
            try:
                t, d = scope.rapid_block(N_CATTURE, n_pre, n_post, tb, canali, timeout=TIMEOUT_TRIGGER)
            except TimeoutError:
                print(f"  [{i+1}/{len(conf)}] {c['vpp']:g} V, durata {durata*1e9:.0f} ns: nessun trigger in {TIMEOUT_TRIGGER:g} s "
                      f"(niente segnale, soglia o segno sbagliati?): salto")
                continue
            if USA_B and np.abs(d["B"]).max() > V_LIMITE_B:
                raise RuntimeError(f"|V| su B = {np.abs(d['B']).max():.3f} V oltre V_LIMITE_B = {V_LIMITE_B} V: mi fermo")

            h_A, base_A = picco_A(d["A"], n_pre)
            if MOSTRA_DAL_VIVO:
                mostra_vivo(fig_vivo, ax_vivo, t, d, f"[{i+1}/{len(conf)}] {c['vpp']:g} V, durata {durata*1e9:.0f} ns: "
                            f"picco A {h_A*1e3:.1f} mV")
                fig_vivo.savefig(out / f"vivo_{i:02d}.png", dpi=110)
            r = dict(frequenza=f_r, duty_cycle=c["duty"], ampiezza_vpp=c["vpp"], offset=c["offset"],
                     durata_prog=durata, v_impulso_prog=c["v_impulso"], v_riposo_prog=c["v_riposo"],
                     picco_A=h_A, base_A=base_A, dt=dt, file=f"onde_{i:02d}.npz")
            testo = (f"[{i+1}/{len(conf)}] {c['vpp']:4.2f} V | durata prog {durata*1e9:7.1f} ns | "
                     f"picco A {h_A*1e3:6.1f} mV")

            if USA_B:
                base, livello, larg, b0 = misura_B(d["B"], n_pre, n_imp, dt)
                ok = np.isfinite(larg)
                if ok.sum() >= 2:
                    r.update(durata_B=larg[ok].mean(), durata_B_std=larg[ok].std(ddof=1),
                             riposo_B=base.mean(), livello_B=livello.mean(), livello_B_std=livello.std(ddof=1),
                             rapporto_livello=livello.mean() / (c["v_impulso"] - c["v_riposo"]))
                    medie.append((f"{durata*1e9:.0f} ns", t, b0.mean(axis=0), durata))
                    testo += f" | su B {r['durata_B']*1e9:7.1f} ns, livello {r['livello_B']:+.3f} V"
                else:
                    print("  ATTENZIONE: impulso non trovato su B: controllate collegamenti e trigger")
            risultati.append(r)
            print(testo)

            extra = {"B": d["B"].astype(np.float32)} if "B" in d else {}
            np.savez_compressed(out / r["file"], t=t, A=d["A"].astype(np.float32), frequenza=f_r, durata=durata,
                                v_impulso=c["v_impulso"], v_riposo=c["v_riposo"], n_pre=n_pre, **extra)
    finally:
        scope.chiudi()                           # spegne anche il generatore
        salva_parametri(out)                     # si salva anche se lo script si e' fermato a meta'
        if risultati:
            salva_riassunto(risultati, out)

    print(f"\nDati salvati in {out.resolve()}")
    if not risultati:
        print("Nessuna durata acquisita: niente riassunto (guardate i messaggi sopra).")
    elif USA_B and medie:
        R = {k: np.array([r[k] for r in risultati if "durata_B" in r]) for k in risultati[0] if k != "file"}
        R.update({k: np.array([r[k] for r in risultati if "durata_B" in r]) for k in ("durata_B", "durata_B_std", "livello_B", "livello_B_std")})
        grafico_riassunto(R, medie, out)
    else:
        grafico_riassunto_A(risultati, out)
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()