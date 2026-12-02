#py -m venv C:\Users\kid\Desktop\lab26_27\collegamento_github
#!/usr/bin/env python3
"""
scansione_onde_quadre.py -- Lab QT: catena completa generatore -> laser -> fotodiodo. Impulsi a frequenza fissa,
per ogni AMPIEZZA (intorno alla soglia) e ogni DURATA (duty cycle = durata x FREQUENZA) N_CATTURE impulsi;
il tutto ripetuto N_RIPETIZIONI volte (giri alterni con le durate in ordine inverso, per non confondere derive e durata).
Con USA_B = True il canale B (T sull'uscita del generatore) da' il trigger sull'impulso elettrico: funziona anche con
poca luce e permette di misurare il ritardo tra impulso elettrico e luce.
Salva in dati/misure_G_M_AAAA/<data_ora>_onde_quadre/ (onde_XXX.npz, riassunto.csv/png, vivo_XXX.png).
Analisi: analisi_impulsi_A.py.

Configurazione principale: AMPIEZZE_VPP, DURATE, N_RIPETIZIONI, USA_B, N_CATTURE, SIMULA.
Limiti di sicurezza: V_LIMITE, V_LIMITE_B, I_LIMITE (NON alzarli).
Uso: python scansione_onde_quadre.py   (Ctrl+C: generatore a 0 V, le configurazioni gia' misurate restano salvate)
"""

import csv
import math
import os

import numpy as np
import matplotlib.pyplot as plt

import uomo_lucertola_freddo as lq

# ============================== CONFIGURAZIONE ==============================
SIMULA = False

# --- generatore ---
FREQUENZA = 10e3                        # Hz: fissa, cambia solo la durata (duty cycle = durata x FREQUENZA)
A_min = 1.31
A_max = 1.315
step_A = 0.001
AMPIEZZE_VPP = np.arange(A_min, A_max + step_A, step_A)    # V programmati: impulso a -A, riposo a 0 V. 27/11 (impulsi 1 us): luce da
                                                       # ~1.315 V, A satura da ~1.358 V -> restare tra i due (A saturo = misura inutile)
t_min = 100e-9
t_max = 140e-9
step_t = 5e-9
DURATE = np.arange(t_min, t_max + step_t, step_t)   # s, multipli di 5 ns
N_RIPETIZIONI = 1                       # giri completi: l'errore di ogni punto viene dalla dispersione tra i giri

# --- canali e trigger ---
USA_B = False                           # True: B sul T all'uscita del generatore, trigger sull'impulso elettrico
FRAZIONE_TRIGGER_B = 0.25               # trigger quando B arriva a questa frazione della tensione programmata
SOGLIA_TRIGGER_A = -0.15                # V, solo con USA_B = False: trigger sulla luce (rumore ~13 mV rms)
DIREZIONE_TRIGGER_A = "falling"         # impulso di luce negativo
RANGE_A = "PS5000A_5V"                  # fondo scala del fotodiodo (la lettura arriva a circa -3.6 V)
LIMITE_LETTURA_V = 3.4                  # V: oltre questo |valore| l'amplificatore del fotodiodo satura
TIMEOUT_TRIGGER = 3.0                   # s: senza trigger entro questo tempo, la configurazione viene saltata
AUTO_TRIGGER_MS = 0                     # 0 per le misure vere (1 solo per prove senza segnale: catture non allineate)

# --- acquisizione ---
N_CATTURE = 500                         # impulsi per configurazione: la media toglie il rumore
BIT = 12                                # 12 bit: un campione ogni 2 ns con il solo A, 4 ns con A e B
PUNTI_PER_IMPULSO = 200                 # almeno tanti punti sull'impulso (passo <= durata / 200), se lo strumento ci arriva
N_MARGINE = 250                         # margine prima e dopo l'impulso = N_MARGINE x passo (minimo 500 ns)
T_ASSESTAMENTO = 0.5                    # s dopo ogni cambio del generatore
N_TRACCE_VISTE = 20                     # tracce singole nel grafico dal vivo (oltre alla media)

# --- sicurezza (NON alzare: vedi CLAUDE.md) ---
V_LIMITE = 2.0                          # |V| programmato massimo
V_LIMITE_B = 2.0                        # |V| massimo misurato sul laser (canale B)
I_LIMITE = 25e-3                        # A, corrente massima stimata (datasheet: 28 mA assoluti)
R_GENERATORE = 50.0                     # ohm interni del generatore
V_DIODO_MIN = 0.8                       # V, tensione minima del laser acceso: serve a stimare la corrente prima di partire
# ============================================================================

RANGE_V = {"PS5000A_50MV": 0.05, "PS5000A_100MV": 0.1, "PS5000A_200MV": 0.2, "PS5000A_500MV": 0.5,
           "PS5000A_1V": 1.0, "PS5000A_2V": 2.0, "PS5000A_5V": 5.0, "PS5000A_10V": 10.0, "PS5000A_20V": 20.0}
PASSO_MINIMO = {(8, 1): 1e-9, (8, 2): 2e-9, (12, 1): 2e-9, (12, 2): 4e-9,   # (bit, canali accesi) -> s
                (14, 1): 8e-9, (14, 2): 8e-9, (15, 1): 8e-9, (15, 2): 8e-9, (16, 1): 16e-9}
SOGLIA_SATURAZIONE = 0.98               # A "saturo" anche se arriva al 98% del fondo scala del PicoScope


def canali():
    return ("A", "B") if USA_B else ("A",)


# ------------------------------------------------------------- controlli
def controlla_configurazione():
    """Si ferma PRIMA di accendere il generatore se qualcosa non ha senso o non e' sicuro."""
    if (BIT, len(canali())) not in PASSO_MINIMO:
        raise ValueError(f"BIT = {BIT} con {len(canali())} canali non e' possibile sul 5444D")
    a_max = max(AMPIEZZE_VPP)
    if min(AMPIEZZE_VPP) <= 0 or a_max > min(V_LIMITE, 2.0):
        raise ValueError(f"AMPIEZZE_VPP devono stare in (0, {min(V_LIMITE, 2.0)}] V")
    if (a_max - V_DIODO_MIN) / R_GENERATORE > I_LIMITE:
        raise ValueError(f"Con {a_max} V la corrente puo' arrivare a {(a_max - V_DIODO_MIN) / R_GENERATORE * 1e3:.1f} mA, "
                         f"oltre I_LIMITE")
    for durata in DURATE:
        if not 0 < durata < 1 / FREQUENZA:
            raise ValueError(f"durata {durata} s fuori dal periodo 1/FREQUENZA = {1 / FREQUENZA} s")


def piano_misura():
    """(ripetizione, ampiezza, durata) nell'ordine di misura; nei giri pari le durate vanno al contrario."""
    piano = []
    for rip in range(1, N_RIPETIZIONI + 1):
        durate = DURATE if rip % 2 == 1 else DURATE[::-1]
        piano += [(rip, a, d) for a in AMPIEZZE_VPP for d in durate]
    return piano


def range_B():
    """Fondo scala piu' piccolo che contiene l'ampiezza piu' grande (laser staccato: B = tensione programmata), +20%."""
    for nome, valore in sorted(RANGE_V.items(), key=lambda kv: kv[1]):
        if valore >= 1.2 * max(AMPIEZZE_VPP):
            return nome
    return "PS5000A_5V"


# ------------------------------------------------------------- strumento
class ScopeFinto:
    """Laser simulato (curve del 27/11): diodo 0.813 V + 7.3 ohm, soglia 8.7 mA, ritardo d'accensione, lettura lenta (22 ns) che satura."""
    rng = np.random.default_rng(0)

    def info(self):
        return {"modello": "simulato"}

    def canale(self, *a, **k):
        pass

    def trigger(self, *a, **k):
        pass

    def gen_impulsi(self, f, durata, v_impulso, v_riposo=0.0, verbose=True):
        self.v, self.w = abs(v_impulso), round(durata / 5e-9) * 5e-9
        return f, self.w

    def timebase(self, dt, n, **k):
        self.dt = dt
        return 0, dt

    def rapid_block(self, n_cat, n_pre, n_post, tb, canali, **k):
        t = (np.arange(n_pre + n_post) - n_pre) * self.dt
        i = max(0.0, (self.v - 0.813) / 57.3)
        luce = 3.5e3 * max(0.0, i - 8.7e-3) + 12.0 * i
        ritardo = 3e-9 * math.log(i / (i - 8.7e-3)) if i > 8.7e-3 else 0.0
        accesa = ((t >= ritardo) & (t < self.w)).astype(float)
        forma = np.zeros_like(t)
        for k_ in range(1, t.size):                      # filtro a un polo: la lettura lenta del fotodiodo
            forma[k_] = forma[k_ - 1] + self.dt / 22e-9 * (accesa[k_] - forma[k_ - 1])
        A = np.clip(-luce * forma + 0.013 * self.rng.standard_normal((n_cat, t.size)), -3.6, None)
        B = -(self.v - 50 * i) * ((t >= 0) & (t < self.w)) + 0.002 * self.rng.standard_normal((n_cat, t.size))
        return t, {"A": A, "B": B}

    def gen_off(self):
        self.v = 0.0

    def chiudi(self):
        pass


def apri_strumento():
    """PicoScope (o quello finto) con A (e B) accesi."""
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
            scope.canale("B", range_B())
        else:
            scope.trigger("A", SOGLIA_TRIGGER_A, DIREZIONE_TRIGGER_A, auto_ms=AUTO_TRIGGER_MS)
    except Exception:
        scope.chiudi()                      # altrimenti il PicoScope resta aperto e il run dopo non lo trova
        raise
    return scope


def finestra(durata, f_reale):
    """Passo voluto e margine (s) prima/dopo l'impulso: fine per l'impulso, senza sconfinare nel successivo."""
    dt_voluto = max(PASSO_MINIMO[(BIT, len(canali()))], durata / PUNTI_PER_IMPULSO)
    margine_s = min(max(N_MARGINE * dt_voluto, 500e-9), 0.8 * (1 / f_reale - durata))
    return dt_voluto, margine_s


def campioni(durata, margine_s, dt):
    """Campioni prima del trigger (margine) e dopo (impulso + margine) con il passo dt."""
    n_pre = int(round(margine_s / dt))
    return n_pre, math.ceil(durata / dt) + n_pre


def acquisisci(scope, ampiezza, durata):
    """Imposta l'impulso, aspetta, acquisisce N_CATTURE impulsi. Restituisce (f_reale, durata, t, dati, n_pre) o None."""
    f_reale, durata = scope.gen_impulsi(FREQUENZA, durata, -ampiezza, 0.0)
    if USA_B:
        scope.trigger("B", -FRAZIONE_TRIGGER_B * ampiezza, "falling", auto_ms=AUTO_TRIGGER_MS)
    attendi(T_ASSESTAMENTO)
    dt_voluto, margine_s = finestra(durata, f_reale)
    n_pre, n_post = campioni(durata, margine_s, dt_voluto)
    tb, dt = scope.timebase(dt_voluto, n_pre + n_post, non_oltre=True)   # passo piu' lungo <= dt_voluto
    n_pre, n_post = campioni(durata, margine_s, dt)       # il driver puo' dare un passo piu' lungo
    try:
        t, d = scope.rapid_block(N_CATTURE, n_pre, n_post, tb, canali(), timeout=TIMEOUT_TRIGGER)
    except TimeoutError:
        return None
    return f_reale, durata, t, d, n_pre


# ------------------------------------------------------- misure veloci
def base_e_picco(X, n_pre):
    """Linea di base (primi 3/4 del pre-trigger) e picco dell'impulso medio rispetto alla base, con il segno."""
    media = X.mean(axis=0)
    base = media[: max(n_pre * 3 // 4, 10)].mean()
    scarto = media - base
    return base, scarto[np.argmax(np.abs(scarto))]


def saturo(A):
    """True se un campione arriva al fondo scala del PicoScope o al tetto dell'amplificatore del fotodiodo.
    In saturazione l'impulso sembra quadro e si allunga: quella configurazione non e' una misura valida."""
    return bool(np.abs(A).max() >= min(SOGLIA_SATURAZIONE * RANGE_V[RANGE_A], LIMITE_LETTURA_V))


def livello_B(t, B, durata):
    """|V| medio sul laser tra il 30% e il 90% dell'impulso; nan se l'impulso ha meno di 3 campioni li'."""
    dentro = (t >= 0.3 * durata) & (t <= 0.9 * durata)
    return abs(B.mean(axis=0)[dentro].mean()) if dentro.sum() >= 3 else np.nan


def controlla_sicurezza(scope, ampiezza, t, d, durata):
    """Solo con B: generatore a 0 V e stop se B non vede il generatore o se tensione/corrente sono troppo alte."""
    if not USA_B:
        return np.nan
    v_laser = livello_B(t, d["B"], durata)
    i = (ampiezza - v_laser) / R_GENERATORE
    motivo = None
    if np.abs(d["B"]).max() > V_LIMITE_B:
        motivo = f"|V| su B = {np.abs(d['B']).max():.3f} V oltre V_LIMITE_B"
    elif np.isfinite(v_laser) and v_laser < 0.25 * ampiezza:
        motivo = f"su B solo {v_laser:.3f} V: B non vede il generatore (T scollegato?)"
    elif np.isfinite(i) and i > I_LIMITE:
        motivo = f"corrente stimata {i * 1e3:.1f} mA oltre I_LIMITE"
    if motivo:
        scope.gen_off()                     # lo strumento lo chiude il finally di main()
        raise RuntimeError(f"{ampiezza} V, {durata*1e9:.0f} ns: {motivo}. Generatore a 0 V, mi fermo")
    return i


# ------------------------------------------------------- grafico dal vivo
def prepara_vivo():
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("in attesa della prima acquisizione...")
    plt.pause(0.1)
    return fig, ax


def attendi(secondi):
    """Aspetta tenendo viva la finestra del grafico (con time.sleep Windows la dichiara 'non risponde')."""
    if not SIMULA:
        plt.pause(secondi)


def mostra_vivo(fig, ax, t, d, titolo):
    """Tracce singole di A in grigio, media di A in rosso, media di B (impulso elettrico) in blu."""
    ax.cla()
    for traccia in d["A"][:N_TRACCE_VISTE]:
        ax.plot(t * 1e9, traccia * 1e3, color="0.75", lw=0.6)
    ax.plot(t * 1e9, d["A"].mean(axis=0) * 1e3, "r-", lw=1.5, label=f"A, media di {len(d['A'])}")
    if "B" in d:
        ax.plot(t * 1e9, d["B"].mean(axis=0) * 1e3, "b-", lw=1, label="B (sul laser)")
    ax.set(xlabel="t dal trigger (ns)", ylabel="mV", title=titolo)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.canvas.draw_idle()
    plt.pause(0.05)


# ------------------------------------------------------------- salvataggio
def salva_parametri(cartella):
    """Tutti i parametri in MAIUSCOLO del file."""
    par = {k: v for k, v in globals().items()
           if k.isupper() and k not in ("RANGE_V", "PASSO_MINIMO") and isinstance(v, (int, float, str, bool, list, np.ndarray))}
    lq.salva_parametri(cartella, **par)


def salva_onde(cartella, nome, t, d, f_reale, durata, n_pre, rip, ampiezza):
    """Formato letto da analisi_impulsi_A.py."""
    extra = {"B": d["B"].astype(np.float32)} if "B" in d else {}
    np.savez_compressed(cartella / nome, t=t, A=d["A"].astype(np.float32), frequenza=f_reale, durata=durata,
                        v_impulso=-ampiezza, v_riposo=0.0, n_pre=n_pre, ripetizione=rip, **extra)


def salva_riassunto(risultati, cartella):
    colonne = ["ripetizione", "ampiezza_vpp", "durata_prog", "frequenza", "picco_A", "base_A", "saturo", "I_mA",
               "dt", "file"]
    with open(cartella / "riassunto.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=colonne, extrasaction="ignore")
        w.writeheader()
        w.writerows(risultati)


def grafico_riassunto(risultati):
    """Picco di A vs durata (x = saturo) e picco / picco della durata piu' lunga (il rapporto R), per ampiezza."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for a in AMPIEZZE_VPP:
        sel = [r for r in risultati if r["ampiezza_vpp"] == a]
        if not sel:
            continue
        d = np.array([r["durata_prog"] for r in sel]) * 1e9
        h = np.array([abs(r["picco_A"]) for r in sel])
        lunga = h[d == d.max()].mean()
        linea, = ax[0].plot(d, h, "o", ms=4, label=f"{a:.3f} V")
        sat = np.array([r["saturo"] for r in sel])
        ax[0].plot(d[sat], h[sat], "x", color="k", ms=8)
        ax[1].plot(d, h / lunga, "o", ms=4, color=linea.get_color(), label=f"{a:.3f} V")
    ax[0].set(xscale="log", xlabel="durata programmata (ns)", ylabel="|picco di A| (V)  (x = saturo)")
    ax[1].axhline(0.95, color="r", ls=":")
    ax[1].set(xscale="log", xlabel="durata programmata (ns)", ylabel="picco / picco a durata massima")
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- main
def misura_tutto(scope, piano, out, fig, ax, risultati):
    """Esegue il piano; ogni configurazione e' salvata subito e aggiunta a risultati (che resta anche con Ctrl+C)."""
    for k, (rip, ampiezza, durata) in enumerate(piano):
        etichetta = f"[{k+1}/{len(piano)}] giro {rip}, {ampiezza:.3f} V, {durata*1e9:4.0f} ns"
        presa = acquisisci(scope, ampiezza, durata)
        if presa is None:
            print(f"{etichetta}: nessun trigger in {TIMEOUT_TRIGGER:g} s: salto")
            continue
        f_reale, durata, t, d, n_pre = presa
        i = controlla_sicurezza(scope, ampiezza, t, d, durata)
        base, h = base_e_picco(d["A"], n_pre)
        sat = saturo(d["A"])
        mostra_vivo(fig, ax, t, d, f"{etichetta}: picco A {h*1e3:+.1f} mV{'   A SATURO' if sat else ''}")
        fig.savefig(out / f"vivo_{k:03d}.png", dpi=110)
        nome = f"onde_{k:03d}.npz"
        salva_onde(out, nome, t, d, f_reale, durata, n_pre, rip, ampiezza)
        risultati.append(dict(ripetizione=rip, ampiezza_vpp=ampiezza, durata_prog=durata, frequenza=f_reale,
                              picco_A=h, base_A=base, saturo=sat, I_mA=i * 1e3, dt=t[1] - t[0], file=nome))
        print(f"{etichetta} | picco A {h*1e3:+7.1f} mV | I {i*1e3:5.2f} mA{'  <-- A SATURO' if sat else ''}")


def main():
    controlla_configurazione()
    piano = piano_misura()
    out = lq.nuova_cartella_misura("onde_quadre")
    salva_parametri(out)
    print(f"{len(piano)} configurazioni ({len(AMPIEZZE_VPP)} ampiezze x {len(DURATE)} durate x {N_RIPETIZIONI} giri), "
          f"{N_CATTURE} impulsi ciascuna, trigger su {'B' if USA_B else 'A'}. Uscita: {out}")
    scope = apri_strumento()
    fig, ax = prepara_vivo()
    risultati = []
    try:
        misura_tutto(scope, piano, out, fig, ax, risultati)
    except KeyboardInterrupt:
        print("\nFermato con Ctrl+C")
    finally:
        scope.chiudi()                      # generatore a 0 V e strumento chiuso
        print(f"Generatore a 0 V. {len(risultati)} configurazioni salvate in {out.resolve()}")
    if risultati:
        salva_riassunto(risultati, out)
        grafico_riassunto(risultati).savefig(out / "riassunto.png", dpi=150)
        n_sat = sum(r["saturo"] for r in risultati)
        if n_sat:
            print(f"ATTENZIONE: {n_sat} configurazioni con A saturo: abbassate l'ampiezza o attenuate la luce")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
