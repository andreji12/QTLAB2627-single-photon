"""
labqt_pico.py -- funzioni di utilita' per il PicoScope 5444D MSO (serie 5000D) con picosdk.
 
Uso tipico:
    from labqt_pico import PicoScope
    with PicoScope(bit=12) as scope:
        scope.canale("A", "PS5000A_200MV")
        scope.canale("B", "PS5000A_2V")
        f, w = scope.gen_impulsi(f=10e3, durata=100e-9, v_impulso=-0.8)
        tb, dt = scope.timebase(4e-9, 2000)
        scope.trigger("B", -0.2, "falling")
        t, dati = scope.rapid_block(500, 500, 1500, tb, ("A", "B"))
 
Tutte le tensioni sono in volt, i tempi in secondi, le frequenze in hertz.
Le costanti numeriche dell'API C (ps5000aApi.h) che picosdk 1.1 non espone come dizionari
sono definite qui sotto: verificatele nel Programmer's Guide se qualcosa non torna.
"""
 
import ctypes
import math
import time
 
import numpy as np
from picosdk.ps5000a import ps5000a as ps
from picosdk.functions import assert_pico_ok
 
# ---------------- costanti dell'API C non esposte da picosdk 1.1 ----------------
FORMA = {"sine": 0, "square": 1, "triangle": 2, "ramp_up": 3, "ramp_down": 4,
         "sinc": 5, "gaussian": 6, "half_sine": 7, "dc": 8, "white_noise": 9}
SWEEP_UP = 0               # PS5000A_UP
ES_OFF = 0                 # PS5000A_ES_OFF (nessuna operazione extra)
INDEX_SINGLE = 0           # PS5000A_SINGLE
SIGGEN_RISING = 0          # PS5000A_SIGGEN_RISING
SIGGEN_NONE = 0            # PS5000A_SIGGEN_NONE -> generatore libero, continuo
BW_FULL, BW_20MHZ = 0, 1   # PS5000A_BW_FULL, PS5000A_BW_20MHZ
 
AWG_V_MAX = 2.0           # V: |offset| + vpp/2 non deve superarlo (uscita del generatore)
AWG_DAC_RATE = 200e6       # campioni/s del DAC del generatore (serie 5000D, da datasheet)
STATUS_ALIMENTAZIONE = (282, 286)   # alimentatore non collegato / porta non USB 3.0
 
RISOLUZIONE = {8: "PS5000A_DR_8BIT", 12: "PS5000A_DR_12BIT", 14: "PS5000A_DR_14BIT",
               15: "PS5000A_DR_15BIT", 16: "PS5000A_DR_16BIT"}
DIREZIONE = {"above": "PS5000A_ABOVE", "below": "PS5000A_BELOW",
             "rising": "PS5000A_RISING", "falling": "PS5000A_FALLING",
             "rising_or_falling": "PS5000A_RISING_OR_FALLING"}
 
 
def intervallo_timebase(tb, bit):
    """Intervallo di campionamento (s) del timebase tb alla risoluzione data (Programmer's Guide)."""
    if bit == 8:
        return 2 ** tb / 1e9 if tb < 3 else (tb - 2) / 125e6
    if bit == 12:
        return 2 ** (tb - 1) / 500e6 if tb < 4 else (tb - 3) / 62.5e6
    if bit in (14, 15):
        return (tb - 2) / 125e6
    return (tb - 3) / 62.5e6          # 16 bit
 
 
def timebase_da_dt(dt, bit):
    """Timebase (intero) che da' l'intervallo piu' vicino a dt, senza scendere sotto dt."""
    if bit == 8:
        tb = math.log2(dt * 1e9) if dt < 8e-9 else dt * 125e6 + 2
    elif bit == 12:
        tb = math.log2(dt * 500e6) + 1 if dt < 16e-9 else dt * 62.5e6 + 3
    elif bit in (14, 15):
        tb = dt * 125e6 + 2
    else:
        tb = dt * 62.5e6 + 3
    return max(0, math.ceil(round(tb, 9)))
 
 
class PicoScope:
    def __init__(self, bit=12, seriale=None):
        self.bit = bit
        self.h = ctypes.c_int16()
        res = ps.PS5000A_DEVICE_RESOLUTION[RISOLUZIONE[bit]]
        ser = seriale.encode() if seriale else None
        st = ps.ps5000aOpenUnit(ctypes.byref(self.h), ser, res)
        if st in STATUS_ALIMENTAZIONE:
            # solo USB: si conferma la sorgente; sui modelli a 4 canali restano attivi A e B
            print("ATTENZIONE: alimentatore da 5 V non collegato (o porta non USB 3): solo i canali A e B")
            st = ps.ps5000aChangePowerSource(self.h, st)
        assert_pico_ok(st)
        self.max_adc = ctypes.c_int16()
        assert_pico_ok(ps.ps5000aMaximumValue(self.h, ctypes.byref(self.max_adc)))
        self.canali = {}        # "A" -> dict(range_V=..., offset=...)
        self._wf = None         # buffer del generatore (va tenuto vivo)
        self._dati = None       # buffer dell'ultima acquisizione: il driver ne conserva l'indirizzo,
                                # quindi deve restare in memoria fino all'acquisizione successiva
        self._spegni_tutti_i_canali()
 
    def _spegni_tutti_i_canali(self):
        """All'apertura il driver lascia accesi piu' canali (e le porte digitali del modello MSO):
        ogni canale acceso abbassa la frequenza di campionamento massima (a 12 bit: 2 ns con 1 canale,
        8 ns con 3-4). Si spengono tutti; canale() riaccende solo quelli usati."""
        for ch in ("A", "B", "C", "D"):
            code = ps.PS5000A_CHANNEL[f"PS5000A_CHANNEL_{ch}"]
            ps.ps5000aSetChannel(self.h, code, 0, 1, ps.PS5000A_RANGE["PS5000A_1V"], 0.0)  # C, D possono mancare: stato ignorato
        for porta in (0x80, 0x81):          # PS5000A_DIGITAL_PORT0 e PORT1 (solo modelli MSO)
            try:
                ps.ps5000aSetDigitalPort(self.h, porta, 0, 0)
            except AttributeError:          # versione di picosdk senza la funzione: niente da spegnere
                pass

    # ------------------------------------------------------------------ base
    def __enter__(self):
        return self
 
    def __exit__(self, *exc):
        self.chiudi()
 
    def info(self):
        buf, req = ctypes.create_string_buffer(64), ctypes.c_int16()
        out = {}
        for i, nome in [(0, "driver"), (3, "modello"), (4, "seriale")]:
            ps.ps5000aGetUnitInfo(self.h, buf, 64, ctypes.byref(req), i)
            out[nome] = buf.value.decode()
        return out
 
    def chiudi(self):
        try:
            self.gen_off()
            ps.ps5000aStop(self.h)
        finally:
            ps.ps5000aCloseUnit(self.h)
 
    # ---------------------------------------------------------------- canali
    def canale(self, ch, rng="PS5000A_1V", accoppiamento="DC", offset=0.0,
               abilitato=True, filtro_20MHz=False):
        """Configura il canale ch ("A".."D"). offset (V) viene SOMMATO all'ingresso prima dell'ADC:
        la finestra visibile diventa [-range - offset, +range - offset]."""
        code = ps.PS5000A_CHANNEL[f"PS5000A_CHANNEL_{ch}"]
        rcode = ps.PS5000A_RANGE[rng]
        coup = ps.PS5000A_COUPLING[f"PS5000A_{accoppiamento}"]
        assert_pico_ok(ps.ps5000aSetChannel(self.h, code, int(abilitato), coup, rcode, offset))
        if abilitato:
            assert_pico_ok(ps.ps5000aSetBandwidthFilter(self.h, code, BW_20MHZ if filtro_20MHz else BW_FULL))
            self.canali[ch] = dict(code=code, range_V=ps.PICO_VOLTAGE_RANGE[rcode], offset=offset)
        else:
            self.canali.pop(ch, None)
 
    def offset_ammesso(self, rng, accoppiamento="DC"):
        mx, mn = ctypes.c_float(), ctypes.c_float()
        assert_pico_ok(ps.ps5000aGetAnalogueOffset(self.h, ps.PS5000A_RANGE[rng],
                       ps.PS5000A_COUPLING[f"PS5000A_{accoppiamento}"],
                       ctypes.byref(mx), ctypes.byref(mn)))
        return mn.value, mx.value
 
    def adc_a_V(self, ch, adc):
        c = self.canali[ch]
        return np.asarray(adc, dtype=float) * (c["range_V"] / self.max_adc.value) - c["offset"]
 
    def finestra_V(self, ch):
        """Tensioni (V) che il canale ch puo' misurare: [-range - offset, +range - offset]."""
        c = self.canali[ch]
        return -c["range_V"] - c["offset"], c["range_V"] - c["offset"]

    def V_a_adc(self, ch, V):
        """Tensione (V) -> conteggi ADC. Errore se V e' fuori dalla finestra del canale:
        ctypes taglierebbe il numero a 16 bit SENZA avvisare (-49150 -> +16386)."""
        v_min, v_max = self.finestra_V(ch)
        if not v_min <= V <= v_max:
            raise ValueError(f"{V} V fuori dalla finestra del canale {ch}: [{v_min:.4g}, {v_max:.4g}] V")
        c = self.canali[ch]
        return int(round((V + c["offset"]) / c["range_V"] * self.max_adc.value))
 
    # -------------------------------------------------------------- timebase
    def timebase(self, dt_voluto, n_campioni, non_oltre=False):
        """Restituisce (timebase, dt_reale) accettato dal driver con i canali attivi.
        non_oltre=False: il passo disponibile piu' corto >= dt_voluto.
        non_oltre=True:  il passo disponibile piu' lungo <= dt_voluto (cosi' i punti chiesti ci sono tutti);
                         se nessun passo e' cosi' corto, il piu' corto possibile."""
        tb = timebase_da_dt(dt_voluto, self.bit)
        if non_oltre and tb > 0 and intervallo_timebase(tb, self.bit) > dt_voluto * (1 + 1e-9):
            tb -= 1                         # il passo successivo e' troppo lungo: si scende di uno
        dt_ns, maxs = ctypes.c_float(), ctypes.c_int32()
        for _ in range(1000):
            st = ps.ps5000aGetTimebase2(self.h, tb, n_campioni, ctypes.byref(dt_ns), ctypes.byref(maxs), 0)
            if st == 0:
                return tb, dt_ns.value * 1e-9
            tb += 1
        raise RuntimeError("Nessun timebase valido: troppi campioni o troppi canali per questa risoluzione")

    def _dt_driver(self, tb, n_campioni):
        """Passo di campionamento (s) del timebase tb, chiesto al driver (come in timebase()).
        Da' errore subito se tb non e' valido con i canali attivi o se i campioni non ci stanno."""
        dt_ns, maxs = ctypes.c_float(), ctypes.c_int32()
        assert_pico_ok(ps.ps5000aGetTimebase2(self.h, tb, n_campioni, ctypes.byref(dt_ns), ctypes.byref(maxs), 0))
        return dt_ns.value * 1e-9
 
    # --------------------------------------------------------------- trigger
    def trigger(self, ch, soglia_V, direzione="rising", ritardo_campioni=0, auto_ms=0):
        """Trigger semplice. auto_ms=0: aspetta per sempre (il timeout lo gestisce blocco()).
        ritardo_campioni >= 0 (nel driver e' un intero senza segno): per vedere prima del trigger usate n_pre."""
        if ritardo_campioni < 0 or auto_ms < 0:
            raise ValueError("ritardo_campioni e auto_ms devono essere >= 0")
        assert_pico_ok(ps.ps5000aSetSimpleTrigger(
            self.h, 1, self.canali[ch]["code"], self.V_a_adc(ch, soglia_V),
            ps.PS5000A_THRESHOLD_DIRECTION[DIREZIONE[direzione]], ritardo_campioni, auto_ms))
 
    def trigger_off(self):
        assert_pico_ok(ps.ps5000aSetSimpleTrigger(self.h, 0, 0, 0, 0, 0, 0))
 
    # ----------------------------------------------------------- acquisizione
    def _aspetta(self, timeout):
        """Aspetta la fine dell'acquisizione. timeout in s (None = senza limite).
        Con Ctrl+C o timeout ferma lo strumento prima di uscire."""
        ready, t0 = ctypes.c_int16(0), time.time()
        try:
            while True:
                assert_pico_ok(ps.ps5000aIsReady(self.h, ctypes.byref(ready)))
                if ready.value:
                    return
                if timeout is not None and time.time() - t0 > timeout:
                    ps.ps5000aStop(self.h)
                    raise TimeoutError("Acquisizione non completata: il trigger non arriva? (soglia, cavi, timeout)")
                time.sleep(0.001)
        except KeyboardInterrupt:
            ps.ps5000aStop(self.h)
            raise

    def _registra_buffer(self, n, n_segmenti):
        """Un buffer int16 (n_segmenti x n) per OGNI canale acceso, registrato nel driver.
        Tutti i canali accesi, non solo quelli richiesti: il driver scrive in ogni canale acceso
        che ha un buffer registrato, e un buffer vecchio potrebbe essere gia' stato liberato."""
        mode = ps.PS5000A_RATIO_MODE["PS5000A_RATIO_MODE_NONE"]
        raw = {ch: np.zeros((n_segmenti, n), dtype=np.int16) for ch in self.canali}
        for ch in raw:
            for i in range(n_segmenti):
                assert_pico_ok(ps.ps5000aSetDataBuffer(self.h, self.canali[ch]["code"],
                                                       raw[ch][i].ctypes.data, n, i, mode))
        self._dati = raw        # resta in memoria fino all'acquisizione successiva
        return raw
 
    def blocco(self, n_pre, n_post, tb, canali=("A",), timeout=10.0):
        """Una cattura. Restituisce t (s, 0 = trigger) e {ch: array in V}."""
        n = n_pre + n_post
        assert_pico_ok(ps.ps5000aMemorySegments(self.h, 1, ctypes.byref(ctypes.c_int32())))
        assert_pico_ok(ps.ps5000aSetNoOfCaptures(self.h, 1))
        dt = self._dt_driver(tb, n)
        assert_pico_ok(ps.ps5000aRunBlock(self.h, n_pre, n_post, tb, None, 0, None, None))
        self._aspetta(timeout)
        raw = self._registra_buffer(n, 1)
        mode = ps.PS5000A_RATIO_MODE["PS5000A_RATIO_MODE_NONE"]
        n_c, ovf = ctypes.c_uint32(n), ctypes.c_int16()
        assert_pico_ok(ps.ps5000aGetValues(self.h, 0, ctypes.byref(n_c), 0, mode, 0, ctypes.byref(ovf)))
        self._controlla_overflow(np.array([ovf.value]), canali)
        n_eff = n_c.value
        t = (np.arange(n_eff) - n_pre) * dt
        return t, {ch: self.adc_a_V(ch, raw[ch][0, :n_eff]) for ch in canali}
 
    def rapid_block(self, n_catture, n_pre, n_post, tb, canali=("A",), timeout=None, offset_trigger=False):
        """n_catture catture consecutive, ognuna sul proprio trigger.
        Restituisce t e {ch: array (n_catture, n_campioni) in V}; con offset_trigger=True anche
        lo scarto (s) di ogni trigger rispetto al campione di trigger (correzione sub-campione).
        timeout in s; None = aspetta finche' arrivano tutti i trigger (si interrompe con Ctrl+C)."""
        n = n_pre + n_post
        maxs = ctypes.c_int32()
        assert_pico_ok(ps.ps5000aMemorySegments(self.h, n_catture, ctypes.byref(maxs)))
        if maxs.value < n:
            raise RuntimeError(f"Memoria: {n} campioni per segmento > {maxs.value} disponibili")
        assert_pico_ok(ps.ps5000aSetNoOfCaptures(self.h, n_catture))
        dt = self._dt_driver(tb, n)
        assert_pico_ok(ps.ps5000aRunBlock(self.h, n_pre, n_post, tb, None, 0, None, None))
        self._aspetta(timeout)
        raw = self._registra_buffer(n, n_catture)
        mode = ps.PS5000A_RATIO_MODE["PS5000A_RATIO_MODE_NONE"]
        n_c = ctypes.c_uint32(n)
        ovf = (ctypes.c_int16 * n_catture)()
        assert_pico_ok(ps.ps5000aGetValuesBulk(self.h, ctypes.byref(n_c), 0, n_catture - 1, 0, mode, ovf))
        self._controlla_overflow(np.array(ovf), canali)
        n_eff = n_c.value
        t = (np.arange(n_eff) - n_pre) * dt
        dati = {ch: self.adc_a_V(ch, raw[ch][:, :n_eff]) for ch in canali}
        if not offset_trigger:
            return t, dati
        tempi = (ctypes.c_int64 * n_catture)()
        unita = (ctypes.c_int32 * n_catture)()
        assert_pico_ok(ps.ps5000aGetValuesTriggerTimeOffsetBulk64(self.h, tempi, unita, 0, n_catture - 1))
        scala = np.array([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0])   # PS5000A_TIME_UNITS: fs..s
        return t, dati, np.array(tempi) * scala[np.array(unita)]
 
    def _controlla_overflow(self, ovf, canali):
        for ch in canali:
            bit = 1 << self.canali[ch]["code"]
            k = int(np.sum((ovf & bit) != 0))
            if k:
                print(f"ATTENZIONE: overflow sul canale {ch} in {k} catture -> aumentate il range")
 
    # ------------------------------------------------------------- generatore
    def _controlla_tensione_awg(self, offset, vpp):
        """Il generatore esce al massimo a +-AWG_V_MAX: niente forme d'onda che lo superano."""
        if vpp < 0 or abs(offset) + vpp / 2 > AWG_V_MAX + 1e-9:
            raise ValueError(f"Generatore: |offset| + vpp/2 = {abs(offset) + vpp / 2:.3f} V oltre {AWG_V_MAX} V")

    def _arbitraria(self, wf, f_buffer, offset, vpp):
        self._controlla_tensione_awg(offset, vpp)
        phase = ctypes.c_uint32()
        assert_pico_ok(ps.ps5000aSigGenFrequencyToPhase(self.h, f_buffer, INDEX_SINGLE, len(wf), ctypes.byref(phase)))
        self._wf = np.ascontiguousarray(wf, dtype=np.int16)
        assert_pico_ok(ps.ps5000aSetSigGenArbitrary(
            self.h, int(round(offset * 1e6)), int(round(vpp * 1e6)),
            phase.value, phase.value, 0, 0, self._wf.ctypes.data, len(self._wf),
            SWEEP_UP, ES_OFF, INDEX_SINGLE, 0, 0, SIGGEN_RISING, SIGGEN_NONE, 0))
 
    def _limiti_awg(self):
        mn, mx = ctypes.c_int16(), ctypes.c_int16()
        smin, smax = ctypes.c_uint32(), ctypes.c_uint32()
        assert_pico_ok(ps.ps5000aSigGenArbitraryMinMaxValues(self.h, ctypes.byref(mn), ctypes.byref(mx),
                                                             ctypes.byref(smin), ctypes.byref(smax)))
        return mn.value, mx.value, smax.value
 
    def gen_dc(self, V):
        """Tensione continua V (come lo script del corso: forma piatta + offset)."""
        self._arbitraria(np.zeros(1024, dtype=np.int16), 1e3, offset=V, vpp=0.0)
 
    def gen_builtin(self, forma, f, vpp, offset=0.0):
        """Forme standard (seno, quadra al 50%, triangolo, ...)."""
        self._controlla_tensione_awg(offset, vpp)
        assert_pico_ok(ps.ps5000aSetSigGenBuiltInV2(
            self.h, int(round(offset * 1e6)), int(round(vpp * 1e6)), FORMA[forma],
            f, f, 0.0, 1.0, SWEEP_UP, ES_OFF, 0, 0, SIGGEN_RISING, SIGGEN_NONE, 0))
 
    def gen_impulsi(self, f, durata, v_impulso, v_riposo=0.0, verbose=True):
        """Treno di impulsi rettangolari: livello v_riposo, impulso a v_impulso lungo `durata`.
        Sceglie la lunghezza del buffer in modo che ogni campione duri un numero INTERO m di
        colpi di clock del DAC (5 ns): cosi' la durata non 'balla' da un periodo all'altro.
        Per farlo puo' ritoccare leggermente f. Restituisce (f_reale, durata_reale)."""
        a_min, a_max, maxlen = self._limiti_awg()
        m = max(1, math.ceil(AWG_DAC_RATE / (f * maxlen)))      # colpi di clock per campione
        n = int(round(AWG_DAC_RATE / (f * m)))
        f_reale = AWG_DAC_RATE / (n * m)
        k = max(1, int(round(durata * AWG_DAC_RATE / m)))
        durata_reale = k * m / AWG_DAC_RATE
        if k >= n:
            raise ValueError(f"durata {durata} s non piu' corta del periodo 1/f = {1 / f_reale} s")
        if verbose:
            print(f"gen_impulsi: f = {f_reale:.4g} Hz, durata = {durata_reale*1e9:.1f} ns "
                  f"(granularita' {m*5:.0f} ns, buffer {n} campioni)")
            if durata_reale < 30e-9:
                print("  attenzione: sotto ~30 ns il fronte del generatore (<10 ns) deforma l'impulso")
        alto, basso = max(v_impulso, v_riposo), min(v_impulso, v_riposo)
        livello_imp = a_max if v_impulso > v_riposo else a_min
        wf = np.full(n, a_max if v_riposo == alto else a_min, dtype=np.int16)
        wf[:k] = livello_imp
        self._arbitraria(wf, f_reale, offset=(alto + basso) / 2, vpp=alto - basso)
        return f_reale, durata_reale
 
    def gen_off(self):
        self._arbitraria(np.zeros(1024, dtype=np.int16), 1e3, offset=0.0, vpp=0.0)