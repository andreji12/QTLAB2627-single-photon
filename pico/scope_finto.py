"""
scope_finto.py -- PicoScope simulato per acquisizione_LV.py con SIMULA = True (stessi metodi di labqt_pico).
Modello inventato, solo per provare lo script: diodo sopra 0.815 V con 7.4 ohm, soglia 8.8 mA a freddo
che sale con il riscaldamento, fotodiodo negativo che satura a -3.6 V.
"""

import math

import numpy as np

V_GINOCCHIO = 0.815     # V, tensione sopra la quale il diodo conduce
R_DIODO = 7.4           # ohm, resistenza dinamica del diodo
R_GENERATORE = 50.0     # ohm, interni del generatore


class ScopeFinto:
    def __init__(self, adesso, attendi, dt):
        self.adesso, self.attendi, self.dt = adesso, attendi, dt    # orologio dello script
        self.v = 0.0                # tensione del generatore
        self.T = 0.0                # temperatura del diodo sopra l'ambiente (K)
        self.t_ultimo = adesso()
        self.rng = np.random.default_rng(0)

    def corrente(self):
        return max(0.0, (abs(self.v) - V_GINOCCHIO) / (R_GENERATORE + R_DIODO))

    def scalda(self):
        """La temperatura tende a 250 K/W x potenza elettrica, con costante di tempo 20 s."""
        i, t = self.corrente(), self.adesso()
        T_equilibrio = 250.0 * i * (V_GINOCCHIO + R_DIODO * i)
        self.T = T_equilibrio + (self.T - T_equilibrio) * math.exp(-(t - self.t_ultimo) / 20.0)
        self.t_ultimo = t

    def segnale_fotodiodo(self):
        i = self.corrente()
        i_soglia = 8.8e-3 * math.exp(self.T / 60.0)
        luce = 0.12 * min(i / i_soglia, 1.0) + 2100.0 * max(0.0, i - i_soglia)
        return max(-luce, -3.6)

    def tensione_laser(self):
        return -(V_GINOCCHIO + R_DIODO * self.corrente()) if self.corrente() > 0 else self.v

    # --- stessi metodi di labqt_pico.PicoScope ---
    def info(self):
        return {"modello": "simulato"}

    def canale(self, *args, **kwargs):
        pass

    def timebase(self, dt, n):
        return 0, dt

    def trigger_off(self):
        pass

    def gen_dc(self, v):
        self.scalda()
        self.v = v

    def blocco(self, n_pre, n_post, tb, canali=("A",), timeout=10.0):
        self.scalda()
        n = n_pre + n_post
        dati = {"A": self.segnale_fotodiodo() + 0.008 * self.rng.standard_normal(n),
                "B": self.tensione_laser() + 0.001 * self.rng.standard_normal(n)}
        self.attendi(n * self.dt + 0.05)
        return np.arange(n) * self.dt, {c: dati[c] for c in canali}

    def chiudi(self):
        pass
