
import os
import numpy as np
import matplotlib.pyplot as plt

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils_tp3 as utils

RUTA_WAV = "multiplex.wav"
DIR_SALIDA = "salida"
FS = 192000          # este archivo NO está a 96 kHz
T_MAX_ESPEC = None            # p. ej. 20.0 para recortar el espectrograma si es muy largo (memoria)

os.makedirs(DIR_SALIDA, exist_ok=True)

#Lectura ---------------------------------------------------------------------------

fs, data = utils.leer_audio(RUTA_WAV)
if data.ndim > 1:
    data = data[:, 0]
x = utils.normalizar(data)
print(f"fs = {fs} Hz | muestras = {len(x)} | duración = {len(x)/fs:.2f} s")
assert fs == FS, "Se esperaba fs = 192 kHz"

#Espectro (ventana de Hann para reducir el leakage del piloto y las bandas)----------

w = np.hanning(len(x))
frec, modulo, _ = utils.fft_normalizada(x * w, fs)
modulo = modulo / np.mean(w)                 # compensa la ganancia coherente de la ventana

pos = frec >= 0                              # solo frecuencias positivas
f_pos = frec[pos]
mod_db = 20.0 * np.log10(modulo[pos] + 1e-12)

ymax = mod_db.max() + 3
ymin = ymax - 100                            # misma escala vertical en todos los paneles

zooms = [
    ("Espectro completo",          "completo", 0,      fs / 2),
    ("Zoom: L+R y piloto",         "lr_suma",  0,      20e3),
    ("Zoom: L-R",                  "lr_resta", 20e3,   55e3),
    ("Zoom: datos de la emisora",  "rds",      53e3,   65e3),
]
referencias = [19e3, 38e3, 57e3]

#Graficos-------------------------------------------------------------------------

for titulo, nombre, f1, f2 in zooms:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(f_pos, mod_db, linewidth=0.7)
    for fr in referencias:
        if f1 <= fr <= f2:
            ax.axvline(fr, color="r", linestyle=":", alpha=0.6)
    ax.set_xlim(f1, f2)
    ax.set_ylim(ymin, ymax)               # misma escala vertical en los cuatro
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("Frecuencia [Hz]")
    ax.set_ylabel("Magnitud [dB]")
    ax.grid(True, linestyle=":", alpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR_SALIDA, f"4_2_espectro_{nombre}.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)
plt.close(fig)