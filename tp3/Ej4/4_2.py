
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
    ("Espectro completo",              0,     fs / 2),
    ("Zoom: L+R, piloto y L-R inferior", 0,     38e3),
    ("Zoom: alrededor de 57 kHz (RDS)", 50e3,  65e3),
]
referencias = [19e3, 38e3, 57e3] #Hz

fig, axs = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)
for ax, (titulo, f1, f2) in zip(axs, zooms):
    ax.plot(f_pos, mod_db, linewidth=0.7)
    for fr in referencias:
        if f1 <= fr <= f2:
            ax.axvline(fr, color="r", linestyle=":", alpha=0.6)
    ax.set_xlim(f1, f2)
    ax.set_ylim(ymin, ymax)
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("Frecuencia [Hz]")
    ax.set_ylabel("Magnitud [dB]")
    ax.grid(True, linestyle=":", alpha=0.7)
fig.savefig(os.path.join(DIR_SALIDA, "4_2_espectro_multiplex.png"), dpi=300)
plt.close(fig)

# Niveles de los picos para identificar componentes
def pico_en_banda(f, y_db, f1, f2):
    m = (f >= f1) & (f <= f2)
    i = np.argmax(y_db[m])
    return f[m][i], y_db[m][i]

f_p, a_p = pico_en_banda(f_pos, mod_db, 18e3, 20e3)
print(f"Piloto: {f_p:.1f} Hz, {a_p:.1f} dB")
f_r, a_r = pico_en_banda(f_pos, mod_db, 56e3, 58e3)
print(f"Zona 57 kHz: pico en {f_r:.1f} Hz, {a_r:.1f} dB")

#Espectrograma-------------------------------------------------------------------------
x_esp = x if T_MAX_ESPEC is None else x[: int(T_MAX_ESPEC * fs)]
f_s, t_s, S_db = utils.espectrograma_db(x_esp, fs, ventana_ms=40)   # ~25 Hz de resolución
vmax = float(S_db.max())
vmin = vmax - 90.0

fig, axs = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
pcm = utils.dibujar_espectrograma_ax(
    axs[0], f_s, t_s, S_db, titulo="Espectrograma completo (ventana de 40 ms)",
    fmin=0, fmax=fs / 2, vmin=vmin, vmax=vmax, shading="auto",
)
utils.dibujar_espectrograma_ax(
    axs[1], f_s, t_s, S_db, titulo="Zoom: 15 a 60 kHz",
    fmin=15e3, fmax=60e3, vmin=vmin, vmax=vmax, shading="auto",
)
fig.colorbar(pcm, ax=axs, label="Potencia [dB]")
fig.savefig(os.path.join(DIR_SALIDA, "4_2_espectrograma_multiplex.png"), dpi=300)
plt.close(fig)