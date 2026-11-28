"""
Señales y Sistemas - TPE3: Modulación FM
Ejercicio 2: Ancho de banda y regla de Carson (imágenes individuales)
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

DIR_EJ2 = os.path.dirname(os.path.abspath(__file__))
DIR_TP3 = os.path.dirname(DIR_EJ2)
for carpeta in (DIR_TP3, os.path.join(DIR_TP3, "e1-ia")):
    if os.path.isfile(os.path.join(carpeta, "utils_tp3.py")):
        sys.path.insert(0, carpeta)
        break

from utils_tp3 import leer_audio, normalizar, espectrograma_db, dibujar_espectrograma_ax, modular_fm

DIR_IMG = os.path.join(DIR_EJ2, "img")


def estimar_ancho_grafico(f, S_db, umbral_db=35.0):
    """Estima la banda visible donde el máximo temporal supera (pico - umbral_db)."""
    max_por_frec = np.max(S_db, axis=1)
    frec_visibles = f[max_por_frec >= (np.max(max_por_frec) - umbral_db)]
    f_min, f_max = float(frec_visibles.min()), float(frec_visibles.max())
    return f_min, f_max, f_max - f_min


def regla_carson(delta_f, f_max_mensaje):
    """Regla de Carson: B_C = 2 * (delta_f + f_max)."""
    return 2.0 * (delta_f + f_max_mensaje)


def main():
    ruta_wav = os.path.join(DIR_TP3, "e1-ia", "ejc2.wav")
    if not os.path.isfile(ruta_wav):
        ruta_wav = os.path.join(os.path.dirname(DIR_TP3), "tp2", "ejc2", "ejc2.wav")

    fs, data = leer_audio(ruta_wav)
    m = normalizar(data)
    duracion = len(m) / fs

    fc = 12000.0
    f_max_voz = 4000.0
    umbral_db = 35.0
    os.makedirs(DIR_IMG, exist_ok=True)

    espectros = []
    for kf in (1000.0, 5000.0):
        s_fm = modular_fm(m, fc=fc, kf=kf, fs=fs)
        f, t, S_db = espectrograma_db(s_fm, fs, ventana_ms=40.0)
        espectros.append((kf, f, t, S_db))

    vmax = max(float(np.max(item[3])) for item in espectros)
    vmin = vmax - 80.0

    for kf, f, t, S_db in espectros:
        mask = f <= 25000.0
        f_inf, f_sup, B_est = estimar_ancho_grafico(f[mask], S_db[mask], umbral_db=umbral_db)
        B_carson = regla_carson(delta_f=kf, f_max_mensaje=f_max_voz)

        print(f"FM kf = {int(kf//1000)} kHz -> B_est = {B_est/1e3:.2f} kHz [{f_inf/1e3:.1f}-{f_sup/1e3:.1f} kHz] | Carson = {B_carson/1e3:.1f} kHz")

        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        pcm = dibujar_espectrograma_ax(
            ax, f, t, S_db,
            titulo=rf"Ancho de banda FM ($f_c = 12\,$kHz, $k_f = {int(kf//1000)}\,$kHz)",
            fmin=0.0, fmax=25000.0, t_min=0.0, t_max=duracion, vmin=vmin, vmax=vmax,
        )
        ax.axhline(f_inf, color="lime", linewidth=1.4, label=rf"Estimado $B \approx {B_est/1e3:.1f}\,$kHz")
        ax.axhline(f_sup, color="lime", linewidth=1.4)
        ax.axhline(fc - B_carson / 2, color="tomato", linestyle="--", linewidth=1.4,
                   label=rf"Carson $B_C = {B_carson/1e3:.0f}\,$kHz")
        ax.axhline(fc + B_carson / 2, color="tomato", linestyle="--", linewidth=1.4)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.88)
        fig.colorbar(pcm, ax=ax, label="Potencia [dB]")
        fig.tight_layout()

        ruta_img = os.path.join(DIR_IMG, f"2_ancho_banda_kf{int(kf//1000)}kHz.png")
        fig.savefig(ruta_img, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  -> Guardado: {ruta_img}")


if __name__ == "__main__":
    main()
