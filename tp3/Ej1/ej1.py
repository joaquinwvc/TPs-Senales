"""
Señales y Sistemas - TPE3: Modulación FM
Ejercicio 1: Modulación de frecuencia (gráficos individuales con escalas unificadas)
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

DIR_EJ1 = os.path.dirname(os.path.abspath(__file__))
DIR_BASE = os.path.dirname(DIR_EJ1)
for carpeta in (DIR_BASE, os.path.join(DIR_BASE, "e1-ia")):
    if os.path.isfile(os.path.join(carpeta, "utils_tp3.py")):
        sys.path.insert(0, carpeta)
        break

from utils_tp3 import (
    FS_DEFAULT,
    leer_audio,
    normalizar,
    guardar_wav,
    fft_normalizada,
    espectrograma_db,
    dibujar_espectrograma_ax,
    modular_am,
    modular_fm,
)

DIR_IMG = os.path.join(DIR_EJ1, "img")
DIR_AUDIOS = os.path.join(DIR_EJ1, "audios")


def guardar_fft_individual(f_fft, mod_fft, titulo, ruta, fmin=0.0, fmax=2200.0, ymax=0.52):
    """Guarda un gráfico individual de FFT con escala fija para comparar lado a lado."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    mask = (f_fft >= fmin) & (f_fft <= fmax)

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(f_fft[mask], mod_fft[mask], color="tab:blue", linewidth=1.0)
    ax.set_xlim(fmin, fmax)
    ax.set_ylim(0.0, ymax)
    ax.set_xlabel("Frecuencia [Hz]")
    ax.set_ylabel("Amplitud normalizada $|S(f)|$")
    ax.set_title(titulo, fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    fig.tight_layout()
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)


def guardar_espectrograma_individual(f_sp, t_sp, S_db, titulo, ruta, fmax, duracion, vmin, vmax):
    """Guarda un espectrograma individual con rango de potencia fijo [vmin, vmax]."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    pcm = dibujar_espectrograma_ax(
        ax, f_sp, t_sp, S_db,
        titulo=titulo, fmin=0.0, fmax=fmax,
        t_min=0.0, t_max=duracion, vmin=vmin, vmax=vmax,
    )
    fig.colorbar(pcm, ax=ax, label="Potencia [dB]")
    fig.tight_layout()
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Inciso 1.1: Señal FM superpuesta con m(t) y señal AM del Ej. 5 del TPE1
# -----------------------------------------------------------------------------
def inciso_1_1(fs=FS_DEFAULT):
    duracion = 2.0
    fc, fm, delta_f = 20.0, 1.0, 10.0
    t = np.arange(0.0, duracion, 1.0 / fs)
    m = np.cos(2.0 * np.pi * fm * t)

    s_fm = modular_fm(m, fc=fc, kf=delta_f, fs=fs)
    s_am_tp1 = (1.0 + 0.5 * m) * np.cos(2.0 * np.pi * fc * t)
    env_am = 1.0 + 0.5 * m

    carpeta_1 = os.path.join(DIR_IMG, "1")
    os.makedirs(carpeta_1, exist_ok=True)

    # 1) Señal FM superpuesta con el mensaje
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ax.plot(t, s_fm, color="tab:blue", linewidth=1.1, label=r"$s_{\mathrm{FM}}(t)$ ($f_c=20\,$Hz, $\Delta f=10\,$Hz)")
    ax.plot(t, m, color="tab:red", linestyle="--", linewidth=1.6, label=r"$m(t) = \cos(2\pi \cdot 1\,t)$")
    ax.set_xlim(0.0, duracion)
    ax.set_ylim(-1.65, 2.05)
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Amplitud")
    ax.set_title("Señal FM superpuesta con $m(t)$", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_1, "1_1_fm_superpuesta.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2) Señal AM del Ejercicio 5 del TPE1 (misma escala)
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ax.plot(t, s_am_tp1, color="tab:blue", linewidth=1.1, label=r"$x_{\mathrm{TPE1}}(t) = [1 + 0{,}5\,m(t)]\cos(2\pi \cdot 20\,t)$")
    ax.plot(t, env_am, color="tab:orange", linestyle="--", linewidth=1.4, label=r"Envolvente $\pm[1 + 0{,}5\,m(t)]$")
    ax.plot(t, -env_am, color="tab:orange", linestyle="--", linewidth=1.4)
    ax.plot(t, m, color="tab:red", linestyle=":", linewidth=1.2, label=r"$m(t)$")
    ax.set_xlim(0.0, duracion)
    ax.set_ylim(-1.65, 2.05)
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Amplitud")
    ax.set_title("Señal AM del Ejercicio 5 (TPE1)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta_1, "1_1_am_tpe1.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[1.1] Imágenes individuales guardadas en: {carpeta_1}")


# -----------------------------------------------------------------------------
# Inciso 1.2: Tabla 1 (Serie 1 y Serie 2) con imágenes individuales
# -----------------------------------------------------------------------------
def _procesar_serie(nombre_serie, configs, fs=FS_DEFAULT):
    duracion = 5.0
    fc = 1000.0
    t = np.arange(0.0, duracion, 1.0 / fs)
    carpeta_2 = os.path.join(DIR_IMG, "2")

    datos = []
    vmax_serie = -np.inf

    for fm, df in configs:
        m = np.cos(2.0 * np.pi * fm * t)
        s_fm = modular_fm(m, fc=fc, kf=df, fs=fs)

        etiqueta_archivo = f"{nombre_serie}_fm{int(fm)}Hz_df{int(df)}Hz"
        guardar_wav(os.path.join(DIR_AUDIOS, f"{etiqueta_archivo}.wav"), fs, s_fm, escala=0.9)

        f_fft, mod_fft, _ = fft_normalizada(s_fm, fs)
        f_sp, t_sp, S_db = espectrograma_db(s_fm, fs, ventana_ms=40.0, nfft=8192, overlap=0.75)
        vmax_serie = max(vmax_serie, float(np.max(S_db)))
        datos.append((fm, df, etiqueta_archivo, f_fft, mod_fft, f_sp, t_sp, S_db))

    vmin_serie = vmax_serie - 80.0

    for fm, df, etiqueta_archivo, f_fft, mod_fft, f_sp, t_sp, S_db in datos:
        titulo = rf"$f_m = {int(fm)}\,$Hz, $\Delta f = {int(df)}\,$Hz"
        guardar_fft_individual(
            f_fft, mod_fft,
            titulo=f"FFT — {titulo}",
            ruta=os.path.join(carpeta_2, f"fft_{etiqueta_archivo}.png"),
            fmin=0.0, fmax=2200.0, ymax=0.52,
        )
        guardar_espectrograma_individual(
            f_sp, t_sp, S_db,
            titulo=f"Espectrograma — {titulo}",
            ruta=os.path.join(carpeta_2, f"espectrograma_{etiqueta_archivo}.png"),
            fmax=2200.0, duracion=duracion, vmin=vmin_serie, vmax=vmax_serie,
        )
    print(f"[1.2] {nombre_serie}: WAVs en '{DIR_AUDIOS}' e imágenes en '{carpeta_2}'")


def inciso_1_2(fs=FS_DEFAULT):
    _procesar_serie("serie1", [(2, 300), (100, 300), (500, 300)], fs=fs)
    _procesar_serie("serie2", [(100, 30), (100, 100), (100, 600)], fs=fs)


# -----------------------------------------------------------------------------
# Inciso 1.3: Voz modulada en FM vs AM del TPE2 (imágenes individuales)
# -----------------------------------------------------------------------------
def inciso_1_3():
    ruta_wav = os.path.join(DIR_BASE, "ejc2.wav")
    if not os.path.isfile(ruta_wav):
        ruta_wav = os.path.join(os.path.dirname(os.path.dirname(DIR_BASE)), "tp2", "ejc2", "ejc2.wav")

    fs, data = leer_audio(ruta_wav)
    m = normalizar(data)
    duracion = len(m) / fs

    s_fm_1k = modular_fm(m, fc=12000.0, kf=1000.0, fs=fs)
    s_fm_5k = modular_fm(m, fc=12000.0, kf=5000.0, fs=fs)
    s_am = modular_am(m, fc=8000.0, mu=0.8, fs=fs)

    guardar_wav(os.path.join(DIR_AUDIOS, "voz_fm_fc12kHz_kf1kHz.wav"), fs, s_fm_1k, escala=0.9)
    guardar_wav(os.path.join(DIR_AUDIOS, "voz_fm_fc12kHz_kf5kHz.wav"), fs, s_fm_5k, escala=0.9)

    casos = [
        (s_fm_1k, r"Voz FM ($f_c = 12\,$kHz, $k_f = 1\,$kHz)", "espectrograma_voz_fm_kf1kHz.png"),
        (s_fm_5k, r"Voz FM ($f_c = 12\,$kHz, $k_f = 5\,$kHz)", "espectrograma_voz_fm_kf5kHz.png"),
        (s_am,    r"Voz AM TPE2 ($f_c = 8\,$kHz, $\mu = 0{,}8$)", "espectrograma_voz_am_tpe2.png"),
    ]

    calculados = []
    vmax_global = -np.inf
    for senal, titulo, nombre_png in casos:
        f_sp, t_sp, S_db = espectrograma_db(senal, fs, ventana_ms=40.0)
        vmax_global = max(vmax_global, float(np.max(S_db)))
        calculados.append((f_sp, t_sp, S_db, titulo, nombre_png))

    vmin_global = vmax_global - 80.0
    carpeta_3 = os.path.join(DIR_IMG, "3")

    for f_sp, t_sp, S_db, titulo, nombre_png in calculados:
        guardar_espectrograma_individual(
            f_sp, t_sp, S_db,
            titulo=titulo,
            ruta=os.path.join(carpeta_3, nombre_png),
            fmax=25000.0, duracion=duracion, vmin=vmin_global, vmax=vmax_global,
        )
    print(f"[1.3] Imágenes individuales de voz guardadas en: {carpeta_3}")


def main():
    inciso_1_1()
    inciso_1_2()
    inciso_1_3()
    print("\nEjercicio 1 finalizado.")


if __name__ == "__main__":
    main()
