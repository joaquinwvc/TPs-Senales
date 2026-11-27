"""
Señales y Sistemas - TPE3: Modulación FM
Ejercicio 1: Modulación de frecuencia
    1.1 Señal FM de 2 s (fc=20 Hz, fm=1 Hz, delta_f=10 Hz) superpuesta con m(t)
        y comparada con la señal AM del Ejercicio 5 del TPE1.
    1.2 Señales FM de 5 s (fc=1 kHz) para las 6 configuraciones de la Tabla 1:
        guardado WAV, FFT y espectrograma comparativos en la misma escala.
    1.3 Voz m(t) del Ejercicio 2 del TPE2 modulada en FM (fc=12 kHz, kf=1 kHz y 5 kHz):
        guardado WAV y comparación de espectrogramas con la señal AM del TPE2.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Permite importar utils_tp3 sin importar desde qué directorio se ejecute el script
DIR_EJ1 = os.path.dirname(os.path.abspath(__file__))
DIR_TP3 = os.path.dirname(DIR_EJ1)
if DIR_TP3 not in sys.path:
    sys.path.insert(0, DIR_TP3)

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


# -----------------------------------------------------------------------------
# Inciso 1.1: FM vs AM del Ejercicio 5 del TPE1
# -----------------------------------------------------------------------------
def inciso_1_1(fs=FS_DEFAULT):
    """
    Genera 2 s de s_FM(t) con m(t) = cos(2*pi*1*t), fc = 20 Hz, delta_f = 10 Hz,
    la grafica superpuesta con m(t) y la compara lado a lado (misma escala)
    con x(t) = (1 + 0.5*cos(2*pi*t))*cos(2*pi*20*t) del Ejercicio 5 del TPE1.
    """
    duracion = 2.0
    fc = 20.0
    fm = 1.0
    delta_f = 10.0  # Como max|m(t)| = 1, kf = delta_f = 10 Hz

    t = np.arange(0.0, duracion, 1.0 / fs)
    m = np.cos(2.0 * np.pi * fm * t)

    # Señal FM según Ec. (7)
    s_fm = modular_fm(m, fc=fc, kf=delta_f, fs=fs)

    # Señal AM del Ejercicio 5 del TPE1 (reutilizada de tp1/tp1.py, función ejc5)
    s_am_tp1 = (1.0 + 0.5 * m) * np.cos(2.0 * np.pi * fc * t)
    envolvente_am = 1.0 + 0.5 * m

    fig, (ax_fm, ax_am) = plt.subplots(1, 2, figsize=(11.5, 3.6), sharex=True, sharey=True)

    # Panel izquierdo: FM superpuesta con el mensaje m(t)
    ax_fm.plot(t, s_fm, color="tab:blue", linewidth=1.1, label=r"$s_{\mathrm{FM}}(t)$ ($f_c=20\,$Hz, $\Delta f=10\,$Hz)")
    ax_fm.plot(t, m, color="tab:red", linestyle="--", linewidth=1.6, label=r"$m(t) = \cos(2\pi \cdot 1\,t)$")
    ax_fm.set_title("Modulación FM superpuesta con el mensaje", fontsize=10.5)
    ax_fm.set_xlabel("Tiempo [s]")
    ax_fm.set_ylabel("Amplitud")
    ax_fm.set_xlim(0.0, duracion)
    ax_fm.set_ylim(-1.65, 2.15)
    ax_fm.grid(True, linestyle=":", alpha=0.7)
    ax_fm.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel derecho: Señal del Ejercicio 5 del TPE1 en la misma escala
    ax_am.plot(t, s_am_tp1, color="tab:blue", linewidth=1.1, label=r"$x_{\mathrm{TPE1}}(t) = [1 + 0{,}5\,m(t)]\cos(2\pi \cdot 20\,t)$")
    ax_am.plot(t, envolvente_am, color="tab:orange", linestyle="--", linewidth=1.4, label=r"Envolvente $\pm[1 + 0{,}5\,m(t)]$")
    ax_am.plot(t, -envolvente_am, color="tab:orange", linestyle="--", linewidth=1.4)
    ax_am.plot(t, m, color="tab:red", linestyle=":", linewidth=1.2, alpha=0.85, label=r"$m(t)$")
    ax_am.set_title("Señal AM del Ejercicio 5 (TPE1)", fontsize=10.5)
    ax_am.set_xlabel("Tiempo [s]")
    ax_am.grid(True, linestyle=":", alpha=0.7)
    ax_am.legend(loc="upper right", ncol=2, fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    ruta_img = os.path.join(DIR_IMG, "1_1_comparacion_fm_vs_am_tpe1.png")
    os.makedirs(DIR_IMG, exist_ok=True)
    fig.savefig(ruta_img, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[1.1] Figura guardada en: {ruta_img}")


# -----------------------------------------------------------------------------
# Inciso 1.2: Configuraciones de la Tabla 1 (Serie 1 y Serie 2)
# -----------------------------------------------------------------------------
def _procesar_serie_tabla1(nombre_serie, titulo_serie, configs, fs=FS_DEFAULT):
    """
    Genera las 3 señales de una serie (5 s, fc = 1 kHz), guarda sus WAVs
    y construye una grilla compacta 2x3 (arriba: FFT, abajo: Espectrograma)
    con escalas idénticas en frecuencia, amplitud y potencia [dB].
    """
    duracion = 5.0
    fc = 1000.0
    t = np.arange(0.0, duracion, 1.0 / fs)

    fmin_zoom, fmax_zoom = 0.0, 2200.0
    ventana_ms = 40.0
    nfft_spec = 8192

    resultados = []
    vmax_global = -np.inf

    for fm, delta_f in configs:
        m = np.cos(2.0 * np.pi * fm * t)
        s_fm = modular_fm(m, fc=fc, kf=delta_f, fs=fs)

        # Guardar WAV (5 s a 96 kHz)
        nombre_wav = f"{nombre_serie}_fm{int(fm)}Hz_df{int(delta_f)}Hz.wav"
        ruta_wav = os.path.join(DIR_AUDIOS, nombre_wav)
        guardar_wav(ruta_wav, fs, s_fm, escala=0.9)

        # FFT normalizada
        f_fft, mod_fft, _ = fft_normalizada(s_fm, fs)

        # Espectrograma en dB (overlap 0.75 para seguir con suavidad el barrido de fm=2 Hz)
        f_sp, t_sp, S_db = espectrograma_db(
            s_fm, fs, ventana_ms=ventana_ms, nfft=nfft_spec, overlap=0.75
        )
        vmax_global = max(vmax_global, float(np.max(S_db)))

        resultados.append({
            "fm": fm,
            "df": delta_f,
            "beta": delta_f / fm,
            "ruta_wav": ruta_wav,
            "f_fft": f_fft,
            "mod_fft": mod_fft,
            "f_sp": f_sp,
            "t_sp": t_sp,
            "S_db": S_db,
        })
        print(f"  -> WAV guardado: {ruta_wav} (beta = {delta_f / fm:.2f})")

    vmin_global = vmax_global - 80.0

    # Grilla compacta 2x3: fila 0 = FFT, fila 1 = Espectrograma
    fig, ejes = plt.subplots(
        2, 3, figsize=(12.2, 5.4),
        gridspec_kw={"height_ratios": [1.0, 1.15]},
    )

    pcm_ref = None
    for col, res in enumerate(resultados):
        fm = res["fm"]
        df = res["df"]
        beta = res["beta"]

        # --- Fila superior: FFT ---
        ax_top = ejes[0, col]
        mask_f = (res["f_fft"] >= fmin_zoom) & (res["f_fft"] <= fmax_zoom)
        ax_top.plot(res["f_fft"][mask_f], res["mod_fft"][mask_f], color="tab:blue", linewidth=0.9)
        ax_top.set_xlim(fmin_zoom, fmax_zoom)
        ax_top.set_ylim(0.0, 0.52)
        ax_top.grid(True, linestyle=":", alpha=0.7)
        ax_top.set_title(
            rf"$f_m = {int(fm)}\,$Hz, $\Delta f = {int(df)}\,$Hz ($\beta = {beta:g}$)",
            fontsize=10,
        )
        ax_top.set_xlabel("Frecuencia [Hz]")
        if col == 0:
            ax_top.set_ylabel("Amplitud normalizada $|S(f)|$")
        else:
            ax_top.tick_params(labelleft=False)

        # --- Fila inferior: Espectrograma ---
        ax_bot = ejes[1, col]
        pcm_ref = dibujar_espectrograma_ax(
            ax_bot,
            res["f_sp"],
            res["t_sp"],
            res["S_db"],
            titulo="",
            fmin=fmin_zoom,
            fmax=fmax_zoom,
            t_min=0.0,
            t_max=duracion,
            vmin=vmin_global,
            vmax=vmax_global,
        )
        if col > 0:
            ax_bot.set_ylabel("")
            ax_bot.tick_params(labelleft=False)

    fig.suptitle(titulo_serie, fontsize=11.5, y=0.975)
    fig.tight_layout(rect=[0.0, 0.0, 0.92, 0.945])

    # Única barra de color compartida a la derecha de los 3 espectrogramas
    pos_bot_right = ejes[1, -1].get_position()
    cbar_ax = fig.add_axes([0.935, pos_bot_right.y0, 0.014, pos_bot_right.height])
    fig.colorbar(pcm_ref, cax=cbar_ax, label="Potencia [dB]")

    ruta_img = os.path.join(DIR_IMG, f"1_2_{nombre_serie}_fft_espectrograma.png")
    os.makedirs(DIR_IMG, exist_ok=True)
    fig.savefig(ruta_img, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[1.2] Figura guardada en: {ruta_img}")


def inciso_1_2(fs=FS_DEFAULT):
    """Ejecuta Serie 1 (delta_f = 300 Hz fijo) y Serie 2 (fm = 100 Hz fijo) de la Tabla 1."""
    serie_1 = [(2, 300), (100, 300), (500, 300)]
    serie_2 = [(100, 30), (100, 100), (100, 600)]

    print("[1.2] Generando Serie 1 (delta_f = 300 Hz constante)...")
    _procesar_serie_tabla1(
        "serie1",
        r"Serie 1 ($\Delta f = 300\,$Hz constante, $f_c = 1\,$kHz): FFT (arriba) y espectrograma de $40\,$ms (abajo)",
        serie_1,
        fs=fs,
    )

    print("[1.2] Generando Serie 2 (fm = 100 Hz constante)...")
    _procesar_serie_tabla1(
        "serie2",
        r"Serie 2 ($f_m = 100\,$Hz constante, $f_c = 1\,$kHz): FFT (arriba) y espectrograma de $40\,$ms (abajo)",
        serie_2,
        fs=fs,
    )


# -----------------------------------------------------------------------------
# Inciso 1.3: Modulación FM de la voz del TPE2 vs señal AM del TPE2
# -----------------------------------------------------------------------------
def cargar_voz_tpe2():
    """Busca ejc2.wav en tp3/ (autoejecutable) o como respaldo en ../tp2/ejc2/."""
    candidatos = [
        os.path.join(DIR_TP3, "ejc2.wav"),
        os.path.join(os.path.dirname(DIR_TP3), "tp2", "ejc2", "ejc2.wav"),
    ]
    for ruta in candidatos:
        if os.path.isfile(ruta):
            fs, data = leer_audio(ruta)
            if data.ndim > 1:
                data = data[:, 0]
            return fs, normalizar(data), ruta
    raise FileNotFoundError(
        "No se encontró 'ejc2.wav' ni en tp3/ ni en tp2/ejc2/."
    )


def inciso_1_3():
    """
    Modula en FM la voz m(t) del Ejercicio 2 del TPE2 con fc = 12 kHz para
    kf = 1 kHz y kf = 5 kHz, guarda los WAVs y compara sus espectrogramas con
    el de la señal AM del TPE2 (fc = 8 kHz, mu = 0.8) en la misma escala.
    """
    fs, m, ruta_usada = cargar_voz_tpe2()
    duracion = len(m) / fs
    print(f"[1.3] Voz cargada desde '{ruta_usada}' (fs = {fs} Hz, dur = {duracion:.3f} s)")

    fc_fm = 12000.0
    s_fm_1k = modular_fm(m, fc=fc_fm, kf=1000.0, fs=fs)
    s_fm_5k = modular_fm(m, fc=fc_fm, kf=5000.0, fs=fs)

    # Señal AM del Ejercicio 2.4 del TPE2 (reutilizando parámetros exactos de tp2/ejc2/ejc2.py)
    fc_am, mu_am = 8000.0, 0.8
    s_am = modular_am(m, fc=fc_am, mu=mu_am, fs=fs)

    # Guardar los WAVs FM generados (requisito obligatorio de Sección 3)
    ruta_wav_1k = os.path.join(DIR_AUDIOS, "voz_fm_fc12kHz_kf1kHz.wav")
    ruta_wav_5k = os.path.join(DIR_AUDIOS, "voz_fm_fc12kHz_kf5kHz.wav")
    guardar_wav(ruta_wav_1k, fs, s_fm_1k, escala=0.9)
    guardar_wav(ruta_wav_5k, fs, s_fm_5k, escala=0.9)
    print(f"  -> WAV guardado: {ruta_wav_1k}")
    print(f"  -> WAV guardado: {ruta_wav_5k}")

    # Calcular los 3 espectrogramas con la ventana de 40 ms usada en TPE2
    ventana_ms = 40.0
    casos = [
        (s_fm_1k, r"FM: $f_c = 12\,$kHz, $k_f = 1\,$kHz"),
        (s_fm_5k, r"FM: $f_c = 12\,$kHz, $k_f = 5\,$kHz"),
        (s_am,    r"AM (TPE2): $f_c = 8\,$kHz, $\mu = 0{,}8$"),
    ]

    espectros = []
    vmax_global = -np.inf
    for senal, etiqueta in casos:
        f_sp, t_sp, S_db = espectrograma_db(senal, fs, ventana_ms=ventana_ms)
        vmax_global = max(vmax_global, float(np.max(S_db)))
        espectros.append((f_sp, t_sp, S_db, etiqueta))

    vmin_global = vmax_global - 80.0
    fmax_vista = 26000.0  # Cubre cómodamente fc=8 kHz (AM) y fc=12 kHz +- banda (FM)

    fig, ejes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharex=True, sharey=True)
    pcm_ref = None
    for idx, (ax, (f_sp, t_sp, S_db, etiqueta)) in enumerate(zip(ejes, espectros)):
        pcm_ref = dibujar_espectrograma_ax(
            ax,
            f_sp,
            t_sp,
            S_db,
            titulo=etiqueta,
            fmin=0.0,
            fmax=fmax_vista,
            t_min=0.0,
            t_max=duracion,
            vmin=vmin_global,
            vmax=vmax_global,
        )
        if idx > 0:
            ax.set_ylabel("")

    fig.suptitle("Espectrogramas de la señal de voz modulada (ventana de 40 ms, misma escala)", fontsize=11.5, y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 0.92, 0.945])

    pos_last = ejes[-1].get_position()
    cbar_ax = fig.add_axes([0.935, pos_last.y0, 0.014, pos_last.height])
    fig.colorbar(pcm_ref, cax=cbar_ax, label="Potencia [dB]")

    ruta_img = os.path.join(DIR_IMG, "1_3_comparacion_voz_fm_vs_am.png")
    os.makedirs(DIR_IMG, exist_ok=True)
    fig.savefig(ruta_img, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[1.3] Figura guardada en: {ruta_img}")


def main():
    inciso_1_1()
    inciso_1_2()
    inciso_1_3()
    print("\nEjercicio 1 completado exitosamente.")


if __name__ == "__main__":
    main()
