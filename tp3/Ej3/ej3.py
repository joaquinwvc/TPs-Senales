import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

# Rutas del proyecto (asumiendo que este archivo está en .../ej3/)
DIR_EJ3 = os.path.dirname(os.path.abspath(__file__))
DIR_TP3 = os.path.dirname(DIR_EJ3)

if DIR_TP3 not in sys.path:
    sys.path.insert(0, DIR_TP3)

# Si tu librería se llama "utils_tp3_2.py", reemplazá el nombre del módulo acá
from utils_tp3 import (
    FS_DEFAULT,
    analizar_sistema_discreto,
    dibujar_polos_ceros_ax,
    espectrograma,
    graficar_espectrograma,
    leer_audio,

    dibujar_espectrograma_ax,
    espectrograma_db,
    filtro_pasabajos,
    guardar_wav,
    normalizar,


    demodular_am,
    modular_am,
    modular_fm,
)


def disenar_derivador(fs=FS_DEFAULT):
    """
    Derivador discreto por diferencia hacia atrás:
        u[n] = fs * (s[n] - s[n-1])
        H(z) = fs * (1 - z^-1) = fs * (z - 1) / z
    """
    b = np.array([fs, -fs], dtype=np.float64)
    a = np.array([1.0, 0.0], dtype=np.float64)
    return b, a


def graficar_polos_ceros_derivador(b, a, fs, dir_salida):
    """Grafica y guarda el diagrama de polos y ceros del derivador discreto."""
    ceros, polos, _, _, _ = analizar_sistema_discreto(b, a, fs=fs)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    dibujar_polos_ceros_ax(
        ax,
        ceros,
        polos,
        titulo=r"Polos y ceros del derivador $H(z) = f_s(1 - z^{-1})$",
    )
    fig.tight_layout()
    ruta_salida = os.path.join(dir_salida, "ej3_i1_polos_ceros.png")
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_respuesta_frecuencia_derivador(
    b, a, fs, dir_salida, fc=12000.0, kf=5000.0
):
    """
    Grafica módulo y fase del derivador discreto superpuestos con los del
    derivador ideal H_ideal(f) = j * 2 * pi * f (eje de frecuencias en Hz).
    """
    _, _, _, f_hz, H = analizar_sistema_discreto(b, a, fs=fs)
    H_ideal = 1j * 2.0 * np.pi * f_hz

    fig, (ax_mag, ax_fase) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    # Módulo
    ax_mag.plot(f_hz, np.abs(H), linewidth=1.8, label=r"Derivador discreto $|H(f)|$")
    ax_mag.plot(
        f_hz,
        np.abs(H_ideal),
        "--",
        linewidth=1.5,
        label=r"Derivador ideal $|H_{\mathrm{ideal}}(f)| = 2\pi f$",
    )
    ax_mag.axvspan(
        fc - kf,
        fc + kf,
        color="tab:green",
        alpha=0.15,
        label=f"Banda $f_c \\pm k_f$ ({int(fc - kf)}–{int(fc + kf)} Hz)",
    )
    ax_mag.axvline(fc, color="tab:green", linestyle=":", linewidth=1.1, alpha=0.8)
    ax_mag.set_ylabel("Módulo [rad/s]")
    ax_mag.set_title("Respuesta en frecuencia: derivador discreto vs. derivador ideal")
    ax_mag.grid(True, linestyle=":", alpha=0.7)
    ax_mag.legend(loc="upper left", fontsize=8.5)

    # Fase (desde f > 0 para evitar el valor 0° artificial en f = 0 Hz)
    ax_fase.plot(
        f_hz[1:],
        np.angle(H[1:], deg=True),
        linewidth=1.8,
        label=r"Derivador discreto $\angle H(f)$",
    )
    ax_fase.plot(
        f_hz[1:],
        np.angle(H_ideal[1:], deg=True),
        "--",
        linewidth=1.5,
        label=r"Derivador ideal ($+90^\circ$)",
    )
    ax_fase.axvspan(fc - kf, fc + kf, color="tab:green", alpha=0.15)
    ax_fase.axvline(fc, color="tab:green", linestyle=":", linewidth=1.1, alpha=0.8)
    ax_fase.set_xlabel("Frecuencia [Hz]")
    ax_fase.set_ylabel("Fase [grados]")
    ax_fase.set_xlim(0, fs / 2.0)
    ax_fase.set_ylim(-5, 100)
    ax_fase.grid(True, linestyle=":", alpha=0.7)
    ax_fase.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    ruta_salida = os.path.join(dir_salida, "ej3_i1_respuesta_frecuencia.png")
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def aplicar_derivador_y_graficar_espectrograma(
    b, a, ruta_wav, dir_salida, fmin=0, fmax=30000
):
    """
    Lee la señal FM, le aplica el derivador discreto para obtener u[n]
    y guarda el espectrograma de la salida u(t).
    """
    fs_wav, data = leer_audio(ruta_wav)
    s = np.asarray(data, dtype=np.float64)
    if s.ndim > 1:
        s = s[:, 0]

    u = lfilter(b, a, s)

    f, t, S = espectrograma(u, fs_wav)
    ruta_salida = os.path.join(dir_salida, "ej3_i1_espectrograma_u.png")
    graficar_espectrograma(
        f,
        t,
        S,
        titulo=r"Espectrograma de la señal derivada $u(t)$ ($f_c = 12$ kHz, $k_f = 5$ kHz)",
        ruta_archivo=ruta_salida,
        fmin=fmin,
        fmax=fmax,
    )
    return fs_wav, s, u

def e3_1():
    dir_graficos = os.path.join(DIR_EJ3, "graficos")
    os.makedirs(dir_graficos, exist_ok=True)
    dir_graficos_1 = os.path.join(dir_graficos, "1")
    os.makedirs(dir_graficos_1, exist_ok=True)

    # Ajustar si el audio del Ej. 1 está en otra subcarpeta (p. ej. "e1/audios") 
    ruta_fm = os.path.join(DIR_TP3, "ej1", "audios", "voz_fm_fc12kHz_kf5kHz.wav") #la va a buscar dentro de ej1\audios

    # 1. Diseño del derivador
    b, a = disenar_derivador(fs=FS_DEFAULT)

    # 2. Diagrama de polos y ceros
    graficar_polos_ceros_derivador(b, a, FS_DEFAULT, dir_graficos_1)

    # 3. Respuesta en frecuencia comparada con el derivador ideal
    graficar_respuesta_frecuencia_derivador(b, a, FS_DEFAULT, dir_graficos_1)

    # 4. Aplicación del derivador a la señal FM y espectrograma de u(t)
    fs_wav, s, u = aplicar_derivador_y_graficar_espectrograma(
        b, a, ruta_fm, dir_graficos_1, fmin=0, fmax=30000
    )

    return fs_wav, u

#-------------------------------------------------------------------- 2
def elevar_al_cuadrado(u):
    """Eleva la señal derivada u(t) al cuadrado: c(t) = u(t)^2."""
    return np.square(u)


def graficar_tiempo_c(c, fs, dir_salida, intervalo=None, nombre_archivo=None):
    """
    Grafica c(t) = u(t)^2 en el tiempo.
    - Si intervalo is None: grafica la señal completa.
    - Si intervalo = (t_ini, t_fin) en segundos: grafica solo ese tramo (zoom).
    """
    t = np.arange(len(c)) / fs

    if intervalo is None:
        t_plot = t
        c_plot = c
        unidad_x = "s"
        titulo = r"Señal derivada elevada al cuadrado $c(t) = u^2(t)$"
        linewidth = 0.6
        archivo = nombre_archivo or "ej3_i2_tiempo_c.png"
    else:
        t_ini, t_fin = intervalo
        if t_ini >= t_fin:
            raise ValueError("El intervalo debe cumplir t_ini < t_fin.")

        i_ini = max(0, int(round(t_ini * fs)))
        i_fin = min(len(c), int(round(t_fin * fs)))
        if i_fin - i_ini < 2:
            raise ValueError("El intervalo está fuera de la señal o es demasiado corto.")

        t_seg = t[i_ini:i_fin]
        c_plot = c[i_ini:i_fin]

        # Si el tramo es menor a 0,1 s, pasa el eje horizontal a milisegundos
        if (t_seg[-1] - t_seg[0]) < 0.1:
            t_plot = t_seg * 1e3
            unidad_x = "ms"
        else:
            t_plot = t_seg
            unidad_x = "s"

        titulo = (
            r"Señal derivada elevada al cuadrado $c(t) = u^2(t)$ "
            f"({t_seg[0]:.4f} s – {t_seg[-1]:.4f} s)"
        )
        linewidth = 1.0
        archivo = nombre_archivo or "ej3_i2_tiempo_c_zoom.png"

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t_plot, c_plot, linewidth=linewidth)
    ax.set_xlim(t_plot[0], t_plot[-1])
    ax.ticklabel_format(useOffset=False, axis="x")
    ax.set_xlabel(f"Tiempo [{unidad_x}]")
    ax.set_ylabel(r"$c(t)$ [$\mathrm{s}^{-2}$]")
    ax.set_title(titulo)
    ax.grid(True, linestyle=":", alpha=0.7)

    fig.tight_layout()
    ruta_salida = os.path.join(dir_salida, archivo)
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    # plt.show()
    plt.close(fig)

def graficar_espectrograma_c(c, fs, dir_salida, fmin=0, fmax=48000):
    """Calcula y guarda el espectrograma de c(t) = u(t)^2."""
    f, t, S = espectrograma(c, fs)
    ruta_salida = os.path.join(dir_salida, "ej3_i2_espectrograma_c.png")
    graficar_espectrograma(
        f,
        t,
        S,
        titulo=r"Espectrograma de $c(t) = u^2(t)$ ($f_c = 12$ kHz, $k_f = 5$ kHz)",
        ruta_archivo=ruta_salida,
        fmin=fmin,
        fmax=fmax,
    )


def e3_2(fs_wav, u):
    dir_graficos = os.path.join(DIR_EJ3, "graficos")
    os.makedirs(dir_graficos, exist_ok=True)
    dir_graficos_2 = os.path.join(dir_graficos, "2")
    os.makedirs(dir_graficos_2, exist_ok=True)

    # 1. Elevar u(t) al cuadrado
    c = elevar_al_cuadrado(u)

    # 2. Gráfico en el tiempo (completa)
    graficar_tiempo_c(c, fs_wav, dir_graficos_2)
    graficar_tiempo_c(c, fs_wav, dir_graficos_2, intervalo=(1.515, 1.516), nombre_archivo="ej3_i2_tiempo_c_zoom.png")

    # 3. Espectrograma hasta Nyquist (48 kHz) para ver banda base y 2*fc (24 kHz)
    graficar_espectrograma_c(c, fs_wav, dir_graficos_2, fmin=0, fmax=48000)

    return c

#-------------------------------------------------------------------- 3
def filtrar_pasabajos_c(c, fs=FS_DEFAULT, f_corte=8000, orden=8):
    """
    Aplica un filtro pasabajos Butterworth de fase cero a c(t) = u(t)^2
    para conservar la componente lenta e(t) ≈ A(t)^2 / 2 y eliminar la
    componente en torno a 2*fc.
    """
    return filtro_pasabajos(c, fs=fs, f_corte=f_corte, orden=orden)


def recuperar_mensaje(e, kf=5000.0, fc=12000.0, quitar_continua_media=True):
    """
    Obtiene m_hat(t) a partir de la salida del pasabajos e(t):
    1. Calcula la raíz cuadrada del doble de e(t) (protegiendo contra
       mínimos valores negativos por rizado del filtro).
    2. Resta la componente continua (media real o valor teórico 2*pi*fc).
    3. Escala dividiendo por 2*pi*kf.
    """
    envolvente = np.sqrt(np.maximum(2.0 * e, 0.0))

    if quitar_continua_media:
        sin_continua = envolvente - np.mean(envolvente)
    else:
        sin_continua = envolvente - 2.0 * np.pi * fc

    m_hat = sin_continua / (2.0 * np.pi * kf)
    return m_hat


def cargar_mensaje_original(ruta_m):
    """Lee el audio original de voz m(t), lo pasa a mono y lo normaliza a max|m| = 1."""
    fs_m, data = leer_audio(ruta_m)
    m = np.asarray(data, dtype=np.float64)
    if m.ndim > 1:
        m = m[:, 0]
    m = normalizar(m)
    return fs_m, m


def graficar_comparacion_tiempo(
    m,
    m_hat,
    fs,
    dir_salida,
    intervalo=None,
    superpuestas=False,
    nombre_archivo=None,
):
    """
    Compara m(t) y m_hat(t) en el tiempo con la misma escala vertical.
    - Si intervalo is None: grafica la señal completa.
    - Si intervalo = (t_ini, t_fin) en segundos: grafica solo ese tramo (zoom).
    - Si superpuestas=False: grafica en dos paneles apilados con igual escala.
    - Si superpuestas=True: grafica ambas curvas superpuestas en un mismo eje.
    """
    n = min(len(m), len(m_hat))
    m_seg = m[:n]
    m_hat_seg = m_hat[:n]
    t = np.arange(n) / fs

    if intervalo is None:
        t_plot = t
        unidad_x = "s"
        sufijo_titulo = ""
        linewidth = 0.7
        archivo = nombre_archivo or "ej3_i3_comparacion_tiempo.png"
    else:
        t_ini, t_fin = intervalo
        if t_ini >= t_fin:
            raise ValueError("El intervalo debe cumplir t_ini < t_fin.")

        i_ini = max(0, int(round(t_ini * fs)))
        i_fin = min(n, int(round(t_fin * fs)))
        if i_fin - i_ini < 2:
            raise ValueError("El intervalo está fuera de la señal o es demasiado corto.")

        t_seg = t[i_ini:i_fin]
        m_seg = m_seg[i_ini:i_fin]
        m_hat_seg = m_hat_seg[i_ini:i_fin]

        if (t_seg[-1] - t_seg[0]) < 0.1:
            t_plot = t_seg * 1e3
            unidad_x = "ms"
        else:
            t_plot = t_seg
            unidad_x = "s"

        sufijo_titulo = f" ({t_seg[0]:.4f} s – {t_seg[-1]:.4f} s)"
        linewidth = 1.2
        archivo = nombre_archivo or "ej3_i3_comparacion_tiempo_zoom.png"

    y_max = 1.05 * max(float(np.max(np.abs(m_seg))), float(np.max(np.abs(m_hat_seg))), 1e-12)

    if superpuestas:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(t_plot, m_seg, linewidth=linewidth, label=r"Original $m(t)$")
        ax.plot(
            t_plot,
            m_hat_seg,
            "--",
            linewidth=linewidth,
            alpha=0.85,
            label=r"Demodulada $\hat{m}(t)$",
        )
        ax.set_xlim(t_plot[0], t_plot[-1])
        ax.set_ylim(-y_max, y_max)
        ax.ticklabel_format(useOffset=False, axis="x")
        ax.set_xlabel(f"Tiempo [{unidad_x}]")
        ax.set_ylabel("Amplitud [u.a.]")
        ax.set_title(
            r"Comparación temporal entre $m(t)$ y $\hat{m}(t)$" + sufijo_titulo
        )
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="upper right", fontsize=8.5)
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)

        ax1.plot(t_plot, m_seg, linewidth=linewidth, color="tab:blue")
        ax1.set_ylim(-y_max, y_max)
        ax1.set_ylabel(r"$m(t)$ [u.a.]")
        ax1.set_title(r"Mensaje original $m(t)$" + sufijo_titulo)
        ax1.grid(True, linestyle=":", alpha=0.7)

        ax2.plot(t_plot, m_hat_seg, linewidth=linewidth, color="tab:orange")
        ax2.set_xlim(t_plot[0], t_plot[-1])
        ax2.set_ylim(-y_max, y_max)
        ax2.ticklabel_format(useOffset=False, axis="x")
        ax2.set_xlabel(f"Tiempo [{unidad_x}]")
        ax2.set_ylabel(r"$\hat{m}(t)$ [u.a.]")
        ax2.set_title(r"Mensaje demodulado $\hat{m}(t)$" + sufijo_titulo)
        ax2.grid(True, linestyle=":", alpha=0.7)

    fig.tight_layout()
    ruta_salida = os.path.join(dir_salida, archivo)
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_comparacion_espectrogramas(m, m_hat, fs, dir_salida, fmin=0, fmax=8000):
    """
    Grafica los espectrogramas de m(t) y m_hat(t) uno al lado del otro
    compartiendo la misma escala de frecuencia y potencia [dB].
    """
    n = min(len(m), len(m_hat))
    f_m, t_m, S_m_db = espectrograma_db(m[:n], fs)
    f_hat, t_hat, S_hat_db = espectrograma_db(m_hat[:n], fs)

    vmax = max(float(np.max(S_m_db)), float(np.max(S_hat_db)))
    vmin = vmax - 80.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 4.5), sharey=True, constrained_layout=True
    )
    dibujar_espectrograma_ax(
        ax1,
        f_m,
        t_m,
        S_m_db,
        titulo=r"Espectrograma de $m(t)$ (original)",
        fmin=fmin,
        fmax=fmax,
        vmin=vmin,
        vmax=vmax,
    )
    pcm = dibujar_espectrograma_ax(
        ax2,
        f_hat,
        t_hat,
        S_hat_db,
        titulo=r"Espectrograma de $\hat{m}(t)$ (demodulada)",
        fmin=fmin,
        fmax=fmax,
        vmin=vmin,
        vmax=vmax,
    )
    ax2.set_ylabel("")
    fig.colorbar(pcm, ax=[ax1, ax2], label="Potencia [dB]")

    ruta_salida = os.path.join(dir_salida, "ej3_i3_comparacion_espectrogramas.png")
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def e3_3(fs_wav, c, fc=12000.0, kf=5000.0, f_corte=8000):
    dir_graficos = os.path.join(DIR_EJ3, "graficos")
    os.makedirs(dir_graficos, exist_ok=True)
    dir_graficos_3 = os.path.join(dir_graficos, "3")
    os.makedirs(dir_graficos_3, exist_ok=True)

    dir_audios = os.path.join(DIR_EJ3, "audios")
    os.makedirs(dir_audios, exist_ok=True)

    # Ajustar la ruta al archivo WAV de la voz original m(t) usada en el Ej. 1
    ruta_m = os.path.join(DIR_TP3, "ej1", "ejc2.wav")

    # 1. Filtrado pasabajos de c(t) -> e(t)
    e = filtrar_pasabajos_c(c, fs=fs_wav, f_corte=f_corte)

    # 2. Raíz cuadrada del doble, resta de continua y escalado -> m_hat(t)
    m_hat = recuperar_mensaje(e, kf=kf, fc=fc)

    # 3. Guardar m_hat(t) en WAV para comparar escuchándola con m(t)
    ruta_m_hat = os.path.join(dir_audios, "3_3_m_hat.wav")
    guardar_wav(ruta_m_hat, fs_wav, m_hat, escala=0.9)

    # 4. Cargar mensaje original m(t) y verificar frecuencia de muestreo
    fs_m, m = cargar_mensaje_original(ruta_m)
    if fs_m != fs_wav:
        raise ValueError(
            f"Las frecuencias de muestreo no coinciden: fs_m={fs_m} Hz vs fs_wav={fs_wav} Hz."
        )

    ruta_m_ = os.path.join(dir_audios, "3_3_m.wav")
    guardar_wav(ruta_m_, fs_wav, m, escala=0.9)


    # 5. Comparación en el tiempo (completa en paneles y zoom superpuesto)
    graficar_comparacion_tiempo(
        m,
        m_hat,
        fs_wav,
        dir_graficos_3,
        superpuestas=False,
        nombre_archivo="ej3_i3_comparacion_tiempo.png",
    )
    graficar_comparacion_tiempo(
        m,
        m_hat,
        fs_wav,
        dir_graficos_3,
        intervalo=(1.50, 1.53),
        superpuestas=True,
        nombre_archivo="ej3_i3_comparacion_tiempo_zoom.png",
    )

    # 6. Comparación en el espectrograma (misma escala de frecuencia y potencia)
    graficar_comparacion_espectrogramas(m, m_hat, fs_wav, dir_graficos_3, fmin=0, fmax=8000)

    return e, m_hat

#-------------------------------------------------------------------- 4
def graficar_tramo_senal(
    senal,
    fs,
    intervalo,
    dir_salida,
    nombre_archivo,
    ylabel,
    titulo="",
    color="tab:blue",
    linewidth=1.0,
    mostrar_eje_x=True,
    linea_cero=True,
):
    """
    Grafica un tramo corto de cualquier señal en el intervalo (t_ini, t_fin) [s]
    y guarda la figura individual lista para apilar en el informe.
    """
    t_ini, t_fin = intervalo
    if t_ini >= t_fin:
        raise ValueError("El intervalo debe cumplir t_ini < t_fin.")

    i_ini = max(0, int(round(t_ini * fs)))
    i_fin = min(len(senal), int(round(t_fin * fs)))
    if i_fin - i_ini < 2:
        raise ValueError("El intervalo está fuera de la señal o es demasiado corto.")

    t_seg = np.arange(i_ini, i_fin) / fs
    y_seg = np.asarray(senal[i_ini:i_fin], dtype=np.float64)

    # Si el tramo es menor a 0,1 s, pasa el eje horizontal a milisegundos
    if (t_seg[-1] - t_seg[0]) < 0.1:
        t_plot = t_seg * 1e3
        unidad_x = "ms"
    else:
        t_plot = t_seg
        unidad_x = "s"

    fig, ax = plt.subplots(figsize=(9, 2.8))
    if linea_cero:
        ax.axhline(0.0, color="gray", linewidth=0.7, alpha=0.5)

    ax.plot(t_plot, y_seg, linewidth=linewidth, color=color)
    ax.set_xlim(t_plot[0], t_plot[-1])
    ax.ticklabel_format(useOffset=False, axis="x")
    ax.set_ylabel(ylabel)

    if mostrar_eje_x:
        ax.set_xlabel(f"Tiempo [{unidad_x}]")
    else:
        ax.tick_params(axis="x", labelbottom=False)

    if titulo:
        ax.set_title(titulo, fontsize=10.5)

    ax.grid(True, linestyle=":", alpha=0.7)

    fig.tight_layout()
    ruta_salida = os.path.join(dir_salida, nombre_archivo)
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def e3_4(fs_wav, u, c, e, m_hat, intervalo=(1.515, 1.520)):
    dir_graficos = os.path.join(DIR_EJ3, "graficos")
    os.makedirs(dir_graficos, exist_ok=True)
    dir_graficos_4 = os.path.join(dir_graficos, "4")
    os.makedirs(dir_graficos_4, exist_ok=True)

    t_ini, t_fin = intervalo
    rango_txt = f"({t_ini * 1e3:.2f} ms – {t_fin * 1e3:.2f} ms)"

    senales = [
        (
            u,
            "ej3_i4_tramo_u.png",
            r"$u(t)$ [$\mathrm{s}^{-1}$]",
            rf"Salida del derivador $u(t)$ {rango_txt}",
            "tab:blue",
        ),
        (
            c,
            "ej3_i4_tramo_c.png",
            r"$c(t)$ [$\mathrm{s}^{-2}$]",
            rf"Señal elevada al cuadrado $c(t) = u^2(t)$ {rango_txt}",
            "tab:orange",
        ),
        (
            e,
            "ej3_i4_tramo_e.png",
            r"$e(t)$ [$\mathrm{s}^{-2}$]",
            rf"Salida del pasabajos $e(t)$ {rango_txt}",
            "tab:green",
        ),
        (
            m_hat,
            "ej3_i4_tramo_m_hat.png",
            r"$\hat{m}(t)$ [u.a.]",
            rf"Mensaje recuperado $\hat{{m}}(t)$ {rango_txt}",
            "tab:red",
        ),
    ]

    for senal, archivo, ylabel, titulo, color in senales:
        graficar_tramo_senal(
            senal,
            fs_wav,
            intervalo=intervalo,
            dir_salida=dir_graficos_4,
            nombre_archivo=archivo,
            ylabel=ylabel,
            titulo=titulo,
            color=color,
        )

#-------------------------------------------------------------------- 5
def sumar_ruido(senal, snr_db, rng=None):
    """
    Suma ruido blanco gaussiano de media cero a una señal ajustando su
    varianza para obtener la relación señal a ruido (SNR) indicada en dB.
    Sirve tanto para la señal FM como para la señal AM.
    """
    s = np.asarray(senal, dtype=np.float64)
    if rng is None:
        rng = np.random.default_rng()

    potencia_senal = np.mean(s ** 2)
    potencia_ruido = potencia_senal / (10.0 ** (snr_db / 10.0))
    desvio = np.sqrt(potencia_ruido)

    ruido = rng.normal(0.0, desvio, size=s.shape)
    return s + ruido


def detector_envolvente(x, fs=FS_DEFAULT, f_corte=8000, orden=8):
    """
    Detector de envolvente de dos etapas (Figuras 2 y 3):
    eleva al cuadrado, filtra pasabajos y calcula la raíz cuadrada del doble.
    Reutiliza elevar_al_cuadrado (inciso 2) y filtrar_pasabajos_c (inciso 3).
    """
    c = elevar_al_cuadrado(x)
    e = filtrar_pasabajos_c(c, fs=fs, f_corte=f_corte, orden=orden)
    return np.sqrt(np.maximum(2.0 * e, 0.0))


def demodular_fm(
    s,
    fs=FS_DEFAULT,
    fc=12000.0,
    kf=5000.0,
    f_corte=8000,
    orden=8,
    normalizar_amplitud=False,
):
    """
    Demodula una señal FM reutilizando los bloques de los incisos 1, 2 y 3:
    - normalizar_amplitud=False: demodulador de la Figura 2.
    - normalizar_amplitud=True: demodulador con normalización de la Figura 3
      (divide la envolvente de la derivada por la envolvente de la señal recibida).
    """
    b, a = disenar_derivador(fs=fs)
    u = lfilter(b, a, s)

    if not normalizar_amplitud:
        c = elevar_al_cuadrado(u)
        e = filtrar_pasabajos_c(c, fs=fs, f_corte=f_corte, orden=orden)
        return recuperar_mensaje(e, kf=kf, fc=fc, quitar_continua_media=True)

    # Figura 3: y1(t) ≈ A(t) * 2*pi*f_i(t), y2(t) ≈ A(t) => q(t) = y1 / y2 ≈ 2*pi*f_i(t)
    y1 = detector_envolvente(u, fs=fs, f_corte=f_corte, orden=orden)
    y2 = detector_envolvente(s, fs=fs, f_corte=f_corte, orden=orden)

    q = y1 / np.maximum(y2, 1e-12)
    sin_continua = q - np.mean(q)
    return sin_continua / (2.0 * np.pi * kf)


def e3_5(
    snrs_db=(30, 20, 10, 5, 0),
    fc_fm=12000.0,
    kf_fm=5000.0,
    fc_am=8000.0,
    mu_am=0.8,
    f_corte=8000,
    semilla=42,
):
    """
    Suma ruido con distintas SNR a las señales FM y AM antes del demodulador,
    demodula AM, FM sin normalización (Fig. 2) y FM con normalización (Fig. 3),
    y guarda únicamente los archivos WAV resultantes en ej3/audios/5/.
    """
    dir_audios_5 = os.path.join(DIR_EJ3, "audios", "5")
    os.makedirs(dir_audios_5, exist_ok=True)

    ruta_fm = os.path.join(DIR_TP3, "ej1", "audios", "voz_fm_fc12kHz_kf5kHz.wav")
    ruta_m = os.path.join(DIR_TP3, "ej1", "ejc2.wav")

    # 1. Cargar señal FM del Ej. 1 (fc = 12 kHz, kf = 5 kHz)
    fs_fm, data_fm = leer_audio(ruta_fm)
    s_fm = np.asarray(data_fm, dtype=np.float64)
    if s_fm.ndim > 1:
        s_fm = s_fm[:, 0]

    # 2. Cargar mensaje original m(t) y generar la señal AM del TPE2 (fc = 8 kHz, mu = 0.8)
    fs_m, m = cargar_mensaje_original(ruta_m)
    if fs_m != fs_fm:
        raise ValueError(
            f"Las frecuencias de muestreo no coinciden: fs_m={fs_m} Hz vs fs_fm={fs_fm} Hz."
        )
    s_am = modular_am(m, fc=fc_am, mu=mu_am, fs=fs_m)

    # 3. Sumar ruido para cada SNR, demodular y guardar los audios WAV
    rng = np.random.default_rng(semilla)

    for snr_db in snrs_db:
        etiqueta = f"{snr_db:g}dB"

        s_am_ruido = sumar_ruido(s_am, snr_db, rng=rng)
        s_fm_ruido = sumar_ruido(s_fm, snr_db, rng=rng)

        m_hat_am = demodular_am(
            s_am_ruido, fc=fc_am, mu=mu_am, fs=fs_m, f_corte=f_corte
        )
        m_hat_fm_sin_norm = demodular_fm(
            s_fm_ruido,
            fs=fs_fm,
            fc=fc_fm,
            kf=kf_fm,
            f_corte=f_corte,
            normalizar_amplitud=False,
        )
        m_hat_fm_con_norm = demodular_fm(
            s_fm_ruido,
            fs=fs_fm,
            fc=fc_fm,
            kf=kf_fm,
            f_corte=f_corte,
            normalizar_amplitud=True,
        )

        guardar_wav(
            os.path.join(dir_audios_5, f"3_5_am_snr{etiqueta}.wav"),
            fs_m,
            m_hat_am,
            escala=0.9,
        )
        guardar_wav(
            os.path.join(dir_audios_5, f"3_5_fm_sin_norm_snr{etiqueta}.wav"),
            fs_fm,
            m_hat_fm_sin_norm,
            escala=0.9,
        )
        guardar_wav(
            os.path.join(dir_audios_5, f"3_5_fm_con_norm_snr{etiqueta}.wav"),
            fs_fm,
            m_hat_fm_con_norm,
            escala=0.9,
        )

    print(f"Audios del inciso 5 guardados en: {dir_audios_5}")  

#-------------------------------------------------------------------- 6
def disenar_pre_de_enfasis(fs=FS_DEFAULT, tau=75e-6):
    """
    Diseña un pre-énfasis (un cero en z = alpha) y su de-énfasis inverso
    (un polo en z = alpha), normalizados a ganancia unitaria en DC (0 dB):
        H_pre(z) = (1 - alpha * z^-1) / (1 - alpha)
        H_de(z)  = (1 - alpha) / (1 - alpha * z^-1)
    De este modo H_pre(z) * H_de(z) = 1.
    """
    alpha = float(np.exp(-1.0 / (fs * tau)))

    b_pre = np.array([1.0, -alpha], dtype=np.float64) / (1.0 - alpha)
    a_pre = np.array([1.0, 0.0], dtype=np.float64)

    b_de = np.array([1.0 - alpha, 0.0], dtype=np.float64)
    a_de = np.array([1.0, -alpha], dtype=np.float64)

    return b_pre, a_pre, b_de, a_de, alpha


def graficar_polos_ceros_pre_de(b_pre, a_pre, b_de, a_de, fs, alpha, dir_salida):
    """
    Grafica los diagramas de polos y ceros del pre-énfasis, del de-énfasis
    y de la cascada de ambos en tres paneles lado a lado.
    """
    b_casc = np.convolve(b_pre, b_de)
    a_casc = np.convolve(a_pre, a_de)

    z_pre, p_pre, _, _, _ = analizar_sistema_discreto(b_pre, a_pre, fs=fs)
    z_de, p_de, _, _, _ = analizar_sistema_discreto(b_de, a_de, fs=fs)
    z_casc, p_casc, _, _, _ = analizar_sistema_discreto(b_casc, a_casc, fs=fs)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    dibujar_polos_ceros_ax(
        axes[0], z_pre, p_pre, titulo=rf"Pre-énfasis ($\alpha = {alpha:.3f}$)"
    )
    dibujar_polos_ceros_ax(
        axes[1], z_de, p_de, titulo=rf"De-énfasis ($\alpha = {alpha:.3f}$)"
    )
    dibujar_polos_ceros_ax(
        axes[2], z_casc, p_casc, titulo="Cascada (cancelación polo-cero)"
    )

    fig.tight_layout()
    ruta_salida = os.path.join(dir_salida, "ej3_i6_polos_ceros.png")
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_respuesta_frecuencia_pre_de(
    b_pre, a_pre, b_de, a_de, fs, dir_salida, fmax=None, nombre_archivo=None
):
    """
    Grafica módulo [dB] y fase [grados] del pre-énfasis, del de-énfasis
    y de la cascada superpuestos en la misma escala.
    """
    b_casc = np.convolve(b_pre, b_de)
    a_casc = np.convolve(a_pre, a_de)

    _, _, _, f_hz, H_pre = analizar_sistema_discreto(b_pre, a_pre, fs=fs)
    _, _, _, _, H_de = analizar_sistema_discreto(b_de, a_de, fs=fs)
    _, _, _, _, H_casc = analizar_sistema_discreto(b_casc, a_casc, fs=fs)

    mag_pre = 20.0 * np.log10(np.maximum(np.abs(H_pre), 1e-12))
    mag_de = 20.0 * np.log10(np.maximum(np.abs(H_de), 1e-12))
    mag_casc = 20.0 * np.log10(np.maximum(np.abs(H_casc), 1e-12))

    fase_pre = np.angle(H_pre, deg=True)
    fase_de = np.angle(H_de, deg=True)
    fase_casc = np.angle(H_casc, deg=True)

    f_lim = fs / 2.0 if fmax is None else fmax

    fig, (ax_mag, ax_fase) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

    # Módulo en dB
    ax_mag.plot(f_hz, mag_pre, linewidth=1.8, label=r"Pre-énfasis $|H_{\mathrm{pre}}(f)|$")
    ax_mag.plot(f_hz, mag_de, linewidth=1.8, label=r"De-énfasis $|H_{\mathrm{de}}(f)|$")
    ax_mag.plot(
        f_hz,
        mag_casc,
        "--",
        linewidth=1.6,
        color="tab:green",
        label=r"Cascada $|H_{\mathrm{pre}}(f)\,H_{\mathrm{de}}(f)|$",
    )
    if f_lim > 8000:
        ax_mag.axvspan(0, 8000, color="gray", alpha=0.12, label="Banda de voz (0–8 kHz)")
    ax_mag.set_ylabel("Módulo [dB]")
    ax_mag.set_title("Respuesta en frecuencia: pre-énfasis, de-énfasis y cascada")
    ax_mag.grid(True, linestyle=":", alpha=0.7)
    ax_mag.legend(loc="best", fontsize=8.5)

    # Fase en grados
    ax_fase.plot(f_hz, fase_pre, linewidth=1.8, label=r"Pre-énfasis $\angle H_{\mathrm{pre}}(f)$")
    ax_fase.plot(f_hz, fase_de, linewidth=1.8, label=r"De-énfasis $\angle H_{\mathrm{de}}(f)$")
    ax_fase.plot(
        f_hz,
        fase_casc,
        "--",
        linewidth=1.6,
        color="tab:green",
        label=r"Cascada $\angle H_{\mathrm{casc}}(f)$",
    )
    if f_lim > 8000:
        ax_fase.axvspan(0, 8000, color="gray", alpha=0.12)
    ax_fase.set_xlabel("Frecuencia [Hz]")
    ax_fase.set_ylabel("Fase [grados]")
    ax_fase.set_xlim(0, f_lim)
    ax_fase.grid(True, linestyle=":", alpha=0.7)
    ax_fase.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    archivo = nombre_archivo or "ej3_i6_respuesta_frecuencia.png"
    ruta_salida = os.path.join(dir_salida, archivo)
    fig.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close(fig)


def e3_6(
    snrs_db=(30, 20, 10, 0),
    tau=75e-6,
    fc_fm=12000.0,
    kf_fm=5000.0,
    f_corte=8000,
    semilla=42,
):
    """
    Diseña pre-énfasis y de-énfasis de primer orden, grafica sus diagramas
    de polos/ceros y respuestas en frecuencia, y repite la experiencia del
    inciso 5 incorporándolos según la Figura 4.
    """
    dir_graficos_6 = os.path.join(DIR_EJ3, "graficos", "6")
    os.makedirs(dir_graficos_6, exist_ok=True)

    dir_audios_6 = os.path.join(DIR_EJ3, "audios", "6")
    os.makedirs(dir_audios_6, exist_ok=True)

    ruta_m = os.path.join(DIR_TP3, "ej1", "ejc2.wav")

    # 1. Cargar mensaje original m(t)
    fs_m, m = cargar_mensaje_original(ruta_m)

    # 2. Diseñar pre-énfasis y de-énfasis
    b_pre, a_pre, b_de, a_de, alpha = disenar_pre_de_enfasis(fs=fs_m, tau=tau)

    # 3. Graficar polos y ceros, y respuesta en frecuencia (completa y zoom en banda de voz)
    graficar_polos_ceros_pre_de(b_pre, a_pre, b_de, a_de, fs_m, alpha, dir_graficos_6)
    graficar_respuesta_frecuencia_pre_de(
        b_pre,
        a_pre,
        b_de,
        a_de,
        fs_m,
        dir_graficos_6,
        fmax=fs_m / 2.0,
        nombre_archivo="ej3_i6_respuesta_frecuencia.png",
    )
    graficar_respuesta_frecuencia_pre_de(
        b_pre,
        a_pre,
        b_de,
        a_de,
        fs_m,
        dir_graficos_6,
        fmax=8000,
        nombre_archivo="ej3_i6_respuesta_frecuencia_zoom.png",
    )

    # 4. Figura 4: m(t) -> Pre-énfasis -> Modulador FM
    m_pre = lfilter(b_pre, a_pre, m)

    # Se mantiene |m_pre_mod| <= 1 para respetar la desviación máxima kf en FM
    escala_pre = max(1.0, float(np.max(np.abs(m_pre))))
    m_pre_mod = m_pre / escala_pre

    s_fm_pre = modular_fm(m_pre_mod, fc=fc_fm, kf=kf_fm, fs=fs_m)

    # 5. Sumar ruido, demodular FM (sin y con normalización) y aplicar de-énfasis
    rng = np.random.default_rng(semilla)

    for snr_db in snrs_db:
        etiqueta = f"{snr_db:g}dB"
        s_fm_ruido = sumar_ruido(s_fm_pre, snr_db, rng=rng)

        y_sin_norm = (
            demodular_fm(
                s_fm_ruido,
                fs=fs_m,
                fc=fc_fm,
                kf=kf_fm,
                f_corte=f_corte,
                normalizar_amplitud=False,
            )
            * escala_pre
        )
        y_con_norm = (
            demodular_fm(
                s_fm_ruido,
                fs=fs_m,
                fc=fc_fm,
                kf=kf_fm,
                f_corte=f_corte,
                normalizar_amplitud=True,
            )
            * escala_pre
        )

        m_hat_sin_norm = lfilter(b_de, a_de, y_sin_norm)
        m_hat_con_norm = lfilter(b_de, a_de, y_con_norm)

        guardar_wav(
            os.path.join(dir_audios_6, f"3_6_fm_pre_de_sin_norm_snr{etiqueta}.wav"),
            fs_m,
            m_hat_sin_norm,
            escala=0.9,
        )
        guardar_wav(
            os.path.join(dir_audios_6, f"3_6_fm_pre_de_con_norm_snr{etiqueta}.wav"),
            fs_m,
            m_hat_con_norm,
            escala=0.9,
        )

    print(f"Gráficos del inciso 6 guardados en: {dir_graficos_6}")
    print(f"Audios del inciso 6 guardados en: {dir_audios_6} (alpha = {alpha:.4f})")

def main():

    # fs_wav, u = e3_1()
    # c = e3_2(fs_wav, u)
    # e, m_hat = e3_3(fs_wav, c)

    # intervalo_tramo = (1.515, 1.520)  # intervalo en segundos (5 ms); ajustalo a gusto
    # e3_4(fs_wav, u, c, e, m_hat, intervalo=intervalo_tramo)

    # Inciso 5: ruido en AM y FM (con y sin normalización de amplitud)
    # e3_5(snrs_db=(30,20,10,0))

    # Inciso 6: pre-énfasis y de-énfasis según la Figura 4
    e3_6(snrs_db=(30, 20, 10, 0), tau=75e-6)
if __name__ == "__main__":
    main()