"""
Módulo común de utilidades para la Parte 3 (Modulación FM - TPE3).

Reúne y unifica las funciones ya validadas en:
- tp1/tp1.py (gráficos temporales)
- tp2/ej1/generacion_so.py (cálculo de FFT normalizada centrada en Hz)
- tp2/ejc2/ejc2.py (lectura/escritura WAV, normalización, espectrograma STFT con Hann, AM)
- tp2/ejc3/ejc3.py (filtro pasabajos Butterworth de fase cero y demodulador AM)

Además incorpora las primitivas nuevas de TPE3:
- Modulación FM discreta según Ec. (7) del enunciado.
- Gráficos comparativos multi-panel con escalas compartidas y análisis en el plano z.
"""

import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, freqz, tf2zpk

# Frecuencia de muestreo estándar del TPE3 (salvo Ej. 4 con multiplex.wav a 192 kHz)
FS_DEFAULT = 96000


# -----------------------------------------------------------------------------
# 1. Lectura, normalización y escritura de archivos WAV (de tp2/ejc2/ejc2.py)
# -----------------------------------------------------------------------------
def leer_audio(ruta_archivo):
    """Lee un archivo WAV ignorando metadatos no estándar de Audacity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        fs, data = wavfile.read(ruta_archivo)
    return fs, data


def normalizar(data):
    """Convierte el arreglo a float64 y lo normaliza para que max|m[n]| = 1."""
    m = np.asarray(data, dtype=np.float64)
    max_val = np.max(np.abs(m))
    if max_val == 0:
        return m
    return m / max_val


def guardar_wav(ruta_archivo, fs, senal, escala=0.9, normalizar_previo=False):
    """
    Guarda una señal en formato WAV (float32) evitando saturación/clipping.
    Crea automáticamente el directorio destino si no existe.
    """
    os.makedirs(os.path.dirname(os.path.abspath(ruta_archivo)), exist_ok=True)
    x = np.asarray(senal, dtype=np.float64)
    if normalizar_previo:
        x = normalizar(x)
    # Seguridad contra clipping si alguna muestra supera 1.0 tras escalar
    pico = np.max(np.abs(x))
    if pico > 0 and escala * pico > 0.999:
        y = 0.95 * (x / pico)
    else:
        y = escala * x
    wavfile.write(ruta_archivo, int(fs), y.astype(np.float32))


# -----------------------------------------------------------------------------
# 2. Transformada de Fourier y Espectrograma (de tp2/ej1 y tp2/ejc2)
# -----------------------------------------------------------------------------
def fft_normalizada(senal, fs, n_fft=None):
    """
    Calcula la FFT centrada en 0 Hz normalizando la amplitud por len(senal),
    tal como en tp2/ej1/generacion_so.py (un coseno de amplitud 1 tiene picos
    de altura 0.5 en +f0 y -f0).

    Devuelve:
        frec_hz: eje de frecuencias centrado en Hz (-fs/2 a fs/2)
        modulo: |X(f)| / N_senal
        fft_centrada: espectro complejo centrado
    """
    n_senal = len(senal)
    N = n_senal if n_fft is None else int(n_fft)

    fft_calc = np.fft.fft(senal, n=N)
    fft_centrada = np.fft.fftshift(fft_calc)
    modulo = np.abs(fft_centrada) / n_senal

    frec_hz = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))
    return frec_hz, modulo, fft_centrada


def espectrograma(m, fs, ventana_ms=40, nfft=None, overlap=0.5):
    """
    Espectrograma calculado mediante STFT con ventana de Hann (de tp2/ejc2/ejc2.py).
    Devuelve f [Hz], t [s] y S (densidad espectral de potencia unilateral, shape (len(f), len(t))).
    """
    nperseg = int(round(ventana_ms * 1e-3 * fs))
    if nfft is None:
        nfft = nperseg
    paso = max(1, nperseg - int(round(nperseg * overlap)))

    w = np.hanning(nperseg)
    segmentos = sliding_window_view(m, nperseg)[::paso]
    X = np.fft.fft(segmentos * w, n=nfft, axis=1)
    X = X[:, : nfft // 2 + 1]

    S = np.abs(X) ** 2 / (fs * np.sum(w ** 2))
    S[:, 1:-1] *= 2

    f = np.abs(np.fft.fftfreq(nfft, d=1.0 / fs)[: nfft // 2 + 1])
    t = (np.arange(len(segmentos)) * paso + nperseg / 2.0) / fs
    return f, t, S.T


def espectrograma_db(m, fs, ventana_ms=40, nfft=None, overlap=0.5):
    """Devuelve f [Hz], t [s] y S_db = 10*log10(S + 1e-12) [dB]."""
    f, t, S = espectrograma(m, fs, ventana_ms=ventana_ms, nfft=nfft, overlap=overlap)
    S_db = 10.0 * np.log10(S + 1e-12)
    return f, t, S_db


def dibujar_espectrograma_ax(
    ax,
    f,
    t,
    S_db,
    titulo="",
    fmin=0,
    fmax=8000,
    t_min=None,
    t_max=None,
    vmin=None,
    vmax=None,
    shading="gouraud",
):
    """
    Dibuja un espectrograma sobre un eje Matplotlib existente recortando la banda
    visible para acelerar el renderizado y permitiendo compartir vmin/vmax entre paneles.
    """
    if vmax is None:
        vmax = float(np.max(S_db))
    if vmin is None:
        vmin = vmax - 80.0

    # Recorte en frecuencia con un pequeño margen para no truncar el borde superior
    df = f[1] - f[0] if len(f) > 1 else 0.0
    mask_f = (f >= max(0.0, fmin - df)) & (f <= fmax + df)
    f_sub = f[mask_f]
    S_sub = S_db[mask_f, :]

    pcm = ax.pcolormesh(t, f_sub, S_sub, shading=shading, vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_xlim(t_min, t_max)
    ax.set_ylim(fmin, fmax)
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Frecuencia [Hz]")
    if titulo:
        ax.set_title(titulo, fontsize=10)
    return pcm


def graficar_espectrograma(
    f,
    t,
    S,
    titulo,
    ruta_archivo,
    fmin=0,
    fmax=8000,
    t_min=None,
    t_max=None,
    rango_db=80.0,
):
    """Versión individual compatible con tp2/ejc2/ejc2.py."""
    S_db = 10.0 * np.log10(S + 1e-12)
    vmax = float(S_db.max())
    vmin = vmax - rango_db

    fig, ax = plt.subplots(figsize=(9, 4))
    pcm = dibujar_espectrograma_ax(
        ax, f, t, S_db, titulo=titulo, fmin=fmin, fmax=fmax,
        t_min=t_min, t_max=t_max, vmin=vmin, vmax=vmax
    )
    fig.colorbar(pcm, ax=ax, label="Potencia [dB]")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(ruta_archivo)), exist_ok=True)
    fig.savefig(ruta_archivo, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3. Modulación / Demodulación AM y Filtros (de tp2/ejc3/ejc3.py)
# -----------------------------------------------------------------------------
def modular_am(m, fc, mu, fs=FS_DEFAULT):
    """Modulación AM con portadora: s(t) = [1 + mu * m(t)] * cos(2*pi*fc*t)."""
    t = np.arange(len(m)) / fs
    return (1.0 + mu * m) * np.cos(2.0 * np.pi * fc * t)


def filtro_pasabajos(v, fs=FS_DEFAULT, f_corte=8000, orden=8):
    """
    Filtro pasabajos Butterworth aplicado hacia adelante y hacia atrás (sosfiltfilt):
    fase cero para mantener alineación temporal exacta con la entrada.
    """
    sos = butter(orden, f_corte, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, v)


def demodular_am(s, fc, mu, fs=FS_DEFAULT, f_corte=8000):
    """Demodulador coherente AM del TPE2 (multiplicación por portadora local + pasabajos)."""
    t = np.arange(len(s)) / fs
    v = s * np.cos(2.0 * np.pi * fc * t)
    y = filtro_pasabajos(v, fs=fs, f_corte=f_corte)
    y = y - np.mean(y)
    return (2.0 / mu) * y


# -----------------------------------------------------------------------------
# 4. Modulación FM y Sistemas en Tiempo Discreto (Nuevas para TPE3)
# -----------------------------------------------------------------------------
def modular_fm(m, fc, kf, fs=FS_DEFAULT):
    """
    Modulación FM en tiempo discreto según la Ecuación (7) del enunciado:
        s[n] = cos( 2*pi*fc*(n/fs) + (2*pi*kf/fs) * sum_{k=0}^{n} m[k] )
    Nota: cuando max|m| = 1, la desviación máxima de frecuencia es delta_f = kf.
    """
    m_arr = np.asarray(m, dtype=np.float64)
    n = np.arange(len(m_arr), dtype=np.float64)
    theta = 2.0 * np.pi * fc * (n / fs) + (2.0 * np.pi * kf / fs) * np.cumsum(m_arr)
    return np.cos(theta)


def analizar_sistema_discreto(b, a, fs=FS_DEFAULT, worN=8192):
    """
    Obtiene ceros, polos, ganancia y respuesta en frecuencia H(e^{j 2*pi*f/fs})
    con el eje de frecuencias expresado directamente en Hz.
    """
    ceros, polos, k = tf2zpk(b, a)
    f_hz, H = freqz(b, a, worN=worN, fs=fs)
    return ceros, polos, k, f_hz, H


def dibujar_polos_ceros_ax(ax, ceros, polos, titulo="Diagrama de polos y ceros"):
    """Dibuja el plano z con el círculo unitario, ceros ('o') y polos ('x')."""
    ang = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(np.cos(ang), np.sin(ang), "k--", linewidth=1.0, alpha=0.6, label="Círculo unitario")
    ax.axhline(0.0, color="gray", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="gray", linewidth=0.8, alpha=0.6)

    if len(ceros) > 0:
        ax.plot(
            np.real(ceros), np.imag(ceros),
            "o", markersize=8, markerfacecolor="none", markeredgecolor="tab:blue",
            markeredgewidth=1.8, label="Ceros"
        )
    if len(polos) > 0:
        ax.plot(
            np.real(polos), np.imag(polos),
            "x", markersize=8, color="tab:red",
            markeredgewidth=1.8, label="Polos"
        )

    lim = max(1.25, 1.15 * max(
        np.max(np.abs(ceros)) if len(ceros) else 1.0,
        np.max(np.abs(polos)) if len(polos) else 1.0,
    ))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.set_xlabel("Parte Real")
    ax.set_ylabel("Parte Imaginaria")
    ax.set_title(titulo, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
