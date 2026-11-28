"""
Señales y Sistemas - TPE3: Modulación FM
Ejercicio 3: Demodulación, efecto del ruido, pre-énfasis y de-énfasis
    3.1 Derivador discreto por polos y ceros H(z) = fs*(1 - z^-1), comparación con ideal y u(t).
    3.2 Elevación al cuadrado c(t) = u^2(t) en tiempo y espectrograma.
    3.3 Filtrado pasabajos e(t), raíz del doble, quita de continua y escalado -> m_hat(t).
    3.4 Gráfico apilado de u(t), c(t), e(t) y m_hat(t) en un tramo de 3 ms (estilo Figura 2).
    3.5 Comparación con ruido (AM vs FM sin normalizar vs FM normalizada) para varios SNR.
    3.6 Diseño de pre-énfasis y de-énfasis (1 cero / 1 polo inversos) y repetición con ruido.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

DIR_EJ3 = os.path.dirname(os.path.abspath(__file__))
DIR_TP3 = os.path.dirname(DIR_EJ3)
for carpeta in (DIR_TP3, os.path.join(DIR_TP3, "e1-ia")):
    if os.path.isfile(os.path.join(carpeta, "utils_tp3.py")):
        sys.path.insert(0, carpeta)
        break

from utils_tp3 import (
    leer_audio,
    normalizar,
    guardar_wav,
    espectrograma_db,
    dibujar_espectrograma_ax,
    modular_am,
    demodular_am,
    modular_fm,
    filtro_pasabajos,
    analizar_sistema_discreto,
    dibujar_polos_ceros_ax,
)

DIR_IMG = os.path.join(DIR_EJ3, "img")
DIR_AUDIOS = os.path.join(DIR_EJ3, "audios")

FC_FM = 12000.0
KF_FM = 5000.0
FC_AM = 8000.0
MU_AM = 0.8
F_CORTE_LP = 8000.0


# -----------------------------------------------------------------------------
# Bloques básicos reutilizables del receptor FM y métricas
# -----------------------------------------------------------------------------
def aplicar_derivador(s, fs):
    """Aplica el derivador discreto u[n] = fs * (s[n] - s[n-1])."""
    b_der = np.array([fs, -fs], dtype=np.float64)
    a_der = np.array([1.0], dtype=np.float64)
    u = lfilter(b_der, a_der, s)
    u[0] = u[1]  # Evita el salto transitorio de la muestra inicial n=0 (s[-1]=0)
    return u, b_der, a_der


def detector_envolvente(x, fs, f_corte=F_CORTE_LP):
    """Eleva al cuadrado, filtra pasabajos y devuelve e(t) y sqrt(2*e(t))."""
    c = x ** 2
    e = filtro_pasabajos(c, fs=fs, f_corte=f_corte)
    envolvente = np.sqrt(2.0 * np.maximum(e, 0.0))
    return c, e, envolvente


def demodular_fm(s, fs, kf=KF_FM, normalizar_amplitud=False):
    """
    Demodulador FM completo:
    - Sin normalizar (Figura 2): q(t) = y1(t)
    - Con normalización de amplitud (Figura 3): q(t) = y1(t) / y2(t)
    """
    u, _, _ = aplicar_derivador(s, fs)
    c, e, y1 = detector_envolvente(u, fs)

    if normalizar_amplitud:
        _, _, y2 = detector_envolvente(s, fs)
        q = y1 / np.maximum(y2, 1e-3)
    else:
        q = y1

    m_hat = (q - np.mean(q)) / (2.0 * np.pi * kf)
    return m_hat, u, c, e


def sumar_ruido_snr(senal, snr_db, rng):
    """Suma ruido gaussiano blanco ajustado a la potencia media de 'senal'."""
    pot_senal = np.mean(senal ** 2)
    pot_ruido = pot_senal / (10.0 ** (snr_db / 10.0))
    ruido = rng.normal(0.0, np.sqrt(pot_ruido), size=len(senal))
    return senal + ruido


def medir_snr_salida(m_ref, m_est, fs):
    """Mide la relación señal a error [dB] sobre el tramo de habla [0.9, 7.4] s."""
    sl = slice(int(0.9 * fs), int(7.4 * fs))
    r = m_ref[sl]
    y = m_est[sl]
    ganancia = np.dot(r, y) / np.dot(r, r)
    error = y - ganancia * r
    return 10.0 * np.log10(np.mean((ganancia * r) ** 2) / np.mean(error ** 2))


def guardar_espectrograma_indiv(f, t, S_db, titulo, ruta, fmax, duracion, vmin=None, vmax=None):
    """Guarda un espectrograma individual creando su carpeta si no existe."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    pcm = dibujar_espectrograma_ax(
        ax, f, t, S_db, titulo=titulo,
        fmin=0.0, fmax=fmax, t_min=0.0, t_max=duracion, vmin=vmin, vmax=vmax,
    )
    fig.colorbar(pcm, ax=ax, label="Potencia [dB]")
    fig.tight_layout()
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Incisos 3.1 a 3.4: Demodulación paso a paso sin ruido
# -----------------------------------------------------------------------------
def incisos_3_1_a_3_4(m, s_fm, fs):
    duracion = len(m) / fs
    m_hat, u, c, e = demodular_fm(s_fm, fs, kf=KF_FM, normalizar_amplitud=False)
    _, b_der, a_der = aplicar_derivador(s_fm[:2], fs)

    # --- 3.1: Polos y ceros, respuesta en frecuencia vs ideal, y espectrograma de u(t) ---
    carp_1 = os.path.join(DIR_IMG, "1")
    os.makedirs(carp_1, exist_ok=True)
    ceros, polos, _, f_hz, H = analizar_sistema_discreto(b_der, a_der, fs=fs)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    dibujar_polos_ceros_ax(ax, ceros, polos, titulo=r"Derivador $H(z) = f_s(1 - z^{-1})$")
    fig.tight_layout()
    fig.savefig(os.path.join(carp_1, "3_1_polos_ceros_derivador.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.plot(f_hz, np.abs(H), color="tab:blue", linewidth=1.6, label=r"Discreto $|H(e^{j2\pi f/f_s})|$")
    ax.plot(f_hz, 2.0 * np.pi * f_hz, color="tab:red", linestyle="--", linewidth=1.4, label=r"Ideal $|H_{\mathrm{id}}(f)| = 2\pi f$")
    ax.axvspan(7000.0, 17000.0, color="tab:green", alpha=0.15, label="Banda voz FM (7–17 kHz)")
    ax.set_xlim(0.0, fs / 2.0)
    ax.set_xlabel("Frecuencia [Hz]")
    ax.set_ylabel("Magnitud $|H(f)|$")
    ax.set_title("Respuesta en frecuencia del derivador", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(carp_1, "3_1_respuesta_derivador.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    f_u, t_u, S_u = espectrograma_db(u, fs, ventana_ms=40.0)
    guardar_espectrograma_indiv(
        f_u, t_u, S_u,
        titulo=r"Espectrograma de $u(t)$ (salida del derivador)",
        ruta=os.path.join(carp_1, "3_1_espectrograma_u.png"),
        fmax=25000.0, duracion=duracion,
    )
    print(f"[3.1] Gráficos del derivador guardados en: {carp_1}")

    # --- 3.2: Señal al cuadrado c(t) en tiempo y espectrograma ---
    carp_2 = os.path.join(DIR_IMG, "2")
    os.makedirs(carp_2, exist_ok=True)
    t_vec = np.arange(len(c)) / fs

    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.plot(t_vec, c, color="tab:purple", linewidth=0.5)
    ax.set_xlim(0.0, duracion)
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Amplitud $c(t) = u^2(t)$")
    ax.set_title("Señal elevada al cuadrado $c(t)$", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(carp_2, "3_2_tiempo_c.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    f_c, t_c, S_c = espectrograma_db(c, fs, ventana_ms=40.0)
    guardar_espectrograma_indiv(
        f_c, t_c, S_c,
        titulo=r"Espectrograma de $c(t) = u^2(t)$",
        ruta=os.path.join(carp_2, "3_2_espectrograma_c.png"),
        fmax=fs / 2.0, duracion=duracion,
    )
    print(f"[3.2] Gráficos de c(t) guardados en: {carp_2}")

    # --- 3.3: Comparación de m_hat(t) con m(t) y guardado WAV ---
    carp_3 = os.path.join(DIR_IMG, "3")
    os.makedirs(carp_3, exist_ok=True)
    guardar_wav(os.path.join(DIR_AUDIOS, "3_3_m_original.wav"), fs, m, escala=0.9)
    guardar_wav(os.path.join(DIR_AUDIOS, "3_3_m_hat_fm.wav"), fs, m_hat, escala=0.9, normalizar_previo=True)

    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ax.plot(t_vec, m, color="tab:blue", linewidth=1.3, label=r"$m(t)$ original")
    ax.plot(t_vec, m_hat, color="tab:orange", linestyle="--", linewidth=1.2, label=r"$\hat{m}(t)$ recuperada")
    ax.set_xlim(1.490, 1.515)  # Tramo de 25 ms con voz clara
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Amplitud")
    ax.set_title(r"Comparación temporal entre $m(t)$ y $\hat{m}(t)$", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(carp_3, "3_3_comparacion_tiempo.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    f_m, t_m, S_m = espectrograma_db(m, fs, ventana_ms=40.0)
    f_mh, t_mh, S_mh = espectrograma_db(m_hat, fs, ventana_ms=40.0)
    vmax_3 = max(float(np.max(S_m)), float(np.max(S_mh)))
    vmin_3 = vmax_3 - 80.0

    guardar_espectrograma_indiv(
        f_m, t_m, S_m, titulo=r"Espectrograma de $m(t)$ original",
        ruta=os.path.join(carp_3, "3_3_espectrograma_m_original.png"),
        fmax=8000.0, duracion=duracion, vmin=vmin_3, vmax=vmax_3,
    )
    guardar_espectrograma_indiv(
        f_mh, t_mh, S_mh, titulo=r"Espectrograma de $\hat{m}(t)$ recuperada",
        ruta=os.path.join(carp_3, "3_3_espectrograma_m_hat.png"),
        fmax=8000.0, duracion=duracion, vmin=vmin_3, vmax=vmax_3,
    )
    snr_limpio = medir_snr_salida(m, m_hat, fs)
    print(f"[3.3] Señal recuperada (SNR sin ruido = {snr_limpio:.1f} dB). Archivos en: {carp_3}")

    # --- 3.4: Tramo corto de 3 ms con u(t), c(t), e(t) y m_hat(t) apilados ---
    carp_4 = os.path.join(DIR_IMG, "4")
    os.makedirs(carp_4, exist_ok=True)
    t_ini, t_fin = 1.4995, 1.5025
    mask_t = (t_vec >= t_ini) & (t_vec <= t_fin)
    t_ms = (t_vec[mask_t] - t_ini) * 1e3  # Eje en milisegundos desde el inicio del recorte

    fig, ejes = plt.subplots(4, 1, figsize=(7.5, 5.8), sharex=True)
    etapas = [
        (u[mask_t], r"$u(t)$", "Salida del derivador $u(t)$", "tab:blue"),
        (c[mask_t], r"$c(t)$", "Señal elevada al cuadrado $c(t) = u^2(t)$", "tab:purple"),
        (e[mask_t], r"$e(t)$", "Salida del filtro pasabajos $e(t)$", "tab:green"),
        (m_hat[mask_t], r"$\hat{m}(t)$", r"Mensaje recuperado $\hat{m}(t)$", "tab:orange"),
    ]
    for idx, (senal_tramo, ylabel, subtitulo, color) in enumerate(etapas):
        ejes[idx].plot(t_ms, senal_tramo, color=color, linewidth=1.2)
        if idx == 3:
            ejes[idx].plot(t_ms, m[mask_t], color="k", linestyle=":", linewidth=1.1, label=r"$m(t)$ original")
            ejes[idx].legend(loc="lower right", fontsize=8)
        ejes[idx].set_ylabel(ylabel)
        ejes[idx].set_title(subtitulo, fontsize=9.5)
        ejes[idx].grid(True, linestyle=":", alpha=0.7)

    ejes[-1].set_xlim(0.0, (t_fin - t_ini) * 1e3)
    ejes[-1].set_xlabel("Tiempo en el recorte [ms] (desde $t = 1{,}4995\\,$s)")
    fig.tight_layout()
    fig.savefig(os.path.join(carp_4, "3_4_etapas_demodulador.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[3.4] Figura apilada de 3 ms guardada en: {carp_4}")


# -----------------------------------------------------------------------------
# Incisos 3.5 y 3.6: Efecto del ruido, normalización, pre-énfasis y de-énfasis
# -----------------------------------------------------------------------------
def disenar_pre_y_de_enfasis(fs, tau=50e-6):
    """
    Diseña filtros causales inversos de 1 cero / 1 polo con ganancia unitaria en continua:
        H_pre(z) = (1 - a z^-1) / (1 - a)      [cero en z = a, polo en z = 0]
        H_de(z)  = (1 - a) / (1 - a z^-1)      [cero en z = 0, polo en z = a]
    donde a = exp(-1 / (fs * tau)) (~0.812 para tau = 50 us, f_corte ~ 3,18 kHz).
    """
    a_polo = float(np.exp(-1.0 / (fs * tau)))
    b_pre = np.array([1.0 / (1.0 - a_polo), -a_polo / (1.0 - a_polo)])
    a_pre = np.array([1.0])

    b_de = np.array([1.0 - a_polo])
    a_de = np.array([1.0, -a_polo])
    return a_polo, b_pre, a_pre, b_de, a_de


def incisos_3_5_y_3_6(m, s_fm, s_am, fs):
    duracion = len(m) / fs
    carp_5 = os.path.join(DIR_IMG, "5")
    carp_6 = os.path.join(DIR_IMG, "6")
    carp_wav_ruido = os.path.join(DIR_AUDIOS, "ruido")
    os.makedirs(carp_5, exist_ok=True)
    os.makedirs(carp_6, exist_ok=True)

    # --- Diseño y gráficos de pre-énfasis, de-énfasis y su cascada (3.6) ---
    a_val, b_pre, a_pre, b_de, a_de = disenar_pre_y_de_enfasis(fs, tau=50e-6)
    b_casc = np.convolve(b_pre, b_de)
    a_casc = np.convolve(a_pre, a_de)

    sistemas = [
        (b_pre, a_pre, rf"Pre-énfasis ($z_0 = {a_val:.3f}$)", "preenfasis"),
        (b_de, a_de, rf"De-énfasis ($p_0 = {a_val:.3f}$)", "deenfasis"),
        (b_casc, a_casc, "Cascada Pre-énfasis + De-énfasis", "cascada"),
    ]

    for b_sis, a_sis, titulo_sis, sufijo in sistemas:
        ceros, polos, _, f_hz, H = analizar_sistema_discreto(b_sis, a_sis, fs=fs)

        fig, ax = plt.subplots(figsize=(4.2, 3.9))
        dibujar_polos_ceros_ax(ax, ceros, polos, titulo=f"Polos y ceros — {titulo_sis}")
        fig.tight_layout()
        fig.savefig(os.path.join(carp_6, f"3_6_pz_{sufijo}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        mag_db = 20.0 * np.log10(np.abs(H) + 1e-12)
        ax.plot(f_hz, mag_db, color="tab:blue", linewidth=1.6)
        ax.set_xlim(0.0, fs / 2.0)
        ax.set_ylim(-22.0, 22.0)
        ax.set_xlabel("Frecuencia [Hz]")
        ax.set_ylabel("Magnitud $|H(f)|$ [dB]")
        ax.set_title(f"Respuesta en frecuencia — {titulo_sis}", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.7)
        fig.tight_layout()
        fig.savefig(os.path.join(carp_6, f"3_6_resp_{sufijo}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Señal FM modulada con mensaje pre-enfatizado (Figura 4)
    m_pre = lfilter(b_pre, a_pre, m)
    s_fm_pre = modular_fm(m_pre, fc=FC_FM, kf=KF_FM, fs=fs)

    # --- Barrido de relaciones señal a ruido para 3.5 y 3.6 ---
    niveles_snr = [30, 22, 16]
    snr_grafico = 22  # Nivel intermedio representativo para comparar espectrogramas

    print("\n" + "=" * 76)
    print("COMPARACIÓN DE SNR DE SALIDA [dB] FRENTE AL RUIDO (INCISOS 3.5 Y 3.6)")
    print("=" * 76)
    print(f"{'SNR entrada':<13} | {'AM (TPE2)':<12} | {'FM s/norm':<12} | {'FM c/norm':<12} | {'FM c/norm + énfasis':<19}")
    print("-" * 76)

    for snr_in in niveles_snr:
        rng = np.random.default_rng(42)
        r_am = sumar_ruido_snr(s_am, snr_in, rng)

        rng = np.random.default_rng(42)
        r_fm = sumar_ruido_snr(s_fm, snr_in, rng)

        rng = np.random.default_rng(42)
        r_fm_pre = sumar_ruido_snr(s_fm_pre, snr_in, rng)

        # Demodulaciones
        hat_am = demodular_am(r_am, fc=FC_AM, mu=MU_AM, fs=fs, f_corte=F_CORTE_LP)
        hat_fm_sin, _, _, _ = demodular_fm(r_fm, fs, kf=KF_FM, normalizar_amplitud=False)
        hat_fm_con, _, _, _ = demodular_fm(r_fm, fs, kf=KF_FM, normalizar_amplitud=True)
        hat_fm_pre_raw, _, _, _ = demodular_fm(r_fm_pre, fs, kf=KF_FM, normalizar_amplitud=True)
        hat_fm_enfasis = lfilter(b_de, a_de, hat_fm_pre_raw)

        # Alinear la ganancia de la componente de voz a m(t) para comparar a igual volumen
        sl_voz = slice(int(0.9 * fs), int(7.4 * fs))
        def alinear_a_voz(y_est):
            g = np.dot(m[sl_voz], y_est[sl_voz]) / np.dot(m[sl_voz], m[sl_voz])
            return y_est / g if g > 0 else y_est

        hat_am = alinear_a_voz(hat_am)
        hat_fm_sin = alinear_a_voz(hat_fm_sin)
        hat_fm_con = alinear_a_voz(hat_fm_con)
        hat_fm_enfasis = alinear_a_voz(hat_fm_enfasis)

        # Guardar todos los WAVs con igual escala de voz (0.5) limitando picos extremos a [-0.98, 0.98]
        pref = f"snr{snr_in}dB"
        for nombre_w, sig_w in [
            (f"{pref}_am.wav", hat_am),
            (f"{pref}_fm_sin_norm.wav", hat_fm_sin),
            (f"{pref}_fm_con_norm.wav", hat_fm_con),
            (f"{pref}_fm_con_enfasis.wav", hat_fm_enfasis),
        ]:
            guardar_wav(os.path.join(carp_wav_ruido, nombre_w), fs, np.clip(0.55 * sig_w, -0.98, 0.98), escala=1.0)

        # Métricas cuantitativas
        s_am_out = medir_snr_salida(m, hat_am, fs)
        s_fms_out = medir_snr_salida(m, hat_fm_sin, fs)
        s_fmc_out = medir_snr_salida(m, hat_fm_con, fs)
        s_fme_out = medir_snr_salida(m, hat_fm_enfasis, fs)
        print(f"{snr_in:>6d} dB     | {s_am_out:>8.1f} dB  | {s_fms_out:>8.1f} dB  | {s_fmc_out:>8.1f} dB  | {s_fme_out:>12.1f} dB")

        # Guardar espectrogramas individuales en la misma escala absoluta (referida a m(t))
        if snr_in == snr_grafico:
            _, _, S_ref = espectrograma_db(m, fs, ventana_ms=40.0)
            vmax_r = float(np.max(S_ref))
            vmin_r = vmax_r - 80.0

            señales_plot = [
                (hat_am, rf"AM con ruido ($\mathrm{{SNR}}={snr_in}\,$dB)", os.path.join(carp_5, "3_5_espectrograma_am.png")),
                (hat_fm_sin, rf"FM sin normalizar ($\mathrm{{SNR}}={snr_in}\,$dB)", os.path.join(carp_5, "3_5_espectrograma_fm_sin_norm.png")),
                (hat_fm_con, rf"FM normalizada ($\mathrm{{SNR}}={snr_in}\,$dB)", os.path.join(carp_5, "3_5_espectrograma_fm_con_norm.png")),
                (hat_fm_enfasis, rf"FM normalizada + énfasis ($\mathrm{{SNR}}={snr_in}\,$dB)", os.path.join(carp_6, "3_6_espectrograma_fm_con_enfasis.png")),
            ]
            for sig, tit, ruta_p in señales_plot:
                f_r, t_r, S_r = espectrograma_db(sig, fs, ventana_ms=40.0)
                guardar_espectrograma_indiv(
                    f_r, t_r, S_r, titulo=tit, ruta=ruta_p,
                    fmax=8000.0, duracion=duracion, vmin=vmin_r, vmax=vmax_r,
                )

    print("=" * 76)
    print(f"[3.5 / 3.6] Audios con ruido en: {carp_wav_ruido}")
    print(f"[3.5 / 3.6] Espectrogramas y sistemas guardados en: {carp_5} y {carp_6}")


def main():
    # Cargar la voz original y la voz FM desde tp3/Ej3/
    fs, raw_m = leer_audio(os.path.join(DIR_EJ3, "ejc2.wav"))
    m = normalizar(raw_m)

    _, raw_fm = leer_audio(os.path.join(DIR_EJ3, "voz_fm_fc12kHz_kf5kHz.wav"))
    s_fm = normalizar(raw_fm)  # Restaura amplitud unitaria exacta de la portadora FM

    # Señal AM del TPE2 (fc = 8 kHz, mu = 0.8) a partir del mismo mensaje m(t)
    s_am = modular_am(m, fc=FC_AM, mu=MU_AM, fs=fs)

    incisos_3_1_a_3_4(m, s_fm, fs)
    incisos_3_5_y_3_6(m, s_fm, s_am, fs)
    print("\nEjercicio 3 completado exitosamente.")


if __name__ == "__main__":
    main()
