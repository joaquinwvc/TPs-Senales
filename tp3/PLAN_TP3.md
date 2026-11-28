# Guía de Trabajo y Reutilización de Código — Parte 3: Modulación FM (TPE3)

Este documento organiza el plan de trabajo, los códigos a reutilizar de las Partes 1 y 2, los pasos técnicos inciso por inciso y las recomendaciones de diseño gráfico para resolver [enunciado Parte3.pdf](./enunciado%20Parte3.pdf) en equipo y mantener el informe final dentro del límite reglamentario de páginas.

---

## 1. Reglas Críticas y Restricciones de Entrega

> [!CAUTION]
> El incumplimiento de cualquiera de los puntos de la Sección 3 del enunciado es **motivo directo de desaprobación**.

- **Frecuencia de muestreo**: $f_s = 96\text{ kHz}$ en **todo** el trabajo (Ejercicios 1, 2 y 3), salvo en el Ejercicio 4 donde [multiplex.wav](./multiplex.wav) ya viene muestreado a $f_s = 192\text{ kHz}$. Si graban algún audio extra con Audacity, configurar el proyecto en $96\text{ kHz}$ *antes* de grabar (prohibido remuestrear).
- **Eje de frecuencias**: **Todos** los espectros (FFT, respuestas en frecuencia $|H(f)|$ y espectrogramas) deben tener su eje en **Hz** (nunca en rad/s ni en frecuencia normalizada $\omega$).
- **Informe unificado ($\le 40$ páginas totales)**: Un único PDF con TPE1 + TPE2 + TPE3, carátula de 1 sola página (nombres, padrones, nro. de grupo), introducción, conclusión y **declaración explícita de si se usó IA y para qué**. **No incluir código** en el PDF ni entregar notebooks.
- **Archivos en el `.zip` final**: Informe PDF + código fuente `.py` ejecutable con todos los archivos que lee + **todos los archivos `.wav` grabados y generados**.

---

## 2. Estrategia para Entrar en $\le 9$ Hojas (Presupuesto de Páginas)

En [resolucion Parte2.pdf](../tp2/resolucion%20Parte2.pdf) se usaron 24 hojas porque casi cada gráfico se exportó como figura individual grande apilada verticalmente (2 por página). Para que el **TPE3 entre cómodamente en $7{,}5\text{ a }8{,}5$ hojas** (dejando margen para introducción/conclusión/saltos de página en LaTeX) y a la vez cumplir la consigna de *"comparar señales superpuestas o una al lado de la otra, con la misma escala"*, **generaremos figuras compuestas multi-panel** (`plt.subplots` apaisados con `sharex`/`sharey`, una sola `colorbar` por fila y `bbox_inches="tight"`):

| Sección | Figuras compuestas recomendadas | Espacio estimado |
| :--- | :--- | :---: |
| **Ejercicio 1** | **Fig. 1.1** ($1\times 2$): FM+$m(t)$ vs. AM de TPE1 $\cdot$ **Fig. 1.2a** ($2\times 3$): Serie 1 (3 FFT arriba + 3 espectrogramas abajo) $\cdot$ **Fig. 1.2b** ($2\times 3$): Serie 2 (3 FFT + 3 espectrogramas) $\cdot$ **Fig. 1.3** ($1\times 3$): Espectrogramas voz FM ($1\text{ kHz}$), FM ($5\text{ kHz}$) y AM (TPE2) | **$\approx 2{,}2$ hojas** |
| **Ejercicio 2** | **Fig. 2.1** ($1\times 2$): FFT en dB de las 2 voces FM marcando ancho estimado vs. regla de Carson + 1 cuadro resumen (FM $1\text{ kHz}$, FM $5\text{ kHz}$, AM TPE2) | **$\approx 0{,}9$ hojas** |
| **Ejercicio 3** | **Fig. 3.1** ($1\times 3$): Polos/ceros, $|H(f)|$ vs. ideal y espectrograma de $u(t)$ $\cdot$ **Fig. 3.2** ($1\times 2$): $c(t)$ tiempo y espectrograma $\cdot$ **Fig. 3.3** ($1\times 2$): $m$ vs. $\hat{m}$ ($50\text{ ms}$) y espectrograma $\cdot$ **Fig. 3.4** ($4\times 1$ compacto): $u, c, e, \hat{m}$ $\cdot$ **Fig. 3.5** ($1\times 3$): Ruido en AM vs. FM sin/con norm. + tabla por SNR $\cdot$ **Fig. 3.6a** ($1\times 3$): Pre/de-énfasis y cascada $\cdot$ **Fig. 3.6b** ($1\times 2$): Demodulación con ruido sin vs. con énfasis | **$\approx 3{,}8$ hojas** |
| **Ejercicio 4** | **Fig. 4.1** ($1\times 2$): Espectro rotulado y espectrograma de `multiplex.wav` + identificación de las 4 bandas | **$\approx 1{,}0$ hoja** |
| **Total TPE3** | **11 figuras compuestas** (en lugar de ~32 figuras sueltas) + respuestas concisas | **$\approx 7{,}9$ hojas** |

> [!TIP]
> Usar alturas moderadas en Matplotlib (`figsize=(11, 3.2)` para filas $1\times 2$ o $1\times 3$, y `figsize=(11, 4.6)` para grillas $2\times 3$) con `dpi=300` e insertarlas en LaTeX con `\includegraphics[width=\textwidth]{...}` mantiene las tipografías nítidas y evita desperdiciar media página por gráfico.

---

## 3. Estructura de Carpetas Recomendada (Ideal para Dividir en Git)

Crear un módulo común `tp3/utils_tp3.py` evita copiar y pegar las mismas 100 líneas en cada ejercicio (como pasó en `tp2`) y permite que cada integrante trabaje en su carpeta `ejX/` sin conflictos de *merge*:

```text
tp3/
├── enunciado Parte3.pdf
├── PLAN_TP3.md                  <-- Esta guía
├── multiplex.wav                <-- Audio entregado para Ej. 4 (fs = 192 kHz)
├── ejc2.wav                     <-- Copiar desde ../tp2/ejc2/ejc2.wav para que tp3 sea autoejecutable
├── utils_tp3.py                 <-- Funciones reutilizadas de TP1/TP2 + primitivas FM
├── ej1/
│   ├── ej1.py
│   ├── audios/                  <-- 6 WAVs de Tabla 1 + 2 WAVs de voz FM
│   └── img/
├── ej2/
│   ├── ej2.py
│   └── img/
├── ej3/
│   ├── ej3.py
│   ├── audios/                  <-- m_hat sin ruido + audios con ruido (AM, FM s/norm, FM c/norm, FM c/énfasis)
│   └── img/
└── ej4/
    ├── ej4.py
    └── img/
```

---

## 4. Catálogo de Códigos a Reutilizar (TP1 y TP2 $\rightarrow$ `utils_tp3.py`)

```mermaid
flowchart LR
    A["tp1/tp1.py"] --> U["tp3/utils_tp3.py"]
    B["tp2/ej1/generacion_so.py"] --> U
    C["tp2/ejc2/ejc2.py"] --> U
    D["tp2/ejc3/ejc3.py"] --> U
    U --> E1["ej1/ej1.py"]
    U --> E2["ej2/ej2.py"]
    U --> E3["ej3/ej3.py"]
    U --> E4["ej4/ej4.py"]
```

### 4.1. Funciones que ya tenemos listas y de dónde sacarlas

| Función a incluir en `utils_tp3.py` | Archivo origen y líneas | Qué hace y qué ajuste menor conviene hacerle |
| :--- | :--- | :--- |
| `leer_audio(ruta_archivo)` | [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L16-L30) | Lee `.wav` ignorando `WavFileWarning` de Audacity. Reutilizar tal cual. |
| `normalizar(data)` | [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L51-L53) | Convierte a `float64` y divide por `np.max(np.abs(m))` para garantizar $\|m(t)\| \le 1$. Reutilizar tal cual (clave incluso para `multiplex.wav` que viene en `int16`). |
| `guardar_wav(ruta, fs, x)` | [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L204-L207) y [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L183-L184) | Escribe en `float32` escalando por `0.9 / max\|x\|` (o `0.9 * x` si ya está acotada a $[-1,1]$) creando la carpeta con `os.makedirs`. |
| `fft_normalizada(senal, fs, n_fft=None)` | [tp2/ej1/generacion_so.py](../tp2/ej1/generacion_so.py#L4-L23) y [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L86-L100) | Unificar ambas: que **no** renormalice internamente `senal` (así conserva amplitudes reales de cosenos como $0{,}5$), divida el módulo por `len(senal)` y devuelva `(frec_centrada, modulo_centrado)` en **Hz**. |
| `espectrograma(m, fs, ventana_ms, nfft=None, overlap=0.5)` | [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L127-L143) | STFT rápida con `sliding_window_view` y ventana de Hann. **Reutilizar sin cambios**: es rapidísima incluso a $96\text{ kHz}$ y $192\text{ kHz}$. |
| `graficar_espectrograma(...)` | [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L146-L163) | Agregar parámetros opcionales `ax=None`, `vmin=None`, `vmax=None` para poder dibujar varios espectrogramas en subplots con **exactamente la misma escala de dB**. |
| `modular_am(m, fc, mu, fs)` | [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L53-L55) | Genera $(1 + \mu\, m(t))\cos(2\pi f_c t)$. Se usa en Ej. 1.3, Ej. 2 y Ej. 3.5 para comparar contra el TPE2 ($f_c = 8\text{ kHz}, \mu = 0{,}8$). |
| `filtro_pasabajos(v, fs, f_corte=8000, orden=8)` | [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L102-L108) | Butterworth con `butter(..., output="sos")` + `sosfiltfilt` (fase cero: cero retardo temporal al superponer $\hat{m}(t)$ con $m(t)$). |
| `recuperar_mensaje(v, fs, mu, f_corte=8000)` | [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L110-L118) | Demodulador AM completo del TPE2 (`obtener_vt` + `filtro_pasabajos` + quita de continua + escala `2/mu`). Se reutiliza directo en Ej. 3.5. |
| Señal AM de `ejc5()` | [tp1/tp1.py](../tp1/tp1.py#L142) | `x_am = (1 + 0.5 * np.cos(2 * np.pi * 1 * t)) * np.cos(2 * np.pi * 20 * t)`. Se reutiliza directo en Ej. 1.1. |

### 4.2. Funciones nuevas mínimas a agregar en `utils_tp3.py`

1. **Modulador FM discreto** (implementación directa de la Ecuación (7) del enunciado):
   ```python
   def modular_fm(m, fc, kf, fs):
       """
       s[n] = cos(2*pi*fc*n/fs + (2*pi*kf/fs) * sum_{k=0}^n m[k])
       Si max|m| = 1, entonces la desviación de frecuencia es delta_f = kf.
       """
       n = np.arange(len(m))
       fase = 2 * np.pi * fc * (n / fs) + (2 * np.pi * kf / fs) * np.cumsum(m)
       return np.cos(fase)
   ```
2. **Gráfico de polos, ceros y respuesta en frecuencia en Hz** (se usa tanto en Ej. 3.1 como en Ej. 3.6):
   ```python
   from scipy.signal import freqz, tf2zpk

   def analizar_sistema_discreto(b, a, fs):
       ceros, polos, k = tf2zpk(b, a)
       f_hz, H = freqz(b, a, worN=4096, fs=fs)  # fs=fs devuelve f_hz directamente en Hz
       return ceros, polos, f_hz, H
   ```
   *(Para graficar el plano $z$, dibujar el círculo unitario $\theta \in [0, 2\pi]$ con `ax.plot(np.cos(theta), np.sin(theta), 'k--')`, los ceros con marcador `'o'` vacío y los polos con `'x'`, fijando `ax.set_aspect('equal')`).*

---

## 5. Paso a Paso por Ejercicio e Inciso

### Ejercicio 1: Modulación de frecuencia (`tp3/ej1/ej1.py`)

#### Inciso 1.1 — Comparación temporal FM vs. AM (TPE1)
- **Parámetros**: $f_s = 96\text{ kHz}$, duración $2\text{ s}$, $m(t) = \cos(2\pi f_m t)$ con $f_m = 1\text{ Hz}$, $f_c = 20\text{ Hz}$, $\Delta f = 10\text{ Hz}$. Como $\max|m(t)| = 1$, entonces $k_f = \Delta f = 10\text{ Hz}$.
- **Código a reutilizar**: `modular_fm(m, fc=20, kf=10, fs=96000)` y la expresión `x = (1 + 0.5 * np.cos(2*np.pi*t)) * np.cos(2*np.pi*20*t)` de `ejc5()` en [tp1/tp1.py](../tp1/tp1.py#L142).
- **Gráfico (`img/1_1_fm_vs_am_tp1.png`)**: Subplots $1\times 2$ (o $2\times 1$ apaisados) con misma escala de tiempo $[0, 2]\text{ s}$ y eje Y $[-1{,}6, 1{,}6]$:
  - Panel 1: $s_{\text{FM}}(t)$ superpuesta con $m(t)$ en línea punteada (notar que cuando $m(t)=+1$ los ciclos se aprietan a $30\text{ Hz}$, cuando $m(t)=-1$ se estiran a $10\text{ Hz}$, y la amplitud vale siempre $1$).
  - Panel 2: Señal del Ej. 5 de TPE1 con su envolvente $1 + 0{,}5\cos(2\pi t)$ (frecuencia fija de $20\text{ Hz}$ y amplitud variable).

#### Inciso 1.2 — Tonos FM de la Tabla 1 ($5\text{ s}$, $f_c = 1\text{ kHz}$)
- **Configuraciones (6 señales distintas de $5\text{ s}$ a $f_s = 96\text{ kHz}$)**:
  - **Serie 1** ($\Delta f = k_f = 300\text{ Hz}$ fijo): $f_m \in \{2\text{ Hz}, 100\text{ Hz}, 500\text{ Hz}\} \implies$ índice $\beta = \Delta f / f_m \in \{150,\; 3,\; 0{,}6\}$.
  - **Serie 2** ($f_m = 100\text{ Hz}$ fijo): $\Delta f = k_f \in \{30\text{ Hz}, 100\text{ Hz}, 600\text{ Hz}\} \implies \beta \in \{0{,}3,\; 1,\; 6\}$.
- **Salidas obligatorias**:
  - Guardar los **6 archivos `.wav`** en `ej1/audios/` (escalados por `0.9` en `float32`) y escucharlos.
  - **2 figuras compuestas $2\times 3$** (`img/1_2_serie1.png` y `img/1_2_serie2.png`):
    - Fila superior: FFT unilateral (zoom en $[0, 2200]\text{ Hz}$, misma escala Y).
    - Fila inferior: Espectrograma (`ventana_ms = 40`, `fmax = 2200`, misma escala `vmin`/`vmax`).

#### Inciso 1.3 — Voz modulada en FM vs. AM del TPE2
- **Entrada**: Leer `ejc2.wav` con `leer_audio` y aplicar `m = normalizar(data)`.
- **Generar 3 señales**:
  1. `s_fm_1k = modular_fm(m, fc=12000, kf=1000, fs=fs)` $\rightarrow$ guardar `s_fm_kf1kHz.wav`.
  2. `s_fm_5k = modular_fm(m, fc=12000, kf=5000, fs=fs)` $\rightarrow$ guardar `s_fm_kf5kHz.wav`.
  3. `s_am = modular_am(m, fc=8000, mu=0.8, fs=fs)` (reutilizada de [tp2/ejc2/ejc2.py](../tp2/ejc2/ejc2.py#L196-L197)).
- **Gráfico (`img/1_3_espectrogramas_voz.png`)**: Subplots $1\times 3$ (`ventana_ms = 40`, eje Y de $0\text{ a }25\text{ kHz}$, misma barra de color en dB).

#### Guía para las Preguntas del Ejercicio 1
1. **¿Por qué con $f_m = 2\text{ Hz}$ se escucha una sirena y con $f_m$ grande un sonido distinto?**: Relacionar el período de modulación $T_m = 1/f_m$ con la resolución temporal del oído (y de la ventana de $40\text{ ms}$ del espectrograma). Para $f_m = 2\text{ Hz}$ ($T_m = 500\text{ ms} \gg 40\text{ ms}$), tanto el oído como cada ventana STFT perciben un tono cuasi-puro cuya frecuencia sube y baja lentamente entre $700$ y $1300\text{ Hz}$; en cambio, en la FFT global de $5\text{ s}$ se ve un peine densísimo de líneas cada $2\text{ Hz}$. Para $f_m = 100$ o $500\text{ Hz}$ ($T_m \le 10\text{ ms}$), el oído ya no sigue el barrido temporal sino que resuelve las bandas laterales estacionarias $f_c \pm n f_m$ como un timbre fijo complejo/metálico (y en el espectrograma aparecen líneas horizontales constantes).
2. **¿Qué determina la separación entre componentes y qué determina el ancho total?**: Comparando Serie 1 y Serie 2, la separación entre rayas espectrales consecutivas vale exactamente **$f_m$**, mientras que el ancho total ocupado está gobernado principalmente por **$\Delta f$** (y también crece al aumentar $f_m$ cuando $\Delta f$ es chico, anticipando $2(\Delta f + f_m)$).

---

### Ejercicio 2: Ancho de banda (`tp3/ej2/ej2.py`)

#### Incisos 2.1 y 2.2 — Estimación gráfica vs. Regla de Carson
- **Criterio de medición reproducible**:
  - Graficar la FFT (en dB respecto al pico, p.ej. $20\log_{10}(|X(f)|/|X|_{\max})$) de $m(t)$, $s_{\text{FM},1\text{kHz}}$ y $s_{\text{FM},5\text{kHz}}$, además de observar los espectrogramas del Ej. 1.3.
  - Explicitar claramente el criterio adoptado: por ejemplo, **criterio del $99\%$ de la energía** (o umbral de caída de $-40\text{ dB}$ respecto al máximo alrededor de $f_c$), verificando que sea consistente con lo que se ve en el espectrograma.
  - **Ojo con $W$ de `ejc2.wav`**: En `ejc2.wav`, el $95\%$ de la energía está por debajo de $\approx 2{,}3\text{ kHz}$ y el $98\%$ por debajo de $\approx 8{,}0\text{ kHz}$ (en el espectrograma de TPE2, Fig. 15, el grueso de la voz llega a $\approx 4\text{ kHz}$ con consonantes/clics tenues hasta $\approx 8\text{ kHz}$). Conviene definir $W$ con el mismo criterio energético/visual con que se mide $B_{\text{FM}}$.
- **Regla de Carson**:
  $$B_C = 2(\Delta f + W) = 2(k_f \max|m(t)| + W)$$
  Como $m(t)$ está normalizada ($\max|m(t)| = 1$), $\Delta f = k_f \in \{1\text{ kHz}, 5\text{ kHz}\}$.

#### Guía para las Preguntas del Ejercicio 2
1. **¿Se cumple Carson? ¿A qué se deben las diferencias?**: Carson suele **sobreestimar** el ancho de banda efectivo de una señal de voz modulada en FM porque asume el peor caso simultáneo ($\Delta f = k_f \max|m(t)|$ junto con la frecuencia máxima $W$). En el habla real, la relación pico-promedio (*crest factor*) es muy alta: $|m(t)|$ solo roza $1$ en breves instantes de vocales graves (baja frecuencia), mientras que las frecuencias altas ($3\text{–}8\text{ kHz}$) tienen amplitudes muchísimo menores que $1$.
2. **Comparación con AM del TPE2**: En AM el ancho de banda es fijo $B_{\text{AM}} = 2W$ independientemente del índice $\mu$; en FM siempre es mayor ($B_C = 2W + 2\Delta f > B_{\text{AM}}$) y crece con $k_f$.

---

### Ejercicio 3: Demodulación, ruido y pre/de-énfasis (`tp3/ej3/ej3.py`)

Se trabaja sobre la voz FM del Ej. 1.3 con **$f_c = 12\text{ kHz}$ y $k_f = 5\text{ kHz}$** ($f_s = 96\text{ kHz}$).

#### Inciso 3.1 — Derivador discreto por polos y ceros
- **Diseño recomendado**: Diferencia hacia atrás escalada por $f_s$:
  $$u[n] = f_s\,(s[n] - s[n-1]) \implies H_{\text{der}}(z) = f_s(1 - z^{-1}) = f_s \frac{z - 1}{z}$$
  - **Cero**: $z = 1$ (anula la continua $f = 0\text{ Hz}$, como toda derivada).
  - **Polo**: $z = 0$ (sistema FIR causal, siempre estable).
  - **Coeficientes para `scipy.signal.lfilter`**: `b = [fs, -fs]`, `a = [1.0]`.
  - **Comparación con el derivador ideal**: $|H_{\text{ideal}}(f)| = 2\pi f$, mientras que $|H_{\text{der}}(f)| = 2 f_s \sin(\pi f / f_s)$. En torno a la banda de la señal FM ($7\text{–}17\text{ kHz}$, con centro en $f_c = 12\text{ kHz} = f_s/8$), la aproximación lineal sigue muy de cerca a $2\pi f$ (en $12\text{ kHz}$ difiere apenas un $2{,}6\%$: $\sin(\pi/8)/(\pi/8) \approx 0{,}974$).
- **Gráfico (`img/3_1_derivador.png`)**: Subplots $1\times 3$: (a) diagrama de polos y ceros, (b) $|H_{\text{der}}(f)|$ superpuesta con $2\pi f$ entre $0$ y $48\text{ kHz}$, (c) espectrograma de $u(t)$.

#### Inciso 3.2 — Elevar al cuadrado
- Calcular `c = u ** 2`.
- **Gráfico (`img/3_2_cuadrado.png`)**: Subplots $1\times 2$: $c(t)$ en el tiempo (siempre $\ge 0$) y espectrograma de $c(t)$ con **`fmax = 48000`** para mostrar las dos zonas predichas por la Ec. (9): la envolvente lenta al cuadrado en banda base ($0\text{–}8\text{ kHz}$) y el término $\cos(2\theta(t))$ centrado en **$2f_c = 24\text{ kHz}$** (con doble desviación $\pm 2k_f = \pm 10\text{ kHz}$).

#### Inciso 3.3 — Pasabajos, raíz cuadrada y recuperación de $\hat{m}(t)$
- **Reutilizar**: `e = filtro_pasabajos(c, fs, f_corte=8000, orden=8)` de [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L102-L108).
- **Trampa numérica a evitar**: Por el rizo infinitesimal de Butterworth en silencios o con ruido, `e` puede tener muestras del orden de $-10^{-9}$. Usar siempre `y1 = np.sqrt(2 * np.maximum(e, 0.0))` para no producir `NaN`.
- **Resta de continua y escalado**:
  $$\hat{m}(t) = \frac{y_1(t) - \overline{y_1}}{2\pi k_f}$$
  *(Opcionalmente pueden verificar que $\overline{y_1} \approx 2\pi f_c \approx 75\,398$, o levemente menor por el factor $0{,}974$ del derivador discreto en $12\text{ kHz}$).*
- **Salidas**: Guardar `m_hat_fm.wav`, escucharla frente a `ejc2.wav` y graficar comparación temporal en un tramo de $50\text{ ms}$ (ej. $[4{,}00,\; 4{,}05]\text{ s}$, igual que en [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L165)) + espectrograma de $\hat{m}(t)$ con la misma escala que $m(t)$.

#### Inciso 3.4 — Evolución de señales en pocos milisegundos (estilo Figura 2)
- Elegir un recorte de **$3\text{ a }5\text{ ms}$** donde la voz tenga buena amplitud (por ejemplo dentro de una vocal cerca de $t = 4{,}02\text{ s}$) y graficar 4 filas apiladas (`sharex=True`): $u(t)$, $c(t)$, $e(t)$ y $\hat{m}(t)$ (superponiendo $m(t)$ punteada en el último panel para lucirse).

#### Inciso 3.5 — Comparación frente al ruido (AM vs. FM sin y con normalización)
- **Cómo igualar justamente la relación señal a ruido ($\text{SNR}$)**:
  La potencia media de $s_{\text{FM}}$ es $P_{\text{FM}} = \text{mean}(s_{\text{FM}}^2) \approx 0{,}5$, mientras que la de $s_{\text{AM}}$ ($\mu=0{,}8$) es $P_{\text{AM}} = \text{mean}(s_{\text{AM}}^2)$ (algo mayor que $0{,}5$). Para una misma $\text{SNR}_{\text{dB}}$ a la entrada del receptor, el ruido gaussiano blanco $n[k] \sim \mathcal{N}(0, \sigma^2)$ debe generarse para cada señal con:
  ```python
  rng = np.random.default_rng(42)  # semilla fija para reproducibilidad
  pot_senal = np.mean(s ** 2)
  pot_ruido = pot_senal / (10 ** (snr_db / 10))
  ruido = rng.normal(0.0, np.sqrt(pot_ruido), size=len(s))
  s_ruidosa = s + ruido
  ```
  *(Nota importante: si el ruido de banda completa hasta $f_s/2 = 48\text{ kHz}$ mete energía en frecuencias cercanas a Nyquist donde el derivador amplifica muchísimo, observar ese efecto —¡que responde la Pregunta 4 sobre cómo mejorar el receptor con un pasabanda previo!— y probar niveles razonables como $\text{SNR}_{\text{dB}} \in \{30, 20, 12\}\text{ dB}$).*
- **Demodulador FM con normalización de amplitud (Figura 3)**:
  Aplicar la **misma** función `detector_envolvente(x) = sqrt(2 * max(pasabajos(x**2), 0))` a dos ramas:
  - Rama superior: `y1 = detector_envolvente(u_ruidosa)`
  - Rama inferior: `y2 = detector_envolvente(s_ruidosa)`
  - Cociente: `q = y1 / np.maximum(y2, 1e-4)` y luego `m_hat_norm = (q - np.mean(q)) / (2 * np.pi * kf)`.
- **Demodulador AM**: Reutilizar `obtener_vt` + `recuperar_mensaje` de [tp2/ejc3/ejc3.py](../tp2/ejc3/ejc3.py#L57-L119) sobre `s_am_ruidosa`.
- Guardar los `.wav` de los 3 receptores para cada SNR y comparar escuchándolos y en espectrograma.

#### Inciso 3.6 — Diseño de pre-énfasis y de-énfasis (1 polo / 1 cero)
- **Diseño exacto de sistemas inversos**:
  Elegimos una constante de tiempo estándar de radiodifusión FM: $\tau = 50\,\mu\text{s}$ (norma argentina/europea, frecuencia de quiebre $f_p = \frac{1}{2\pi\tau} \approx 3183\text{ Hz}$) $\implies a = e^{-1/(f_s \tau)} = e^{-1/(96000 \times 50\times 10^{-6})} \approx 0{,}8119$.
  - **Pre-énfasis** (1 cero en $z = a$, polo trivial en $z = 0$, ganancia $1$ en continua $z=1$):
    $$H_{\text{pre}}(z) = \frac{1 - a z^{-1}}{1 - a} \quad \longrightarrow \quad \text{b\_pre} = \left[\frac{1}{1-a},\; \frac{-a}{1-a}\right],\; \text{a\_pre} = [1]$$
  - **De-énfasis** (1 polo en $z = a$, $|a| < 1$ estable, ganancia $1$ en continua $z=1$):
    $$H_{\text{de}}(z) = \frac{1 - a}{1 - a z^{-1}} \quad \longrightarrow \quad \text{b\_de} = [1 - a],\; \text{a\_de} = [1,\; -a]$$
  - **Cascada**: $H_{\text{pre}}(z)\cdot H_{\text{de}}(z) = 1$ en **todas** las frecuencias ($0\text{ dB}$, fase $0^\circ$).
- **Cuidado práctico al modular $m_{\text{pre}}(t)$**: Al realzar agudos, algún pico aislado de `m_pre` puede superar levemente $1$. Verificar que $f_c - k_f \max|m_{\text{pre}}| > 0$ (con $f_c = 12\text{ kHz}$ y $k_f = 5\text{ kHz}$ hay margen hasta $|m_{\text{pre}}| < 2{,}4$, o bien escalar `m_pre` por un factor constante $g \le 1$ antes del modulador FM y compensar por $1/g$ luego del demodulador).
- Graficar polos/ceros y respuestas en frecuencia de ambos y de su cascada, y repetir el ensayo de ruido de 3.5 siguiendo la Figura 4.

#### Guía para las Preguntas del Ejercicio 3
1. **¿Por qué no sirve el demodulador de TPE2 sobre $u(t)$?**: Porque en $u(t) = -2\pi(f_c + k_f m(t))\sin(\theta(t))$ la "portadora" $\sin(\theta(t))$ **no tiene frecuencia ni fase fijas**: su frecuencia instantánea varía con el propio mensaje desconocido $m(t)$, por lo que multiplicar por un oscilador local fijo $\cos(2\pi f_c t)$ no traslada limpiamente el espectro a banda base.
2. **¿Qué limita el $k_f$ máximo para una $f_c$ dada (y un $f_s$ dado)?**: (a) La frecuencia instantánea mínima $f_c - k_f \max|m(t)|$ debe ser estrictamente positiva (y suficientemente alejada de $0\text{ Hz}$ para que el espectro de la señal FM no se pliegue sobre frecuencias negativas ni se solape la banda base con la banda centrada en $2f_c$ al elevar al cuadrado: $2(f_c - k_f) - W > W$); (b) además, en tiempo discreto, el borde superior de Carson y sobre todo de $c(t)$ en $2(f_c + k_f)$ no debe provocar *aliasing* al superar $f_s / 2 = 48\text{ kHz}$.
3. **¿Cuál modulación se ve menos afectada por el ruido y a qué costo?**: FM (con normalización de amplitud y pre/de-énfasis) logra mucha mejor relación señal a ruido que AM porque la información viaja en los cruces por cero/frecuencia y no en la amplitud, y el de-énfasis aplasta el ruido parabólico de alta frecuencia; el **costo** es ocupar un **ancho de banda mucho mayor** ($B_{\text{FM}} \gg B_{\text{AM}}$) y requerir un receptor más complejo (además del efecto umbral cuando la SNR cae demasiado).
4. **¿Cómo podría mejorarse el receptor?**: Agregando un **filtro pasabanda previo** al demodulador centrado en $f_c$ con el ancho de banda de Carson (elimina todo el ruido fuera de banda antes del derivador y del elevador al cuadrado, que de otro modo se mezcla hacia banda base), colocando un **limitador duro** antes del derivador, mejorando la aproximación del derivador discreto, o usando un detector de fase / PLL / derivada de la fase analítica (transformada de Hilbert).

---

### Ejercicio 4: FM estéreo (`tp3/ej4/ej4.py`)

#### Incisos 4.1 y 4.2 — Investigación y análisis de `multiplex.wav`
- **Lectura**: `fs, data = leer_audio("../multiplex.wav")` ($f_s = 192\text{ kHz}$, $20\text{ s}$) y `x = normalizar(data)`.
- **Código a reutilizar**: `fft_normalizada` y `espectrograma` (usar ventana de $40\text{ ms}$ o $50\text{ ms}$ con `nfft = 16384` y eje Y hasta $65\text{ kHz}$ o $96\text{ kHz}$).
- **Las 4 componentes presentes en `multiplex.wav` que van a ver en el gráfico**:
  1. **$0\text{ a }15\text{ kHz}$ — Señal Suma $(L + R)$ en banda base**: Audio monofónico completo.
  2. **$19\text{ kHz}$ — Tono Piloto Estéreo ($f_p = 19\text{ kHz}$)**: Línea espectral pura y constante durante los $20\text{ s}$. Sirve para indicar al receptor que la emisión es estéreo y permitirle regenerar en fase la portadora de $38\text{ kHz} = 2 f_p$ (duplicando frecuencia) sin gastar potencia transmitiendo la portadora de $38\text{ kHz}$.
  3. **$23\text{ a }53\text{ kHz}$ — Señal Diferencia $(L - R)$ en DSB-SC centrada en $38\text{ kHz}$**: Doble banda lateral **con portadora suprimida** ($38\text{ kHz} \pm 15\text{ kHz}$). Se observa simétrica alrededor de $38\text{ kHz}$ y sin raya central en $38\text{ kHz}$.
  4. **$55\text{ a }59\text{ kHz}$ (centrada en $57\text{ kHz} = 3 f_p$) — Subportadora RDS (*Radio Data System*)**: Banda angosta digital que transmite datos de la emisora (nombre de la radio, canción, hora). *(Identificarla en `multiplex.wav` suma muchísimo valor al análisis).*

#### Guía para la Pregunta del Ejercicio 4
- **¿Por qué se transmiten $(L+R)$ y $(L-R)$ en lugar de $L$ y $R$ por separado?**: Por **compatibilidad hacia atrás (retrocompatibilidad) con receptores monofónicos**. Un receptor FM antiguo (mono) solo filtra la banda base de $0\text{ a }15\text{ kHz}$ e ignora todo lo superior: si se transmitiera solo $L$ en banda base y $R$ en $38\text{ kHz}$, los oyentes mono escucharían únicamente el canal izquierdo (perdiendo instrumentos o voces paneados a la derecha). Al transmitir $M = L+R$ en banda base y $S = L-R$ en $38\text{ kHz}$, el receptor mono reproduce la mezcla completa $L+R$, mientras que el receptor estéreo recupera ambos canales mediante sumas y restas simples: $L = \frac{(L+R) + (L-R)}{2}$ y $R = \frac{(L+R) - (L-R)}{2}$.

---

## 6. Sugerencia de Reparto de Tareas en Git y Checklist Final

### Flujo sugerido para el equipo
1. **Paso 0 (común)**: Implementar y pushear `tp3/utils_tp3.py` + copiar `ejc2.wav` a `tp3/`.
2. **División en paralelo** (3 o 4 ramas/integrantes):
   - **Bloque A**: Ejercicio 1 + Ejercicio 2 (están directamente acoplados porque Ej. 2 mide sobre las señales de Ej. 1.3).
   - **Bloque B**: Ejercicio 3 incisos 3.1 a 3.4 (demodulador sin ruido).
   - **Bloque C**: Ejercicio 3 incisos 3.5 y 3.6 (ruido, normalización de amplitud y pre/de-énfasis).
   - **Bloque D**: Ejercicio 4 (`multiplex.wav`) + maquetado de figuras en el informe unificado LaTeX.

### Checklist antes de cerrar el `.zip`
- [ ] Todos los espectros, respuestas en frecuencia y espectrogramas tienen eje en **Hz** y unidades en ambos ejes.
- [ ] Las figuras comparativas usan la **misma escala** (ejes y rango de color en dB).
- [ ] El PDF unificado (TPE1 + TPE2 + TPE3) tiene **$\le 40$ páginas**, carátula de 1 página, introducción, conclusión, pies de figura referenciados en el texto y aclaración sobre el uso de IA.
- [ ] El PDF **no contiene bloques de código**.
- [ ] Todos los scripts `.py` corren sin errores de rutas relativas y todos los `.wav` grabados y generados están incluidos en el `.zip`.
