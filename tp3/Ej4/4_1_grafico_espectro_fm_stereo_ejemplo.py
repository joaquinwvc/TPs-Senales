import numpy as np
import matplotlib.pyplot as plt

# Forma del mensaje en banda base (0 a 15 kHz): trapecio asimétrico
# para que se note el espejo entre las dos bandas laterales de L-R.
def forma_banda_base(ancho=15, rampa_izq=1.0, rampa_der=2.5):
    f = np.array([0, rampa_izq, ancho - rampa_der, ancho])
    a = np.array([0, 1, 1, 0])
    return f, a

f_bb, a_bb = forma_banda_base()

fig, ax = plt.subplots(figsize=(10, 4))
color = "royalblue"

# L+R: en banda base, sin desplazar
ax.fill(f_bb, a_bb, color=color, edgecolor="k")
ax.text(7.5, 1.08, "L+R", ha="center", fontsize=13, fontweight="bold")

# L-R: DSB-SC centrado en 38 kHz
f0 = 38
# banda lateral superior: 38 + f  (misma forma)
ax.fill(f0 + f_bb, a_bb, color=color, edgecolor="k")
# banda lateral inferior: 38 - f  (imagen espejo)
ax.fill(f0 - f_bb, a_bb, color=color, edgecolor="k")
ax.text(f0 - 7.5, 1.08, "L-R", ha="center", fontsize=13, fontweight="bold")
ax.text(f0 + 7.5, 1.08, "L-R", ha="center", fontsize=13, fontweight="bold")

# Piloto de 19 kHz (altura ~10 % para que sea visible, no a escala)
ax.vlines(19, 0, 0.35, color="k", linewidth=3)
ax.text(19, 0.42, "PILOTO\n19 kHz", ha="center", fontsize=11, fontweight="bold")

# Portadora suprimida en 38 kHz (solo como referencia)
ax.axvline(38, color="gray", linestyle=":", linewidth=1)

ax.set_xlim(0, 60)
ax.set_ylim(0, 1.3)
ax.set_xticks([0, 15, 19, 23, 38, 53])
ax.set_xlabel("Frecuencia [kHz]")
ax.set_ylabel("Magnitud (cualitativa)")
ax.set_yticks([])
ax.set_title("Espectro de la señal multiplex de FM estéreo")
plt.tight_layout()
plt.show()