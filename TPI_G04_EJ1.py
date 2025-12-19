import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import unit_impulse
from scipy.linalg import toeplitz

# Media y varianza del proceso blanco gaussiano usado en el habla sorda

MU = 0
VAR = 1

# función que estima los coeficientes LPC y la ganancia G

def param_lpc(xs, P):

    # estimamos la autocorrelación
    N = len(xs)
    Rx = np.correlate(xs, xs, mode='full')/N
    Rx = Rx[N-1:]   # No queremos que dependa de instantes anteriores a 0, no existen xd

    # creamos el vector r
    r = Rx[1 : P+1]

    # vector para construir la matriz R
    c = Rx[:P]

    # como estamos usando el estimador sesgado de Rx, Rx(k) = Rx(-k). Por tanto la matriz de autocorrelación es una matriz de toeplitz
    R = toeplitz(c)

    # buscamos la inversa de R
    R_inv = np.linalg.inv(R)

    # buscamos los coeficientes del denominador
    a = R_inv @ r

    # estimamos la ganancia G del sistema
    suma = 0
    for i in range(P):
        suma += a[i] * Rx[i+1]

    G = math.sqrt(Rx[0] - suma)

    return G, a


def lpc_spectrum(a, G, fs, Nfft=2048, excitacion='impulso', f0=200):
    """
    Calcula la PSD paramétrica Sx(f) del modelo LPC:
    Sx(w) = G^2 * Su(w) / |1 - sum_{k=1}^P a_k e^{-j w k}|^2
    - a: coeficientes LPC (array de longitud P)
    - G: ganancia del modelo
    - fs: frecuencia de muestreo en Hz
    - Nfft: tamaño de malla de frecuencias
    - excitation: 'impulse' para vocales, 'noise' para consonantes
    - f0: frecuencia fundamental del tren de impulsos (Hz) si 'impulse'
    Retorna:
      f (Hz), Sx_dB (PSD en dB)
    """
    # Espectro de la excitación Su(w)

    if excitacion == 'impulso':
        Np = int(fs / f0)  # Np es el período en tiempo discreto del tren de deltas
        indices_impulsos = np.arange(Np, Nfft, Np).astype(int).tolist()  # Se crea la lista de los índices donde van las deltas
        U_n = (math.sqrt(fs / f0)) * unit_impulse(Nfft, indices_impulsos)  # Se genera el tren de impulsos con período Np para habla sonora
    else:
        U_n = np.random.normal(MU, VAR, Nfft)      # Se genera un ruido blanco gaussiano para el caso de habla sorda

    # PSD paramétrica

    Su = 1/Nfft *  (np.abs(np.fft.fft(U_n)))**2
    f = np.fft.fftfreq(len(Su), 1/fs)

    w = 2 * np.pi * f / fs
    z = np.exp(-1j * w)

    # Construimos A(e^{jw}) = 1 - sum_{k=1}^P a_k e^{-j w k}

    A_w = 1.0 - sum(a[k] * z ** (k + 1) for k in range(len(a)))
    denom = np.abs(A_w) ** 2

    Sx = ((G**2) / (denom + 1e-12)) * Su         # evitamos división por cero
    Sx_dB = 10.0 * np.log10(Sx + 1e-12)       # pasamos a dB

    # Frecuencia en Hz para graficar

    f = f[:len(f)//2]
    Sx_dB = Sx_dB[:len(Sx_dB)//2]
    return f, Sx_dB

def plot_time_and_psd(xs, fs, a, G, es_vocal=True, f0=200, Nfft=2048, nsamples_time=2000):
    """
    Grafica:
    - señal en el tiempo (primeros nsamples_time)
    - periodograma de la señal original
    - PSD paramétrica del modelo LPC
    """
    # Periodograma de la señal original (banda positiva)

    Pxx = 1/Nfft *  (np.abs(np.fft.rfft(xs)))**2
    f_per = np.fft.rfftfreq(len(xs), 1/fs)

    # PSD LPC (elige excitación según si es vocal o consonante)
    excitacion = 'impulso' if es_vocal else 'ruido'
    f_lpc, P_lpc = lpc_spectrum(a, G, fs, Nfft=Nfft, excitacion=excitacion, f0=f0)

    # Gráficos
    plt.figure(figsize=(11, 6))

    # Señal en el tiempo
    plt.subplot(2, 1, 1)
    t = np.arange(min(nsamples_time, len(xs))) / fs
    plt.plot(t, xs[:len(t)], color='steelblue')
    plt.title("Señal original en el tiempo")
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Amplitud")
    plt.grid(True)

    # Comparación de PSD
    plt.subplot(2, 1, 2)
    # Periodograma: usar escala log para amplitud
    plt.semilogy(f_per, Pxx, label="Periodograma original", color='gray')
    # PSD LPC: ya está en dB, usamos eje lineal para dB
    ax = plt.gca()
    ax2 = ax.twinx()  # segundo eje para dB
    ax2.plot(f_lpc, P_lpc, label="PSD LPC (dB)", color='crimson')
    ax.set_title("Comparación espectral")
    ax.set_xlabel("Frecuencia [Hz]")
    ax.set_ylabel("Potencia espectral (periodograma)")
    ax2.set_ylabel("Potencia espectral (dB)")
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.tight_layout()
    plt.show()


f0 = 200
Nfft = 2048

# leer archivo .wav
fs, xs_int = wavfile.read("a.wav")

xs = xs_int.astype(np.float64)

# Si el audio es 16-bit, normalizamos a [-1, 1] (Opcional, pero buena práctica)
if xs_int.dtype == np.int16:
    xs /= 32768.0

orden = 30  # 5, 10

G, a = param_lpc(xs, orden)

# es_vocal se debe asignar a True en caso de estar leyendo un fonema vocal. Para fonemas sordos seleccionar False
plot_time_and_psd(xs, fs, a, G, es_vocal=True, f0=f0, Nfft=Nfft, nsamples_time=3000)