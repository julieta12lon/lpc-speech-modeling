import numpy as np
import math
import pygame   # se utilizó la librería pygame para la reproducción de los audios reconstruidos
import matplotlib.pyplot as plt
import scipy.signal as signal
import scipy.io.wavfile as wav
from scipy.linalg import toeplitz
#from IPython.display import Audio # reproducir en colab

# Parámetros del ruido blanco gaussiano
MU = 0
VAR = 1

# Clase auxiliar para guardar los parámetros de cada segmento
class Celda:
    def __init__(self, a, G, f0):
        self.a = a
        self.G = G
        self.f0 = f0

# Funciones auxiliares
# ********************

def param_lpc(xs, P):
    # estimamos la autocorrelación
    N = len(xs)
    Rx = np.correlate(xs, xs, mode='full') / N
    Rx = Rx[N - 1:]  # No queremos que dependa de instantes anteriores a 0, no existen xd

    # creamos el vector r
    r = Rx[1: P + 1]

    # vector para construir la matriz R
    c = Rx[:P]

    # como estamos usando el estimador sesgado de Rx, Rx(k) = Rx(-k). Por tanto la matriz de autocorrelación es una matriz de toeplitz
    R = toeplitz(c)

    # busco la inversa de R
    R_inv = np.linalg.inv(R)

    # buscamos los coeficientes del denominador
    a = R_inv @ r

    # estimamos la ganancia G del sistema
    suma = 0
    for i in range(P):
        suma += a[i] * Rx[i + 1]

    G = math.sqrt(Rx[0] - suma)

    return G, a


def pitch_lpc(xs, a, alpha, fs):
    # hay que muestrear xs con fs,
    N = len(xs)
    P = len(a)
    e = np.zeros(N)
    fs_orig = fs
    N_new = int(N * fs / fs_orig)
    x = signal.resample(xs.astype(float), N_new)
    for n in range(P, N):
        suma = 0
        for i in range(1, P + 1):
            suma += a[i - 1] * x[n - i]
        e[n] = x[n] - suma

    R_e = np.correlate(e, e, mode="full")
    R_e = R_e[N - 1:]
    sigma = R_e[0]
    r_e = R_e / sigma
    # segundo pico
    re_2 = r_e[1:]
    kmax = np.argmax(re_2) + 1  # el 1 lo sumo para que el k dsp tenga sentido
    if r_e[kmax] > alpha:
        tipo = "sonora"
        fp = fs / kmax
    else:
        tipo = "sorda"
        fp = None
        kmax = None
    return tipo, fp, r_e, kmax


def gen_pulsos(fp, N, fs):
    """
    Genera un tren de impulsos periodico en el tiempo.
    fp: frecuencia fundamental (pitch) del tren de impulsos [Hz].
    N: cantidad de puntos que posee el array de la secuencia generada.
    fs: frecuencia de muestreo [Hz].
    Retorna: tren de impulsos (con varianza normalizada) de frecuencia fp.
    """
    M = round(fs / fp)
    p = np.zeros(N)
    p[0::M] = np.sqrt(fs / fp)
    return p

def pitch_sintetico(i, fs=8000):
    """
    Genera una frecuencia de pitch artificial para sustituir la frecuencia real
    Recibe: i (índice del segmento actual), fs (sample rate)
    Retorna: frecuencia de pitch artificial
    """
    fc, fa, f1, f2 = 200, 100, 250, 71
    return fc + fa*np.sin(2*np.pi*f1/fs*i) * np.sin(2*np.pi*f2/fs*i)


# Código principal
# ****************

# -- Cargar audio (obtener señal y samplerate (fs)) --

fs, xs_int = wav.read("audio_03.wav")

xs = xs_int.astype(float)

# Si el audio es 16-bit, normalizamos a [-1, 1] (Opcional, pero buena práctica)
if xs_int.dtype == np.int16:
    xs /= 32768.0

# -- Parámetros generales --
# definir largo de cada segmento
L = 400        # si el L es muy grande las ventanas están mas separadas entre sí y el audio se escucha más cortado

# definir ventana (hamming, hanning, etc.)
vent = np.hamming(L)    # se crea la ventana de Hamming de largo L

# cantidad de coeficientes del modelo (orden)
P = 30

# umbral para detección de pitch (0<alpha<1)
alpha = 0.26

# -- Codificación LPC --

data_lpc = []   # lista para almacenar los parámetros LPC de todos los segmentos

# (ciclo) Iteración para obtener cada segmento y sus parámetros LPC/pitch,
# suponiendo un solapamiento del 50% entre segmentos.
overlap = 0.5       # un mayor solapamiento suaviza las transiciones entre segmentos pero también aumenta el n° de ventanas
step = int(overlap*L)
#n_seg = 1  # número del segmento actual para el punto d)

for i in range(0, len(xs)-L, step):
    # Segmentar la señal
    segmento = xs[i:i+L]
    segmento_ventaneado = segmento * vent

    # Estimar (a, G y fp)
    G, a = param_lpc(segmento_ventaneado, P)

    # punto a)
    _, f0, _, _ = pitch_lpc(segmento_ventaneado, a, alpha, fs)      # esta estimación da la representación más fiel del audio

    # punto b)
    #f0 = 200   # con esta configuración el audio se escucha más "robótico", junto con un zumbido constante de fondo

    # punto c)
    #f0 = 0     # en este caso aparecen distorsiones en las secciones del audio donde predominan las frecuencias más bajas

    # punto d)
    #f0 = pitch_sintetico(n_seg, fs)     # en este caso se distorsiona en gran medida el contenido frecuencial. El audio se escucha con un tono más agudo
    #n_seg += 1

    # Actualizar lista data_lpc
    data_lpc.append(Celda(a, G, f0))


# -- Decodificación LPC --

# Se crea el array con el espacio necesario para guardar el audio reconstruido
num_segmentos = len(data_lpc)
N_reconstr = (num_segmentos - 1) * step + L
y_reconstr = np.zeros(N_reconstr)

# (ciclo) Iterar sobre la lista de parámetros data_lpc y reconstruir señal
for i, celda in enumerate(data_lpc):
    # Extraer parámetros asociados al segmento actual
    a, G, f0 = celda.a, celda.G, celda.f0

    # Generar segmento sintético (usando excitación sorda o sonora)
    if f0:
        u_n = gen_pulsos(f0, L, fs)
    else:
        u_n = np.random.normal(MU, VAR, L)

    # Construyo el filtro H(z) y lo aplico a la secuencia u(n)
    num = np.array([G])   # numerador
    den = np.concatenate(([1], -a))   # denominador
    x = signal.lfilter(num, den, u_n)   # señal x(n) resultante

    # Reconstruir señal con los segmentos sintéticos

    # Calculo posición de inicio y fin en el array global
    ini = i * step
    fin = ini + L

    # Se suma el segmento al buffer de reconstrucción
    # Se debe usar += para que el solapamiento se mezcle suavemente. Esto permite recuperar la amplitud original de la señal casi totalmente
    y_reconstr[ini:fin] += x

# -- Reproducir audio de la señal reconstruida --
# Se normaliza la secuencia reconstruida para evitar clipping al guardar/reproducir
if np.max(np.abs(y_reconstr)) > 0:
    y_reconstr = y_reconstr / np.max(np.abs(y_reconstr))


wav.write("sintesis_lpc.wav", fs, np.float32(y_reconstr))

pygame.init()

# Se especifica la ruta al archivo sintetizado
ruta_wav = "sintesis_lpc.wav"

# Se crea un objeto que permite reproducir el audio reconstruido
audio = pygame.mixer.Sound(ruta_wav)

# Se reproduce el audio
audio.play()

import time
time.sleep(audio.get_length())

pygame.quit()