import numpy as np
from scipy.signal import resample
from scipy.io import wavfile
from ej1_a import param_lpc
from scipy.signal import lfilter
import matplotlib.pyplot as plt

#xs = segmento de señal(suponemos aproximadamente estacionario)
# a= vector de coeficientes
#alpha = umbral de detección (si es sorda o sonora)
#  fs = frecuencia de muestreo
# en caso de no detectar una frecuencia, debe retornar 0
#2a
def pitch_lpc(xs,a,alpha,fs):
    #hay que muestrear xs con fs,
    N = len(xs)
    P = len(a)
    e = np.zeros(N)
    fs_orig = fs
    N_new = int(N * fs / fs_orig)
    x = resample(xs.astype(float), N_new)
    for n in range(P, N):
       suma = 0
       for i in range(1, P+1):
           suma += a[i-1] * x[n-i]
       e[n] = x[n] - suma

    R_e = np.correlate(e,e,mode="full") 
    R_e= R_e[N-1:]
    sigma = R_e [0]
    r_e = R_e/sigma 
    #segundo pico
    re_2 = r_e[1:]
    kmax = np.argmax(re_2) + 1  #el 1 lo sumo para que el k dsp tenga sentido
    if r_e [kmax] > alpha:
        tipo = "sonora"
        fp = fs/kmax
    else:
        tipo = "sorda"
        fp = None
        kmax = None
    return tipo, fp, r_e, kmax

#2b
#N_p =t_p*fs y N es la longitud del audio original
#esta función retorna un arreglo xs en función de a, G y U

def sintetizar (xs, P, tipo, fp, fs):
    G, a = param_lpc(xs,P)
    N = len(xs)
    U = np.zeros(N)
    A = np.concatenate(([1],-a))
    if tipo == "sonora":
        T_p= 1/fp
        N_p = int (T_p * fs)
        U[0::N_p]=1
        U = U*np.sqrt(N_p)
    else: 
        if tipo == "sorda":
             U =np.random.randn(N)
    X = lfilter(G, A,U, axis=-1,zi=None)
    return X
            
fs, xs = wavfile.read("a.wav")
xs = xs.astype(np.float64)
N = len(xs)
P = 10
G, a = param_lpc(xs, P)
alpha = 0.26
tipo, fp, r_e, kmax= pitch_lpc(xs, a, alpha, fs)

# Nos quedamos solo con el semieje positivo
#sintetizada
X = sintetizar(xs, P, tipo, fp, fs)

#estimar el periodograma usando correctamente la funcion
Pxx = (np.abs(np.fft.fft(xs))/N)**2
f = np.fft.fftfreq(N,1/fs)
mask = f >= 0
f = f[mask]
Pxx = Pxx[mask]

P_sint = (np.abs(np.fft.fft(X))/N)**2
f_sint = np.fft.fftfreq(N,1/fs)
mask_s = f_sint >= 0
f_sint = f_sint[mask_s]
P_sint = P_sint[mask_s]
plt.figure(figsize=(10,5))
plt.semilogy(f, Pxx, label="Original")
plt.semilogy(f_sint, P_sint, label="Sintetizada")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Potencia")
plt.title("Periodogramas superpuestos")
plt.legend()
plt.grid(True)
plt.show()