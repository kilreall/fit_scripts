import numpy as np 
import matplotlib.pyplot as plt 
from scipy.optimize import curve_fit
from scipy.integrate import simpson


def d(p, wR): # detuning of raman freq from transition freq, no recoil effect 
    return -p*2*k/mRb + wR - w0 # возмодно у p знак другой

def Weff(p, wR): # effective Rabi freq
    return np.sqrt((W1**2/D - W2**2/D  - d(p, wR))**2 + 4*W1**2*W2**2/D**2)

def P2_p(p, wR, tau, p0, sT):
    Wef = Weff(p, wR)
    return 4*W1**2*W2**2/np.sqrt(np.pi)/sT/Wef**2/D**2 * np.exp(-(p-p0)**2/sT**2) * np.sin(Wef*tau/2)**2
P2_p_vec = np.vectorize(P2_p)

def S_wR(wR, tau, p0, sT):
    p = np.linspace(p0 - D_p, p0 + D_p, nc)
    P2p = P2_p_vec(p, wR, tau, p0, sT)
    return simpson(y=P2p, x=p)
S_wR_vec = np.vectorize(S_wR)

def fitf(wR, A, B, tau, p0, sT):
    return A*S_wR_vec(wR, tau, p0, sT) + B


# constants
w0 = 6.834e9*2*np.pi # 2pi?
mRb = 1.44e-25
lam = 780e-9
k = 2*np.pi/lam 
D = 1e9 # one photon detuning
g = 9.8
kb = 1.38e-23

# model parameters
W1 = 1e6 # 1 one photon Rabi
W2 = 1e6 # 2 one photon Rabi

# count parameters
D_p = 7.7e-27 * 4 # momentum width based on T = 10 mkK and for p
nc = 300


# func_S_wR_demonstaration
# tfall = 12e-3
# wR = np.linspace(6.833e9, 6.835e9, 201)*2*np.pi
# p0 = g * tfall*mRb
# tau = 16e-6
# T = 10e-6
# sT = np.sqrt(kb*T*mRb)
# plt.plot(wR/2/np.pi/1e9, S_wR_vec(wR, tau, p0, sT))



# data import and preprocessing
scan, roi = np.loadtxt('data_-k_60_us.csv', delimiter=',', skiprows=1, unpack=True)

points = 201

cycles = len(roi) // points
roi = roi[:int(cycles*points)]
scan = scan[:int(cycles*points)]
roi = roi.reshape((cycles, points))
scan = scan.reshape((cycles, points))

signal = np.mean(roi, axis=0)
freq = np.mean(scan, axis=0)

# fit 

# fit parameters
A0 = np.max(signal) - np.min(signal)
wc = freq[np.argmax(signal)]
sT0 = (freq[-1] - freq[0])/4 * 2*np.pi/2/k
B0 = np.min(signal)

tau0 = 16e-6
p0_0 = (w0 - wc)/2/k*mRb # question to sign, _ - to make curve_fit

wR = freq*2*np.pi
popt, pcov = curve_fit(fitf, wR, signal, p0=[A0, B0, tau0, p0_0, sT0])
A, B, tau, p0_, sT = popt

# plot

plt.plot(freq/1e9, signal, label="data")
plt.plot(freq/1e9, fitf(wR, A0, B0, tau0, p0_0, sT0), label="initial parameters")
plt.plot(freq/1e9, fitf(wR, A, B, tau, p0_, sT), label="fit")

plt.xlabel("vR, [GHz]")
plt.ylabel("Signal")

plt.legend()
plt.show()


