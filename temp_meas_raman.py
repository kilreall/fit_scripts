import numpy as np 
import matplotlib.pyplot as plt 
from scipy.optimize import curve_fit
from scipy.integrate import simpson

# sign before p can significantly influence on fit result

def d(v, wR): # detuning of raman freq from transition freq, no recoil effect 
    return -v*2*k + wR - w0 # question to sign +-p

def Weff(v, wR): # effective Rabi freq
    return np.sqrt((W1**2/D - W2**2/D  - d(v, wR))**2 + 4*W1**2*W2**2/D**2)

def P2_p(v, wR, tau, v0, sT):
    Wef = Weff(v, wR)
    return 4*W1**2*W2**2/np.sqrt(np.pi)/sT/Wef**2/D**2 * np.exp(-(v-v0)**2/sT**2/2) * np.sin(Wef*tau/2)**2

def S_wR(wR, tau, v0, sT):
    P2p = P2_p(v[None, :], wR[:, None], tau, v0, sT)
    return simpson(y=P2p, x=v, axis=1)


def fitf(wR, A, B, tau, v0, sT):
    return A * S_wR(wR, tau, v0, sT) + B

# constants
w0 = 6.834e9*2*np.pi # 2pi?
mRb = 1.44e-25
lam = 780e-9
k = 2*np.pi/lam 
D = 1e9 # one photon detuning
g = 9.8
kb = 1.38e-23


# count parameters
D_v = 0.054 * 4 # momentum width based on T = 10 mkK and for v
nc = 300

# fit parameters
tau0 = 16e-6
i = 10 # I2/I1, I2 - center EOM, I1 - 1 sideband EOM, this parameter have very small influence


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
wR = freq*2*np.pi

# S_wR demonstration

# tfall = 12e-3
#p0 = g * tfall*mRb
wc = freq[np.argmax(signal)] * 2*np.pi
v0 = -(w0 - wc)/2/k # question to sign, _ - to make curve_fit
v = np.linspace(v0 - D_v, v0 + D_v, nc) # p grid
tau = 16e-6
TK = 7e-6
sT = np.sqrt(kb*TK/mRb)
A = 2439
B = 0.03
#plt.plot(wR/2/np.pi/1e9, A*S_wR(wR, tau, v0, sT) + B, color="blue", label="adjuster")
print("adjust", f"A={A}", f"B={B}", f"tau={tau*1e6}", f"v0={v0}", f"sT={sT}")

# fit 

# fit parameters
wc = freq[np.argmax(signal)] * 2*np.pi
sT0 = abs((freq[-1] - freq[0])/4 * 2*np.pi/2/k) # abs is neccesary because of problems with some data files 
B0 = np.min(signal)
# W1 = np.sqrt(np.pi/tau*D/2) equal W's
# W2 = W1
W2 = np.sqrt(D/10*np.sqrt(i)*np.pi/tau) # one photon Rabi 2
W1 = 5*W2/np.sqrt(i) # one photon Rabi 1
print(f"W1={W1}")
v0_0 = -(w0 - wc)/2/k # question to sign, _ - to make curve_fit
v = np.linspace(v0_0 - D_v, v0_0 + D_v, nc) # p grid
A0 = abs((np.max(signal) - B0) / S_wR(np.array([wc]), tau0, v0_0, sT0)[0]) # quite important parameter
print("guess =", f"A={A0}", f"B0={B0}", f"tau={tau0*1e6}", f"v0={v0_0}", f"sT={sT0}")

p0 = [A0, B0, tau0, v0_0, sT0] # initial guess
lb = [0, 0, 15.99e-6, -1, 0] # low bound
ub = [10000, 1, 16.01e-6, 1, 1] # upper bound
popt, pcov = curve_fit(fitf, wR, signal, p0=p0, bounds=(lb, ub)) # without strict bound on tau it changes in a very big range
A, B, tau, v0_, sT = popt
print("res =", f"A={A}", f"B={B}", f"tau={tau*1e6}", f"v0={v0}", f"sT={sT}")
print("TK=", sT**2*mRb/kb*1e6, "mkK")

# plot

plt.plot(freq/1e9, signal, label="data", color="black")
#plt.plot(freq/1e9, fitf(wR, A0, B0, tau0, v0_0, sT0), label="initial parameters", color="red")
plt.plot(freq/1e9, fitf(wR, A, B, tau, v0_, sT), label="fit", color="green")

plt.xlabel("vR, [GHz]")
plt.ylabel("Signal")

plt.legend()
plt.show()


