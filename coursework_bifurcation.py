import numpy as np
from scipy.optimize import approx_fprime
from scipy.linalg import eigvals
from scipy.optimize import root
import matplotlib.pyplot as plt

I = 300
g_l = 2
g_k = 8
V_l = -50
V_ca = 100
V_k = -70
lam_mb = 0.1
lam_nb = 1/15
C = 20
V1 = 10
V2 = 15
V3 = -1
V4 = 14.5
V0 = -50

def M_inf(V):
    return 0.5*(1+np.tanh((V-V1)/V2))

def N_inf(V):
    return 0.5*(1+np.tanh((V-V3)/V4))

def lam_N(V):
    return lam_nb*np.cosh((V-V3)/(2*V4))

def dNdt(y,t):
    V = y[0]
    N = y[1]
    return lam_N(V)*(N_inf(V)-N)

def dVdt(y,t,g_ca):
    V = y[0]
    N = y[1]
    return (1/C)*(I-g_l*(V-V_l)-g_ca*M_inf(V)*(V-V_ca)-g_k*N*(V-V_k))

def dydt(y,t,g_ca):
    return np.array([dVdt(y,t,g_ca),dNdt(y,t)])

g_cas = np.linspace(0,15,1000)

equilibrium = [0,N_inf(0)]
stable_points = []
unstable_points = []
max_eigs = []
for g_ca in g_cas:
    equilibrium = root(dydt,equilibrium,args=(0,g_ca)).x
    epsilon = np.sqrt(np.finfo(float).eps)
    jacobian = approx_fprime(equilibrium,dydt,epsilon,0,g_ca)
    eigenvalues = eigvals(jacobian)
    if eigenvalues[0].real < 0 and eigenvalues[1].real < 0:
        stable_points.append(equilibrium[0])
        unstable_points.append(np.nan)
    else:
        unstable_points.append(equilibrium[0])
        stable_points.append(np.nan)
    
    max_eigs.append(np.max([eigenvalues[0].real,eigenvalues[1].real]))

fig,axs = plt.subplots(1,2)

axs[0].plot(g_cas, unstable_points, color="red", label="unstable")
axs[0].plot(g_cas, stable_points, color="green", label="stable")
axs[0].set_xlabel("maximum calcium conductance g_ca")
axs[0].set_ylabel("equilibrium V (mV)")
axs[0].legend()

axs[1].plot(g_cas,max_eigs)
axs[1].set_xlabel("maximum calcium conductance g_ca")
axs[1].set_ylabel("maximum real eigenvalue")
plt.savefig("plot5.png")
plt.show()
