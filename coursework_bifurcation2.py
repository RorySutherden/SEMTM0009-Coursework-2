import numpy as np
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

V_values = []
g_ca_values = []

for g_ca in g_cas:
    y = np.array([-50,N_inf(-50)])
    for t in range(1000):
        y += dydt(y,t,g_ca)
        if t > 500:
            V_values.append(y[0])
            g_ca_values.append(g_ca)

plt.plot(g_ca_values,V_values,ls="",marker=",")
plt.ylabel("membrane voltage(mV)")
plt.xlabel("maximum calcium conductance g_Ca")
plt.savefig("plot6.png")
plt.show()
