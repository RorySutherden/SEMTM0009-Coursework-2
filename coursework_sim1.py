import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

g_l = 2
params = [(100,4),(200,4),(300,4),(475,4),(500,4)]
params2 = [(300,2),(300,3),(300,4),(300,7),(300,10)]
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

def dVdt(y,t,I,g_ca):
    V = y[0]
    N = y[1]
    return (1/C)*(I-g_l*(V-V_l)-g_ca*M_inf(V)*(V-V_ca)-g_k*N*(V-V_k))

def dydt(y,t,I,g_ca):
    return [dVdt(y,t,I,g_ca),dNdt(y,t)]

t = np.linspace(0,200,1000)
V = np.array([odeint(dydt,[V0,N_inf(V0)],t,args=i) for i in params])
V2 = np.array([odeint(dydt,[V0,N_inf(V0)],t,args=i) for i in params2])

fig,axs = plt.subplots(2,1)
for i in range(len(V)):
    axs[0].plot(t,V[i,:,0], label="I = "+str(params[i][0])+", g_Ca = "+str(params[i][1]))
    axs[1].plot(t,V2[i,:,0], label="I = "+str(params2[i][0])+", g_Ca = "+str(params2[i][1]))

axs[0].set_xlabel("time (ms)")
axs[0].set_ylabel("membrane voltage (mV)")
axs[1].set_xlabel("times (ms)")
axs[1].set_ylabel("membrane voltage (mV)")
axs[0].legend()
axs[1].legend()
axs[0].legend(bbox_to_anchor=(1, 1))
axs[1].legend(bbox_to_anchor=(1, 1))
fig.tight_layout()
plt.savefig("plot2.png")
plt.show()