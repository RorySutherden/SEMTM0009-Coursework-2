import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

I = 300
params = [2,4,7,10]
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

v = np.linspace(-50,50,1000)
n = np.linspace(0,1,1000)

V,N = np.meshgrid(v,n)
fig, axs = plt.subplots(2,2)

t = np.linspace(0,200,1000)
for i,ax in enumerate(axs.flatten()):
    Vsim = odeint(dydt,[V0,N_inf(V0)],t,args=(params[i],))
    ydot = dydt([V,N],0,params[i])
    Vdot = ydot[0]
    Ndot = ydot[1]
    ax.streamplot(V,N,Vdot,Ndot,minlength=0.05,maxlength=0.2)
    ax.plot(Vsim[:,0],Vsim[:,1],color="grey",label="g_ca="+str(params[i]))
    ax.contour(V,N,Vdot,levels=[0],colors="red")
    ax.contour(V,N,Ndot,levels=[0],colors="blue")
    ax.plot(0,0,color="red",label="dV/dt=0")
    ax.plot(0,0,color="blue",label="dN/dt=0")
    ax.set_xlabel("V(mV)")
    ax.set_ylabel("N")
    ax.legend()
fig.tight_layout()
plt.savefig("plot4.png")
plt.show()

