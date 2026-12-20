import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
#########################################
# Paramètres                            #
#########################################
m = 10000       # kg
I = 80000       # kg.m²
mf = 150        # kg
mr = 250        # kg

a = 3.0         # m
b = 2.0         # m

kf = 2e5        # N/m
kr = 4e5
ktf = 1e6
ktr = 2e6

cf = 1e4        # N.s/m
cr = 2e4


#########################################
# Matrices                              #
#########################################
# Matrice de masse
M = np.diag([m, I, mf, mr])

# Matrice des déformations
B = np.array([
    [1, a, -1, 0],
    [1, -b, 0, -1]
])

# Matrice de raideur
K = B.T @ np.diag([kf, kr]) @ B
K += np.diag([0, 0, ktf, ktr])

# Matrice d'amortissement
C = B.T @ np.diag([cf, cr]) @ B

#########################################
# Fonctions                             #
#########################################

# Force extérieure illustrative
def force(t):
    return np.array([
        15000 * np.exp(-t / 0.04),
        0,
        0,
        0
    ])

# Système différentiel
def f(t, y):

    q = y[:4]
    dq = y[4:]

    ddq = np.linalg.solve(
        M, force(t) - C @ dq - K @ q
    )

    return np.concatenate((dq, ddq))

# Conditions initiales
q0 = np.zeros(4)
dq0 = np.array([0.1, 0, 0, 0])

y0 = np.concatenate((q0, dq0))

# Résolution
t = np.linspace(0, 2, 2001)

sol = solve_ivp(
    f,
    [t[0], t[-1]],
    y0,
    t_eval=t,
    rtol=1e-8,
    atol=1e-10
)

# Récupération des résultats
z = sol.y[0]
theta = sol.y[1]
zf = sol.y[2]
zr = sol.y[3]

# Graphiques
plt.plot(sol.t, z, label="Avion")
plt.plot(sol.t, zf, label="Train avant")
plt.plot(sol.t, zr, label="Train arrière")

plt.xlabel("Temps (s)")
plt.ylabel("Déplacement (m)")
plt.legend()
plt.grid()
plt.show()

#########################################
# Mode Propre                           #
#########################################

# Mode Propre Eigh
lam, U = eigh(K, M)

omega = np.sqrt(lam)
frequences = omega / (2 * np.pi)

print("Pulsations :", omega)
print("Fréquences :", frequences)
print("Modes propres :", U)

# Mode Propre Analytique
alpha = U.T @ M @ q0
beta = (U.T @ M @ dq0) / omega

def solution_analytique(t):
    coefficients = (
        alpha * np.cos(omega * t)
        + beta * np.sin(omega * t)
    )
    return U @ coefficients

# Comparaison Solve IVP
def f_libre(t, y):
    q = y[:4]
    dq = y[4:]

    ddq = np.linalg.solve(M, -K @ q)

    return np.concatenate((dq, ddq))

sol_libre = solve_ivp(
    f_libre, [0, 2], y0,
    t_eval=t,
    rtol=1e-9,
    atol=1e-11
)

q_exact = np.array([
    solution_analytique(ti) for ti in t
]).T

erreur = np.max(
    np.abs(sol_libre.y[:4] - q_exact)
)

print("Erreur maximale :", erreur)

# Calcul energie dissipee

from scipy.integrate import trapezoid

dq = sol.y[4:]
ds = B @ dq

puissance = cf * ds[0]**2 + cr * ds[1]**2

Ed = trapezoid(puissance, sol.t)
print("Énergie dissipée :", Ed, "J")


C = B.T @ np.diag([cf, cr]) @ B
