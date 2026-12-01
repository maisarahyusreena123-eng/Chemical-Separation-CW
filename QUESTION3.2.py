#CHEN 40461: Chemical Separations for a Cleaner World Coursework

#Student 1: Aimir Faidi (11341038)
#Student 2: Maisarah Mohd Yusof (11356168)
#Student 3: Nyak Nyak Mazlan (11354748)

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

#Column parameters 
L = 0.32                      # m
eps = 0.32
rho_p = 990.0                 # kg/m3

Rp = 1.0e-3                   # m

P = 100.0                     # kPa
T = 303.0                     # K

uin = 4.864e-3                # m/s

Dm = 7.481e-5                 # m2/s
tau = 3.0

Dp = Dm / tau #Effective diffusivity

DL = 0.7 * Dm + uin * Rp #Axial dispersion coefficient

u_t = uin / eps  #Interstitial velocity    

k = 15 * Dp / Rp**2 #Linear Driving Force (LDF) coefficient

R = 8.314

Psi = (
    (R * T / (P * 1000))
    * rho_p
    * ((1 - eps) / eps)
)

yN2_feed = 1.0 #Pure N2 feed

Nz = 50

z = np.linspace(0, L, Nz)

dz = z[1] - z[0]

t_end = 2000

t_eval = np.linspace(
    0,
    t_end,
    1000
)

#Romulus parameters from static isotherm fitting
n_N2_rom = 2.5419
n_O2_rom = 4.7049

K_N2_rom = 4.3499e-3
K_O2_rom = 3.4140e-4

#Remus parameters from static isotherm fitting
n_N2_rem = 2.8344
n_O2_rem = 6.0977  

K_N2_rem = 9.8015e-04 
K_O2_rem = 1.6875e-04 

#Breakthrough Model
def run_breakthrough(
    n_N2,
    n_O2,
    K_N2,
    K_O2
):

    yN2_0 = np.zeros(Nz)

    qN2_0 = np.zeros(Nz)

    qO2_initial = (
        n_O2
        * (K_O2 * P)
        / (1 + K_O2 * P)
    )

    qO2_0 = np.ones(Nz) * qO2_initial

    Y0 = np.concatenate([
        yN2_0,
        qN2_0,
        qO2_0
    ])

    def adsorption_column(t, Y):

        yN2 = Y[0:Nz]

        qN2 = Y[Nz:2*Nz]

        qO2 = Y[2*Nz:3*Nz]

        yO2 = 1.0 - yN2

        dyN2 = np.zeros(Nz)

        dqN2 = np.zeros(Nz)

        dqO2 = np.zeros(Nz)

        denom = (
            1.0
            + K_N2 * yN2 * P
            + K_O2 * yO2 * P
        )

        qN2_star = (
            n_N2
            * K_N2
            * yN2
            * P
            / denom
        )

        qO2_star = (
            n_O2
            * K_O2
            * yO2
            * P
            / denom
        )

#Linear Driving Force kinetics
        dqN2[:] = k * (qN2_star - qN2)

        dqO2[:] = k * (qO2_star - qO2)

        for i in range(1, Nz-1):

            d2yN2 = (
                yN2[i+1]
                - 2*yN2[i]
                + yN2[i-1]
            ) / dz**2

            dyN2_dz = (
                yN2[i]
                - yN2[i-1]
            ) / dz

            dyN2[i] = (
                DL * d2yN2
                - u_t * dyN2_dz
                - Psi * dqN2[i]
            )

        #Inlet Boundary Conditions 
        dyN2[0] = (
            DL * (yN2[1] - yN2[0]) / dz
            - u_t * (yN2[0] - yN2_feed)
        )

        #Outlet Boundary Conditions
        dyN2[-1] = dyN2[-2]

        return np.concatenate([
            dyN2,
            dqN2,
            dqO2
        ])

    sol = solve_ivp(
        adsorption_column,
        (0, t_end),
        Y0,
        method='BDF',
        t_eval=t_eval,
        atol=1e-8,
        rtol=1e-6
    )

    #Outlet Concentrations
    yN2_out = sol.y[Nz-1, :]

    yO2_out = 1.0 - yN2_out

    #Breakthrough Limit (5% N2 in the outlet stream)
    breakthrough_limit = 0.05

    idx = np.where(
        yN2_out >= breakthrough_limit
    )[0]

    if len(idx) > 0:

        breakthrough_time = np.interp(breakthrough_limit, yN2_out, sol.t)

        print(
            f"Breakthrough Time = "
            f"{breakthrough_time:.2f} s"
        )

    else:

        print(
            "No breakthrough detected."
        )

    return (
        sol.t,
        yN2_out,
        yO2_out
    )

#Romulus Simulation
(
    t_rom,
    yN2_rom,
    yO2_rom
) = run_breakthrough(
    n_N2_rom,
    n_O2_rom,
    K_N2_rom,
    K_O2_rom
)

#Remus Simulation
(
    t_rem,
    yN2_rem,
    yO2_rem
) = run_breakthrough(
    n_N2_rem,
    n_O2_rem,
    K_N2_rem,
    K_O2_rem
)

plt.figure(figsize=(10, 6)) 

#Romulus Plot Line Settings
plt.plot(
    t_rom,
    yN2_rom,
    color='blue',
    linestyle='--',
    linewidth=2,
    label='Romulus N₂'
)

plt.plot(
    t_rom,
    yO2_rom,
    color='green',
    linestyle='--',
    linewidth=2,
    label='Romulus O₂'
)

#Remus Plot Line Settings
plt.plot(
    t_rem,
    yN2_rem,
    color='blue',
    linewidth=2,
    label='Remus N₂'
)

plt.plot(
    t_rem,
    yO2_rem,
    color='green',
    linewidth=2,
    label='Remus O₂'
)

#Breakthrough Limit Line 0.05 mol fraction N2
plt.axhline(
    y=0.05,
    color='red',
    linestyle=':',
    linewidth=2,
    label='5% N₂ breakthrough'
)

plt.xlabel('Time (s)')
plt.ylabel('Outlet mole fraction, y (%)')

plt.title(
    'The outlet mole fractions of N₂ and O₂ for Romulus and Remus'
)
#Romulus breakthrough marker
t_break_rom = np.interp(0.05, yN2_rom, t_rom)
plt.text(
    t_break_rom,
    0.08,
    f'{t_break_rom:.1f} s',
    ha='center',
    fontsize=10
)

# Remus breakthrough marker
t_break_rem = np.interp(0.05, yN2_rem, t_rem)
plt.vlines(
    x=t_break_rem,
    ymin=0,
    ymax=0.05,
    color='black',
    linestyle='--',
    linewidth=1.5,
    label='Breakthrough time'
)

plt.scatter(t_break_rem, 0.05, color='black', zorder=5)

plt.text(
    t_break_rem,
    0.08,
    f'{t_break_rem:.1f} s',
    ha='center',
    fontsize=10
)

plt.vlines(
    x=t_break_rom,
    ymin=0,
    ymax=0.05,
    color='black',
    linestyle='--',
    linewidth=1.5
)

plt.scatter(t_break_rom, 0.05, color='black', zorder=5)

plt.xlim(left=0)
plt.ylim(0, 1.05)

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()
