#CHEN 40461: Chemical Separations for a Cleaner World Coursework

#Student 1: Aimir Faidi (11341038)
#Student 2: Maisarah Mohd Yusof (11356168)
#Student 3: Nyak Nyak Mazlan (11354748)

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.animation import FuncAnimation

#Column parameters 
L = 0.32                      #m
eps = 0.32
rho_p = 990.0                 #kg/m3

Rp = 1.0e-3                   #m

P = 100.0                     #kPa
T = 303.0                     #K

uin = 4.864e-3                #m/s
u_t = uin / eps
Dm = 7.481e-5                 #m2/s
tau = 3.0

Dp = Dm / tau                 #Effective diffusivity

DL = 0.7 * Dm + uin * Rp      #Axial dispersion coefficient

k = 15 * Dp / Rp**2           #Linear Driving Force (LDF) coefficient

R = 8.314

Psi = (
    (R * T / (P * 1000))
    * rho_p
    * ((1 - eps) / eps)
)

#Feed conditions
yN2_feed = 1.0        # Pure N2 feed

Nz = 50

z = np.linspace(0, L, Nz)

dz = z[1] - z[0]

#Simulation time 
t_end = 2000

t_eval = np.linspace(
    0,
    t_end,
    1000
)

steady_gas_rate_tolerance = 1e-7
steady_loading_rate_tolerance = 1e-7
equilibrium_end_time = 10000
breakthrough_limit = 0.05

#Romulus parameters from static isotherm fitting
qm_N2_rom = 2.5419
qm_O2_rom = 4.7049

K_N2_rom = 4.3499e-3
K_O2_rom = 3.4140e-4

#Remus parameters from static isotherm fitting
qm_N2_rem = 2.8344
qm_O2_rem = 6.0977

K_N2_rem = 9.8015e-4
K_O2_rem = 1.6875e-4

#Breakthrough Model 
def extended_langmuir(
    yN2,
    qm_N2,
    qm_O2,
    K_N2,
    K_O2,
):
    """Return N2 and O2 equilibrium loadings for the gas composition."""
    yO2 = 1.0 - yN2

    denom = (
        1.0
        + K_N2 * yN2 * P
        + K_O2 * yO2 * P
    )

    qN2_star = (
        qm_N2
        * K_N2
        * yN2
        * P
        / denom
    )

    qO2_star = (
        qm_O2
        * K_O2
        * yO2
        * P
        / denom
    )

    return qN2_star, qO2_star


def run_breakthrough(
    qm_N2,
    qm_O2,
    K_N2,
    K_O2,
):

    #Initial Bed Conditions, Pure Oxygen 
    yN2_0 = np.zeros(Nz)

    qN2_0 = np.zeros(Nz)

    qO2_initial = (
        qm_O2
        * (K_O2 * P)
        / (1 + K_O2 * P)
    )

    qO2_0 = np.full(Nz, qO2_initial)

    Y0 = np.concatenate((yN2_0, qN2_0, qO2_0))

    def adsorption_column(_, state):
        yN2 = state[:Nz]
        qN2 = state[Nz:2 * Nz]
        qO2 = state[2 * Nz:]

        qN2_star, qO2_star = extended_langmuir(
            yN2,
            qm_N2,
            qm_O2,
            K_N2,
            K_O2
        )

        dyN2 = np.zeros(Nz)
        dqN2 = k * (qN2_star - qN2)
        dqO2 = k * (qO2_star - qO2)

        interior = slice(1, -1)
        d2yN2_dz2 = (
            yN2[2:] - 2 * yN2[1:-1] + yN2[:-2]
        ) / dz**2
        dyN2_dz = (yN2[1:-1] - yN2[:-2]) / dz
        dyN2[interior] = (
            DL * d2yN2_dz2
            - u_t * dyN2_dz
            - Psi * dqN2[interior]
        )

        # Danckwerts inlet condition and zero-gradient outlet condition.
        dyN2_dz_in = u_t * (yN2[0] - yN2_feed) / DL
        d2yN2_dz2_in = (
            2 * (yN2[1] - yN2[0]) / dz**2
            - 2 * dyN2_dz_in / dz
        )
        dyN2[0] = (
            DL * d2yN2_dz2_in
            - u_t * dyN2_dz_in
            - Psi * dqN2[0]
        )

        d2yN2_dz2_out = 2 * (yN2[-2] - yN2[-1]) / dz**2
        dyN2[-1] = DL * d2yN2_dz2_out - Psi * dqN2[-1]

        return np.concatenate((dyN2, dqN2, dqO2))

    #Solve the ODEs system 
    sol = solve_ivp(
        adsorption_column,
        (0, t_end),
        Y0,
        method='BDF',
        t_eval=t_eval,
        atol=1e-8,
        rtol=1e-6
    )

    if not sol.success:
        raise RuntimeError(
            f"Column simulation failed: {sol.message}"
        )

    #Outlet concentrations
    yN2_out = sol.y[Nz-1, :]

    yO2_out = 1.0 - yN2_out

    final_state = sol.y[:, -1]
    equilibrium_time = sol.t[-1]
    final_rates = adsorption_column(equilibrium_time, final_state)

    while (
        (
            np.max(np.abs(final_rates[0:Nz])) > steady_gas_rate_tolerance
            or np.max(np.abs(final_rates[Nz:]))
            > steady_loading_rate_tolerance
        )
        and equilibrium_time < equilibrium_end_time
    ):
        next_time = min(
            equilibrium_time + t_end,
            equilibrium_end_time
        )

        equilibrium_sol = solve_ivp(
            adsorption_column,
            (equilibrium_time, next_time),
            final_state,
            method='BDF',
            t_eval=[next_time],
            atol=1e-8,
            rtol=1e-6
        )

        if not equilibrium_sol.success:
            raise RuntimeError(
                f"Equilibrium extension failed: {equilibrium_sol.message}"
            )

        equilibrium_time = equilibrium_sol.t[-1]
        final_state = equilibrium_sol.y[:, -1]
        final_rates = adsorption_column(equilibrium_time, final_state)

    yN2_final = final_state[0:Nz]
    qN2_final = final_state[Nz:2*Nz]
    qO2_final = final_state[2*Nz:3*Nz]

    qN2_star_final, qO2_star_final = extended_langmuir(
        yN2_final,
        qm_N2,
        qm_O2,
        K_N2,
        K_O2
    )

    max_gas_rate = np.max(np.abs(final_rates[0:Nz]))
    max_solid_rate = np.max(np.abs(final_rates[Nz:]))
    max_loading_error = max(
        np.max(np.abs(qN2_final - qN2_star_final)),
        np.max(np.abs(qO2_final - qO2_star_final))
    )

    print(
        f"Final-state check at t = {equilibrium_time:.1f} s: "
        f"max |dyN2/dt| = {max_gas_rate:.3e} 1/s, "
        f"max |dq/dt| = {max_solid_rate:.3e}, "
        f"max |q - q*| = {max_loading_error:.3e}"
    )

    if (
        max_gas_rate <= steady_gas_rate_tolerance
        and max_solid_rate <= steady_loading_rate_tolerance
    ):
        print("Steady-state rate tolerance met.")
    else:
        print(
            "Steady-state rate tolerance not met; "
            "increase t_end before treating this as steady state."
        )

    #Breakthrough Limit (5% N2 in the outlet stream)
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
        sol,
        yN2_out,
        yO2_out,
        yN2_final,
        qN2_final,
        qO2_final
    )

#Romulus Simulation
(
    sol_rom,
    yN2_rom,
    yO2_rom,
    yN2_rom_final,
    qN2_rom_final,
    qO2_rom_final
) = run_breakthrough(
    qm_N2_rom,
    qm_O2_rom,
    K_N2_rom,
    K_O2_rom
)

#Remus Simulation
(
    sol_rem,
    yN2_rem,
    yO2_rem,
    yN2_rem_final,
    qN2_rem_final,
    qO2_rem_final
) = run_breakthrough(
    qm_N2_rem,
    qm_O2_rem,
    K_N2_rem,
    K_O2_rem
)

#Plot Results
plt.figure(figsize=(10, 6))

#Romulus Plot Line Settings
plt.plot(
    sol_rom.t,
    yN2_rom,
    color='blue',
    linestyle='--',
    linewidth=2,
    label='Romulus N₂'
)

plt.plot(
    sol_rom.t,
    yO2_rom,
    color='green',
    linestyle='--',
    linewidth=2,
    label='Romulus O₂'
)

#Remus Plot Line Settings
plt.plot(
    sol_rem.t,
    yN2_rem,
    color='blue',
    linewidth=2,
    label='Remus N₂'
)

plt.plot(
    sol_rem.t,
    yO2_rem,
    color='green',
    linewidth=2,
    label='Remus O₂'
)

#Breakthrough Limit Line 0.05 mol fraction N2
plt.axhline(
    y=breakthrough_limit,
    color='red',
    linestyle=':',
    linewidth=2,
    label=f'{breakthrough_limit:.0%} N₂ breakthrough'
)

plt.xlabel('Time (s)')
plt.ylabel('Outlet mole fraction, y')

plt.title(
    'The outlet mole fractions of N₂ and O₂ for Romulus and Remus'
)

plt.xlim(left=0)
plt.ylim(0, 1.05)

plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()

#Adsorption Equilibirum Isotherms
yN2_isotherm = np.linspace(0.0, 1.0, 201)

qN2_rom_isotherm, qO2_rom_isotherm = extended_langmuir(
    yN2_isotherm,
    qm_N2_rom,
    qm_O2_rom,
    K_N2_rom,
    K_O2_rom
)

qN2_rem_isotherm, qO2_rem_isotherm = extended_langmuir(
    yN2_isotherm,
    qm_N2_rem,
    qm_O2_rem,
    K_N2_rem,
    K_O2_rem
)

plt.figure(figsize=(10, 6))
plt.plot(
    yN2_isotherm,
    qN2_rom_isotherm,
    color='blue',
    linestyle='-',
    label='Romulus N₂'
)
plt.plot(
    yN2_isotherm,
    qO2_rom_isotherm,
    color='green',
    linestyle='-',
    label='Romulus O₂'
)
plt.plot(
    yN2_isotherm,
    qN2_rem_isotherm,
    color='blue',
    linestyle='--',
    label='Remus N₂'
)
plt.plot(
    yN2_isotherm,
    qO2_rem_isotherm,
    color='green',
    linestyle='--',
    label='Remus O₂'
)
plt.xlabel('Gas-phase N₂ mole fraction, yN₂')
plt.ylabel('Equilibrium loading, q*')
plt.title(f'Extended Langmuir equilibrium isotherms at P = {P:g} kPa')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

times_to_show = (200, 500, 1000, 1500)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)

for axis, solution, material in zip(
    axes,
    (sol_rom, sol_rem),
    ('Romulus', 'Remus')
):
    for target_time in times_to_show:
        index = np.argmin(np.abs(solution.t - target_time))
        axis.plot(
            z,
            solution.y[:Nz, index],
            linewidth=2,
            label=f'{target_time} s'
        )

    axis.set_title(f'{material} Mass Transfer Zone (MTZ) Evolution')
    axis.set_xlabel('Axial position (m)')
    axis.set_ylabel('N₂ mole fraction')
    axis.grid(True)
    axis.legend()

plt.tight_layout()
plt.show()

#LONG-TIME FLOWING-COLUMN PROFILES
column_results = [
    (
        'Romulus',
        yN2_rom_final,
        qN2_rom_final,
        qO2_rom_final,
        qm_N2_rom,
        qm_O2_rom,
        K_N2_rom,
        K_O2_rom
    ),
    (
        'Remus',
        yN2_rem_final,
        qN2_rem_final,
        qO2_rem_final,
        qm_N2_rem,
        qm_O2_rem,
        K_N2_rem,
        K_O2_rem
    )
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for column_index, result in enumerate(column_results):
    (
        name,
        yN2_final,
        qN2_final,
        qO2_final,
        qm_N2,
        qm_O2,
        K_N2,
        K_O2
    ) = result

    qN2_star_final, qO2_star_final = extended_langmuir(
        yN2_final,
        qm_N2,
        qm_O2,
        K_N2,
        K_O2
    )

    gas_axis = axes[0, column_index]
    gas_axis.plot(z, yN2_final, color='blue', label='N₂')
    gas_axis.plot(z, 1.0 - yN2_final, color='green', label='O₂')
    gas_axis.set_title(f'{name}: final gas composition')
    gas_axis.set_xlabel('Axial position, z (m)')
    gas_axis.set_ylabel('Gas mole fraction')
    gas_axis.set_ylim(0, 1.05)
    gas_axis.grid(True)
    gas_axis.legend()

    loading_axis = axes[1, column_index]
    loading_axis.plot(
        z,
        qN2_final,
        color='blue',
        linestyle='-',
        label='N₂ actual'
    )
    loading_axis.plot(
        z,
        qN2_star_final,
        color='blue',
        linestyle='--',
        label='N₂ isotherm q*'
    )
    loading_axis.plot(
        z,
        qO2_final,
        color='green',
        linestyle='-',
        label='O₂ actual'
    )
    loading_axis.plot(
        z,
        qO2_star_final,
        color='green',
        linestyle='--',
        label='O₂ isotherm q*'
    )
    loading_axis.set_title(f'{name}: solid loading vs local q*')
    loading_axis.set_xlabel('Axial position, z (m)')
    loading_axis.set_ylabel('Solid loading, q')
    loading_axis.grid(True)
    loading_axis.legend()

fig.suptitle('Long-time flowing-column state and local adsorption equilibrium')
fig.tight_layout()
plt.show()

rom_idx = np.where(
    yN2_rom >= breakthrough_limit
)[0][0]

rem_idx = np.where(
    yN2_rem >= breakthrough_limit
)[0][0]

plt.figure(figsize=(8, 5))

plt.plot(
    z,
    sol_rom.y[0:Nz, rom_idx],
    linewidth=3,
    label='Romulus'
)

plt.plot(
    z,
    sol_rem.y[0:Nz, rem_idx],
    linewidth=3,
    label='Remus'
)

plt.xlabel(
    'Axial Position (m)'
)

plt.ylabel(
    'N₂ Mole Fraction'
)

plt.title(
    'Mass Transfer Zone (MTZ) at 5% Breakthrough'
)

plt.grid(True)
plt.legend()
plt.show()

fig, ax = plt.subplots(
    figsize=(8, 5)
)

line, = ax.plot(
    [],
    [],
    lw=3
)

ax.set_xlim(
    0,
    L
)

ax.set_ylim(
    0,
    1.05
)

ax.set_xlabel(
    'Axial Position (m)'
)

ax.set_ylabel(
    'N₂ Mole Fraction'
)

ax.set_title(
    'Mass Transfer Zone (MTZ) Evolution for Romulus at equilibrium'
)

ax.grid(True)

def update(frame):

    line.set_data(
        z,
        sol_rom.y[0:Nz, frame]
    )

    ax.set_title(
        f'Time = {sol_rom.t[frame]:.1f} s'
    )

    return line,


ani = FuncAnimation(
    fig,
    update,
    frames=len(sol_rom.t),
    interval=30,
    blit=True
)

plt.show()

ani.save(
    'romulus_mtz.gif',
    writer='pillow',
    fps=20
)
