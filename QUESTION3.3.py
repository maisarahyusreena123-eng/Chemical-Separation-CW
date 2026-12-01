#CHEN 40461: Chemical Separations for a Cleaner World Coursework

#Student 1: Aimir Faidi (11341038)
#Student 2: Maisarah Mohd Yusof (11356168)
#Student 3: Nyak Nyak Mazlan (11354748)

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

#Column parameters 
eps = 0.32
rho_p = 990.0            #kg/m3

Rp = 1.0e-3              #m

T = 303.0                #K

Dm = 7.481e-5            #m2/s
tau = 3.0

Dp = Dm / tau            #Effective diffusivity

k = 15 * Dp / Rp**2      #Linear Driving Force (LDF) coefficient

R = 8.314

#Feed conditions
yN2_feed = 1.0           #Pure N2 feed

Nz = 50

#Simulation time
t_end = 3500

t_eval = np.linspace(
    0,
    t_end,
    1000
)

#Romulus parameters from static isotherm fitting
qm_N2_rom = 2.5419
qm_O2_rom = 4.7049

K_N2_rom = 4.3499e-3
K_O2_rom = 3.4140e-4

# Breakthrough Model
def run_breakthrough(
    qm_N2,
    qm_O2,
    K_N2,
    K_O2,
    *,
    length,
    pressure,
    inlet_velocity
):

    z = np.linspace(0, length, Nz)
    dz = z[1] - z[0]
    u_t = inlet_velocity / eps
    DL = 0.7 * Dm + inlet_velocity * Rp
    Psi = (
        (R * T / (pressure * 1000))
        * rho_p
        * ((1 - eps) / eps)
    )

    #Initial Bed Conditions
    yN2_0 = np.zeros(Nz)

    qN2_0 = np.zeros(Nz)

    qO2_initial = (
        qm_O2
        * (K_O2 * pressure)
        / (1 + K_O2 * pressure)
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
            + K_N2 * yN2 * pressure
            + K_O2 * yO2 * pressure
        )

        qN2_star = (
            qm_N2
            * K_N2
            * yN2
            * pressure
            / denom
        )

        qO2_star = (
            qm_O2
            * K_O2
            * yO2
            * pressure
            / denom
        )

        #LDF Kinetics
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

        # Inlet Boundary Conditions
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

    if not sol.success:
        raise RuntimeError(f"Breakthrough simulation failed: {sol.message}")

    #Outlet Concentration
    yN2_out = sol.y[Nz-1, :]

    return sol.t, yN2_out

#Sensitivity Analysis 
romulus_parameters = (
    qm_N2_rom,
    qm_O2_rom,
    K_N2_rom,
    K_O2_rom
)
base_length = 0.32
base_pressure = 100.0
base_inlet_velocity = 4.864e-3
breakthrough_limit = 0.05

sensitivity_cases = (
    (
        'Length sensitivity',
        [
            (f'L = {length:.2f} m', {'length': length})
            for length in (0.16, 0.32, 0.48, 0.64, 0.80)
        ]
    ),
    (
        'Pressure sensitivity',
        [
            (f'P = {pressure:g} kPa', {'pressure': pressure})
            for pressure in (50, 100, 200, 400, 800, 1000)
        ]
    ),
    (
        'Inlet velocity sensitivity',
        [
            (f'Uin = {velocity:.4g} m/s', {'inlet_velocity': velocity})
            for velocity in (6.08e-4, 1.216e-3, 2.432e-3, 9.728e-3, 1.9456e-2)
        ]
    )
)

for title, cases in sensitivity_cases:
    plt.figure(figsize=(10, 6))

    for label, changed_parameter in cases:
        parameters = {
            'length': base_length,
            'pressure': base_pressure,
            'inlet_velocity': base_inlet_velocity
        }
        parameters.update(changed_parameter)
        t, yN2 = run_breakthrough(
            *romulus_parameters,
            **parameters
        )
        plt.plot(t, yN2, linewidth=2, label=label)

        breakthrough_indices = np.where(yN2 >= breakthrough_limit)[0]
        if len(breakthrough_indices) > 0:
            breakthrough_time = np.interp(breakthrough_limit, yN2, t)
            print(
                f'{title} | {label}: '
                f'breakthrough time = {breakthrough_time:.2f} s '
                f'(yN2 = {breakthrough_limit:.0%})'
            )
        else:
            print(
                f'{title} | {label}: '
                f'breakthrough not reached by {t[-1]:.2f} s '
                f'(yN2 = {breakthrough_limit:.0%})'
            )

    plt.axhline(
        y=breakthrough_limit,
        color='red',
        linestyle=':',
        linewidth=2,
        label='5% N₂ breakthrough'
    )
    plt.xlabel('Time (s)')
    plt.ylabel('Outlet N₂ mole fraction, y')
    plt.title(f'Romulus N₂ breakthrough: {title}')
    plt.xlim(left=0)
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

plt.show()
