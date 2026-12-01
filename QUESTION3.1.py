#CHEN 40461: Chemical Separations for a Cleaner World Coursework

#Student 1: Aimir Faidi (11341038)
#Student 2: Maisarah Mohd Yusof (11356168)
#Student 3: Nyak Nyak Mazlan (11354748)

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

#Experimental data for Romulus 
P_rom_N2 = (
    np.array([
        0.000,
        2026.500,
        3039.750,
        4053.000,
        6079.500,
        8106.000,
        61909.575,
        111356.175,
        173265.750,
        247435.650,
        321706.875,
        395978.100,
        470148.000,
        544419.225,
        618690.450,
    ])
    / 1000.0
)
q_rom_N2 = np.array([
    0.000,
    0.025,
    0.038,
    0.053,
    0.079,
    0.108,
    0.562,
    0.835,
    1.082,
    1.295,
    1.482,
    1.597,
    1.714,
    1.795,
    1.861,
])

P_rom_O2 = (
    np.array([
        0.000,
        8106.000,
        20265.000,
        247435.650,
        371153.475,
        494871.300,
        618690.450,
    ])
    / 1000.0
)
q_rom_O2 = np.array([0.000, 0.015, 0.035, 0.366, 0.521, 0.693, 0.815])

#Experimental data for Remus
P_rem_N2 = (
    np.array([
        0,
        63400,
        88700,
        117500,
        162500,
        208500,
        303800,
        427000,
        609500,
        776600,
        919000,
    ])
    / 1000.0
)
q_rem_N2 = np.array([
    0.000,
    0.1674,
    0.2300,
    0.2994,
    0.3934,
    0.4848,
    0.6450,
    0.8280,
    1.0588,
    1.2249,
    1.3472,
])

P_rem_O2 = (
    np.array([
        0,
        33200,
        61300,
        96100,
        143200,
        214800,
        355900,
        548200,
        747900,
        859000,
        931700,
    ])
    / 1000.0
)
q_rem_O2 = np.array([
    0.000,
    0.0372,
    0.0679,
    0.1022,
    0.1504,
    0.2138,
    0.3455,
    0.5089,
    0.6830,
    0.7679,
    0.8348,
])


#Investigation of adsorption isotherms models
def langmuir(P, qm, b):
    return (qm * b * P) / (1 + b * P)


def freundlich(P, Kf, n):
    return Kf * (P ** (1.0 / n))


def calc_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)


def calc_residual_metrics(y_true, y_pred, parameter_count):
    residuals = y_true - y_pred
    residual_sd = np.sqrt(
        np.sum(residuals**2) / (len(residuals) - parameter_count)
    )
    return (
        np.mean(residuals),
        np.mean(np.abs(residuals)),
        np.sqrt(np.mean(residuals**2)),
        residual_sd,
    )


datasets = [
    ("Romulus - N2", P_rom_N2, q_rom_N2, "tab:blue", "o"),
    ("Romulus - O2", P_rom_O2, q_rom_O2, "tab:cyan", "s"),
    ("Remus - N2", P_rem_N2, q_rem_N2, "tab:red", "^"),
    ("Remus - O2", P_rem_O2, q_rem_O2, "tab:orange", "D"),
]

print(
    f"{'Dataset':<15} | {'Langmuir qm':<12} | {'Langmuir b (kPa^-1)':<19} |"
    f" {'R2 (Lang)':<10} | {'R2 (Freund)':<10}"
)
print("-" * 80)

fits = {}
for name, P, q, color, marker in datasets:
    popt_L, _ = curve_fit(langmuir, P, q, p0=[2.5, 1e-3], bounds=(0, np.inf))
    popt_F, _ = curve_fit(
        freundlich, P[1:], q[1:], p0=[1e-2, 1.5], bounds=(0, np.inf)
    )

    r2_L = calc_r2(q, langmuir(P, *popt_L))
    r2_F = calc_r2(q, freundlich(P, *popt_F))
    fits[name] = (popt_L, popt_F)

    print(
        f"{name:<15} | {popt_L[0]:<12.4f} | {popt_L[1]:<19.4e} | {r2_L:<10.5f} |"
        f" {r2_F:<10.5f}"
    )

print(
    "\nFit residual comparison on nonzero-pressure points "
    "(q_exp - q_fit; positive bias means underprediction):"
)
print(
    f"{'Dataset':<15} | {'Model':<10} | {'Bias':<10} | {'MAE':<10} |"
    f" {'RMSE':<10} | {'Residual SD':<12}"
)
print("-" * 85)
for name, P, q, color, marker in datasets:
    for model_name, model, parameters in (
        ("Langmuir", langmuir, fits[name][0]),
        ("Freundlich", freundlich, fits[name][1]),
    ):
        metrics = calc_residual_metrics(
            q[1:], model(P[1:], *parameters), len(parameters)
        )
        print(
            f"{name:<15} | {model_name:<10} | {metrics[0]:<10.5f} |"
            f" {metrics[1]:<10.5f} | {metrics[2]:<10.5f} | {metrics[3]:<12.5f}"
        )

# Compare N2/O2 capacity ratios over the pressure range shared by each material's data.
print("\nMaximum Langmuir N2/O2 capacity ratio over the common measured pressure range:")
print(f"{'Material':<12} | {'Pressure for maximum':<25} | {'Maximum q(N2)/q(O2)':<20}")
print("-" * 63)
for material in ("Romulus", "Remus"):
    qm_n2, b_n2 = fits[f"{material} - N2"][0]
    qm_o2, b_o2 = fits[f"{material} - O2"][0]
    max_common_pressure = min(
        np.max(P)
        for name, P, q, color, marker in datasets
        if name in (f"{material} - N2", f"{material} - O2")
    )

    if b_n2 > b_o2:
        pressure_label = "approaches 0+"
        max_ratio = (qm_n2 * b_n2) / (qm_o2 * b_o2)
    elif b_n2 < b_o2:
        pressure_label = f"{max_common_pressure:.3f} kPa"
        max_ratio = langmuir(max_common_pressure, qm_n2, b_n2) / langmuir(
            max_common_pressure, qm_o2, b_o2
        )
    else:
        pressure_label = "any pressure"
        max_ratio = qm_n2 / qm_o2

    print(f"{material:<12} | {pressure_label:<25} | {max_ratio:<20.4f}")
print("At P=0 both capacities are zero, so the reported low-pressure ratio is a limit.")

#Isotherm Plots 
fig, ax = plt.subplots(figsize=(10, 6))
model_styles = [
    ("Langmuir", langmuir, "--"),
    ("Freundlich", freundlich, ":"),
]

for name, P, q, color, marker in datasets:
    P_smooth = np.linspace(0, max(P), 200)
    fitted_params = fits[name]
    ax.scatter(
        P, q, color=color, marker=marker, label=f"{name} (Data)", zorder=3
    )
    for model_index, (model_name, model, line_style) in enumerate(model_styles):
        ax.plot(
            P_smooth,
            model(P_smooth, *fitted_params[model_index]),
            color=color,
            linestyle=line_style,
            alpha=0.8,
            label=f"{name} - {model_name}",
        )

fig.suptitle(
    "Adsorption Isotherms of N₂ and O₂ gases for Romulus and Remus from static measurements", y=0.92)
ax.set_xlabel("Partial Pressure, P [kPa]")
ax.set_ylabel("Adsorption Capacity, q [mol/kg]")
ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.04))
ax.grid(True, alpha=0.3)
fig.subplots_adjust(top=0.64)

fig, ax = plt.subplots(figsize=(10, 6))
for name, P, q, color, marker in datasets:
    P_nz, q_nz = P[1:], q[1:]  # Exclude P=0
    ax.scatter(
        P_nz, P_nz / q_nz, color=color, marker=marker, label=f"{name} (Data)"
    )
    m, c = np.polyfit(P_nz, P_nz / q_nz, 1)
    P_line = np.linspace(np.min(P_nz), np.max(P_nz), 200)
    ax.plot(
        P_line,
        m * P_line + c,
        color=color,
        linestyle="-",
        alpha=0.6,
        label=f"{name} (Linear fit)",
    )

fig.suptitle("Linearized Langmuir Isotherm", y=0.92)
ax.set_xlabel("Partial Pressure, P [kPa]")
ax.set_ylabel("P / q [kPa·kg/mol]")
ax.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.04))
ax.grid(True, alpha=0.3)
fig.subplots_adjust(top=0.64)

plt.show()
