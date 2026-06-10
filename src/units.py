import numpy as np

G_CGS = 6.67430e-8
MSUN = 1.98847e33
PC = 3.085677581e18
YEAR = 365.25 * 24 * 3600

def make_units(M_msun=1e5, R_pc=1.0):
    M_unit_g = M_msun * MSUN
    R_unit_cm = R_pc * PC

    T_unit_s = np.sqrt(R_unit_cm**3 / (G_CGS * M_unit_g))
    V_unit_cm_s = R_unit_cm / T_unit_s

    return {
        "M_msun": M_msun,
        "R_pc": R_pc,
        "M_unit_g": M_unit_g,
        "R_unit_cm": R_unit_cm,
        "T_unit_s": T_unit_s,
        "T_unit_yr": T_unit_s / YEAR,
        "V_unit_cm_s": V_unit_cm_s,
        "V_unit_km_s": V_unit_cm_s / 1e5,
    }

def convert_outputs(stats, units, dt, n_steps):
    return {
        "f_bound": stats["f_bound"],
        "sigma_v_code": stats["sigma_v"],
        "sigma_v_km_s": stats["sigma_v"] * units["V_unit_km_s"],
        "r_h_code": stats["r_h"],
        "r_h_pc": stats["r_h"] * units["R_pc"],
        "time_code": dt * n_steps,
        "time_yr": dt * n_steps * units["T_unit_yr"],
        "time_myr": dt * n_steps * units["T_unit_yr"] / 1e6,
    }