from src.simulation import * 
from src.units import make_units,  convert_outputs
def summary_stat(positions, velocities, masses):
    """generate final outcome 
    
    Input is final positions, velocities, and masses after N-body simulation
    
    returns : 
    f_bound : fraction of mass 
    sigma_v : velocity dispersion
    r_h : half_mass radius """
    
    # define the center 
    r_cm = jnp.average(positions, axis=0, weights = masses)
    v_cm = jnp.average(velocities, axis=0, weights = masses)

    x = positions - r_cm # recentered
    v = velocities - v_cm 
    
    _, U_matrix= gravitational_potential(x, masses, G=1, eps2 =0 ) 
    
    U_i = jnp.sum(U_matrix, axis=1) + jnp.sum(U_matrix, axis=0)
    U_i = U_i/ masses 
    
    v2 = jnp.sum(v**2, axis=1)

    e_i = 0.5  * v2 + U_i 
    bound = e_i < 0
    n_bound = jnp.sum(bound)
    
    if n_bound > 0 : 
        f_bound = jnp.sum(masses[bound]) / jnp.sum(masses)
        xb = x[bound]
        vb = v[bound]
        mb = masses[bound]

        r_cm_b = jnp.average(xb, axis=0, weights=mb)
        v_cm_b = jnp.average(vb, axis=0, weights=mb)

        xb = xb - r_cm_b
        vb = vb - v_cm_b

        v2b = jnp.sum(vb**2, axis=1)
        sigma_v = jnp.sqrt(jnp.average(v2b, weights=mb) / 3.0)

        radii_b = jnp.linalg.norm(xb, axis=1)
        order = jnp.argsort(radii_b)
        sorted_r = radii_b[order]
        sorted_m = mb[order]
        cum_mass = jnp.cumsum(sorted_m)

        r_h = sorted_r[jnp.searchsorted(cum_mass, 0.5 * jnp.sum(mb))]
        # sigma_v = jnp.sqrt(jnp.average(v2[bound], weights=masses[bound]) / 3)

        # radii_b = jnp.linalg.norm(x[bound], axis=1)
        # masses_b = masses[bound]
        # order = jnp.argsort(radii_b)
        # sorted_r = radii_b[order]
        # sorted_m = masses_b[order]
        # cum_mass = jnp.cumsum(sorted_m)
        # r_h = sorted_r[jnp.searchsorted(cum_mass, 0.5 * jnp.sum(masses_b))]
    else : 
        print("e_i", e_i)
        print("bound", bound)
        print("n_bound", jnp.sum(bound))
        f_bound = 0.0
        sigma_v = jnp.nan
        r_h = jnp.nan     
    
    return {
        "f_bound": float(f_bound),
        "sigma_v": float(sigma_v),
        "r_h": float(r_h),
    }

def tiny_debug_set():
    return pd.DataFrame({
        "Q0": [0.70, 1.05, 1.35],
        "a": [0.8, 1.4, 1.1],
        "seed": [4301, 4302, 4303],
        "split": ["train", "validation", "test"],
    })

def simulation_driver(make_param, N, dt, n_steps, out_csv, G, eps_frac):
    rows = []

    for k, row in make_param.iterrows():
        run_id = f"run_{k:04d}"
        Q0 = row["Q0"]
        a = row["a"]
        seed = row["seed"]
        split = row["split"]

        eps =  a* eps_frac
        eps2 = eps**2
        # try:
        positions, velocities, masses = plummer_ic(
            Q0=Q0,
            a=a,
            N =N, 
        seed= seed, G=G)
        steps = jnp.arange(n_steps)
        initial_state = (positions, velocities, masses)
        final_positions, final_velocities, final_masses = run_simulation(
            initial_state,
            dt,
            steps,
            G, eps2
        )
        
        stats = summary_stat(
            final_positions,
            final_velocities,
            final_masses
        )
        units = make_units()
        stats_w_units = convert_outputs(stats, units, dt, n_steps)
        
        rows.append({
            "run_id": run_id,
            "Q0": Q0,
            "a": a,
            "seed" : seed,
            "split": split,
            "f_bound": stats["f_bound"],
            "sigma_v": stats["sigma_v"],
            "r_h": stats["r_h"],
            "sigma_v_km_s": stats_w_units["sigma_v_km_s"],
            "r_h_pc" :  stats_w_units["r_h_pc"],
            "time_code" : stats_w_units["time_code"],
            "time_yr": stats_w_units["time_yr"],
            "time_myr" : stats_w_units["time_myr"],
            "status": "ok",
        })

        # except Exception as e:
        #     rows.append({
        #         "run_id": run_id,
        #         "Q0": Q0,
        #         "a": a,
        #         "seed" : seed,
        #         "split": split,
        #         "f_bound": np.nan,
        #         "sigma_v": np.nan,
        #         "r_h": np.nan,
        #         "status": f"failed: {type(e).__name__}",
        #     })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    return df
