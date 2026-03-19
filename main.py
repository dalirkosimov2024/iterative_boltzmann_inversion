import numpy as np
from numpy import sqrt, exp, pi
import matplotlib.pyplot as plt
import datetime
import subprocess
import os 

def writeup(filename, b, Z, rmse):
        with open(filename, "a") as f:
            f.write(f"{b} {Z} {rmse}\n")

def ibi(r, r_target, g_target, md_runner, v_init, kT=0.43, n_iter=40, alpha=0.1, g_floor=1e-8):
    r = np.asarray(r, dtype=float)
    r_target = np.asarray(r_target, dtype=float)
    g_target = np.asarray(g_target, dtype=float)
    v = np.asarray(v_init, dtype=float).copy()

    # interpolate target RDF onto working grid r
    g_target_interp = np.interp(r, r_target, g_target)

   


    for i in range(n_iter):
        # compute force from current potential
        F = -np.gradient(v, r)

        # run MD and read simulated RDF
        r_sim, g_sim = md_runner(r, v, F)

        # interpolate simulated RDF onto working grid r
        g_sim_interp = np.interp(r, r_sim, g_sim)

        # safe clipping
        g_sim_safe = np.clip(g_sim_interp, g_floor, None)
        g_target_safe = np.clip(g_target_interp, g_floor, None)

        # IBI update
        dv = kT * np.log(g_sim_safe / g_target_safe)
        v = v + alpha * dv

        # error
        err = np.sqrt(np.mean((g_sim_interp - g_target_interp) ** 2))
        print(f"iter {i+1}: rms error = {err:.6e}")

        # plot every iteration
        if (i+1) % 5 == 0:
            filename="gr_arrays.txt"
            with open(filename, "a") as f:
                for ri, gi in zip(r, g_sim_interp):
                    f.write(f"{ri} {gi}\n")

            plt.plot(r, g_sim_interp, alpha=0.4,label=f"iter {i+1}, err = {round(err,3)}")


            plt.plot(r, g_target_interp, "k--", linewidth=2)
            plt.xlabel("r")
            plt.ylabel("g(r)")
            plt.title("RDF convergence")
            plt.legend()
            plt.ylim(0,1.25)



            print(g_target_interp)

            plt.tight_layout()
    plt.savefig("rdf_conv.png")
   

    return v


def yukawa_SRR(r, Z, kappa, b, Z_C = 7, A = 14.400778):
    return (A*Z**2)/ r * exp(-kappa * r) + (Z_C**2 - Z**2)*A/r * exp(-b*r)

def initial_guess_from_gr(r, b=6.97, Z = 0.455):
#b = 1.323 #A-1
        A = 14.400778
        T_e = 5000 #K
        e = 1 # normalised
        n_i = 0.12755 # A ^-3
        n_e = Z*n_i
        r_bohr = 0.529177210903 # A
        r_s = (3/(4 * pi * n_e))**(1/3) / r_bohr # from Gianluca
        eps0 =  e**2 / (4*pi*A) # from simple rearraning
        k_B = 8.617333262e-5 # metal units 

        E_F = 3.80998* (3*pi**2* n_e ) ** (2/3) # constant comes from conversion of hbar^2/2me into metal units
        T_F = E_F / k_B
        T_q = T_F / (1.3251 - 0.1779 * sqrt(r_s)) 
        T_eff = (T_e **2 + T_q **2)**0.5 # from Gianluca

        k_PW = sqrt( (e**2 * n_e) / (eps0 * k_B * T_eff)) # Perrot Dharma-Wardana (finite temperature mapping)

        r_array = r

        PW_SRR_array = np.array([])

        for r in r_array:
            PW_SRR = yukawa_SRR(r, Z, k_PW,b)
            
            PW_SRR_array= np.append(PW_SRR_array, PW_SRR)
        
    

        return PW_SRR_array


def dat_reader(filename):
    data = np.loadtxt(filename, usecols=(0, 1))
    r = data[:, 0]
    g_r = data[:, 1]
    label = "QMD (Hu et al. 2014)"
    return r, g_r, label


def potential_writer(r, V, F, filename="veff.table"):
    with open(filename, "w") as f:
        f.write(f"#  {datetime.datetime.now()} \n")
        f.write("MY_POTENTIAL\n")
        f.write(f"N {len(r)} R {r[0]:.6f} {r[-1]:.6f}\n\n")

        for i in range(len(r)):
            f.write(f"{i+1} {r[i]:.8f} {V[i]:.8f} {F[i]:.8f}\n")

def run_lammps():
    subprocess.run([
        "lmp",
        "-in", "test.in",
        "-var", "rdf_file", "rdf.rdf"
    ], check=True)


def run_lammps_viking():
        subprocess.run([
        "sbatch", "job.job"
    ], check=True)




import matplotlib.pyplot as plt
import re

def parse_chunk(chunk):
    lines = chunk.strip().split('\n')
    x, y = [], []

    for line in lines:
        if line.strip():
            parts = line.split()
            if len(parts) >= 2:
                x.append(float(parts[0]))
                y.append(float(parts[1]))

    return x, y


def gr_reader():
    filename = "gr_arrays.txt"
    # Read file
    with open(filename, 'r') as f:
        content = f.read().strip()

    # Split into chunks (robust to extra whitespace)
    chunks = re.split(r'\n\s*\n', content)

    if len(chunks) < 2:
        print("Not enough chunks to compare.")
        return

    # Get first and last chunk
    first_chunk = chunks[0]
    last_chunk = chunks[-1]

    # Parse both
    x1, y1 = parse_chunk(first_chunk)
    x2, y2 = parse_chunk(last_chunk)


    return x2, y2




def rdf_reader(filename="rdf.rdf"):
    current_x = []
    current_y = []

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            # timestep marker
            if len(parts) == 2:
                current_x = []
                current_y = []

            # data line
            elif len(parts) == 4:
                current_x.append(float(parts[1]))  # r
                current_y.append(float(parts[2]))  # g(r)

    r = np.array(current_x, dtype=float)
    g_r = np.array(current_y, dtype=float)
    label = "MD (Dalir)"

    return r, g_r, label


def md_rdf_generator(r, V, F):
    potential_writer(r, V, F)
    run_lammps_viking()
    r_md, g_r, label = rdf_reader(filename="rdf.rdf")
    return r_md, g_r


def reader():
    path = os.getcwd()
    g_cc_file = f"{path}/data/gr_C-C_5000K.dat"
    g_ch_file = f"{path}/data/gr_C-H_5000K.dat"
    g_hh_file = f"{path}/data/gr_H-H_5000K.dat"

    r_cc, g_cc, _ = dat_reader(g_cc_file)
    r_ch, g_ch, _ = dat_reader(g_ch_file)
    r_hh, g_hh, _ = dat_reader(g_hh_file)

    # assumes all three target RDFs are already on the same r-grid
    g_total = 0.25 * g_cc + 0.5 * g_ch + 0.25 * g_hh

    r_target = r_cc
    return r_target, g_total

def main():
    r_target, g_target = reader()

    # choose working grid; simplest is same as target grid
    r = r_target.copy()

    # initial guess
    r, v0 = potential_reader()

    v_final = ibi(
        r=r,
        r_target=r_target,
        g_target=g_target,
        md_runner=md_rdf_generator,
        v_init=v0
    )

    

    print(f"length: {len(v_final)}")
    print(v_final)

import matplotlib.pyplot as plt

def potential_reader(filename="init.table"):
    x = []
    y = []

    with open(filename, 'r') as f:
        for line in f:
            # Skip comments / header lines
            if line.strip().startswith('#') or not line.strip():
                continue

            parts = line.split()

            # Only process lines with numeric data (at least 4 columns)
            if len(parts) >= 4:
                try:
                    col2 = float(parts[1])
                    col3 = float(parts[2])

                    x.append(col2)
                    y.append(col3)
                except ValueError:
                    # Skip non-numeric lines like "MY_POTENTIAL"
                    continue

    return x, y

def plotter():
    r_target, gr_total = reader()
    x2, y2, label  = rdf_reader()
    x3, y3 = potential_reader()

    fig, ax1 = plt.subplots()

    ax1.plot(r_target, gr_total, label = "QMD g(r)")
    ax1.plot(x2,y2, label = "MD g(r), 40th iter")
    ax1.set_ylabel("g(r)")
    ax1.set_xlabel("r (Angstrom)")

    ax2 = ax1.twinx()
    ax2.plot(x3, y3, linestyle="--", color="red", label = r"$V_\text{eff}$(r)")
    ax2.set_ylim(-0.5,8)
    ax2.set_ylabel(r"$V_\text{eff}$(r) [eV]")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,loc='center right')
    plt.subplots_adjust(right=0.75)

    plt.title("MD fitting to QMD g(r) using iterative Boltzmann inversion")
    plt.tight_layout()
    plt.show()
    




if __name__ == "__main__":
    main()

