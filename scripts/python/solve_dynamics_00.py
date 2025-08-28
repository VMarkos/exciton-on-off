import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

# Define the system parameters from the paper[cite: 748, 749, 1003].
T1 = 0.8  # ns, spontaneous emission relaxation time [cite: 748]
T2 = 0.3  # ns, dephasing relaxation time [cite: 748]
hbar_omega0 = 2.5  # eV, exciton state energy [cite: 748]
mu = (
    0.65 * 1.602176634e-19 * 1e-9
)  # C·m, dipole moment (converted from e·nm) [cite: 748]
epsilon_0 = 8.854187817e-12  # F/m, vacuum dielectric constant [cite: 748]
epsilon_env = epsilon_0  # environment dielectric constant [cite: 748]
epsilon_s = 6 * epsilon_0  # SQD dielectric constant [cite: 748]
alpha = 7.5e-9  # m, MNP radius [cite: 748]
R = 12e-9  # m, interparticle distance [cite: 843]

# Complex dielectric function for gold at omega = omega0[cite: 749].
epsilon_m = -2.27829 + 3.81264j
omega = hbar_omega0 / (1.054571817e-34)  # Convert eV to angular frequency in rad/s

# Calculate effective SQD dielectric constant[cite: 640].
epsilon_effS = (2 * epsilon_env + epsilon_s) / (3 * epsilon_env)

# Calculate Rabi frequency components.
s_o = 2  # for field parallel to the z-axis [cite: 641]
gamma_1 = (epsilon_m - epsilon_env) / (epsilon_m + 2 * epsilon_env)
mu_sq = mu**2

# Calculate the self-interaction parameter G[cite: 637].
# Using n=1 term for simplification as it's the dominant one.
# The full calculation for G would involve a summation as per the paper[cite: 639].
G = (
    (1 / (4 * np.pi * epsilon_env))
    * (2**2 * gamma_1 * alpha**3 * mu_sq)
    / ((1.054571817e-34) * epsilon_effS**2 * R ** (4))
)
GR = np.real(G)
GI = np.imag(G)


# --- Define the user-provided Rabi frequency function ---
def Omega(t):
    """
    Rabi frequency Omega(t) for a chirped Gaussian pulse.
    This is a user-provided function, as requested.
    The values for Theta, t_p, and phi(t) are simplified
    for this illustrative example.
    """
    pulse_area = 2 * np.pi  # Example pulse area
    tau_0 = 1e-12  # s, initial pulse duration [cite: 750]
    t_p = np.sqrt(
        tau_0**2 + (1**2) / tau_0**2
    )  # using a=1 for illustration [cite: 701]
    t_0 = 5e-12  # s, pulse center [cite: 706]

    E0_amp = (pulse_area * 1.054571817e-34 * epsilon_effS) / (
        mu * np.sqrt(2 * np.pi * tau_0 * t_p)
    )

    # The paper defines Omega(t) = Omega_0 * f(t), where f(t) is the Gaussian envelope.
    f_t = np.exp(-((t - t_0) ** 2) / (2 * t_p**2))

    # Calculate the Rabi frequency amplitude, ignoring the MNP-induced field for simplicity
    # since we're using a user-defined function.
    omega_0_amp = (mu * E0_amp) / (1.054571817e-34 * epsilon_effS)

    # Linear chirp phase
    a = 1e-24  # Example chirp constant (a > 0 for positive chirp)
    c = a / (a**2 + tau_0**4)  # chirp rate [cite: 705]
    phi_t = c * (t - t_0)  # [cite: 704]

    # The document defines Omega(t) = |Omega(t)| * exp(i*beta)[cite: 644].
    # For a linearly polarized field, the phase beta is usually constant.
    # We will use the simplified form for now.
    return omega_0_amp * f_t


# --- Define the ODE system ---
def coupled_sqd_mnp_system(t, y, pbar, state):
    last_t, dt = state
    time.sleep(0.1)
    n = int((t - last_t) / dt)
    pbar.update(n)
    state[0] = last_t + dt * n
    """
    The nonlinear density matrix equations for the SQD-MNP system.
    y[0]: Delta(t)
    y[1]: real part of sigma(t)
    y[2]: imaginary part of sigma(t)
    """
    delta = y[0]
    sigma = y[1] + 1j * y[2]

    # Time-dependent Rabi frequency
    omega_t = Omega(t)

    # The paper's equations (1a) and (1b) with relaxation terms added.
    # These are derived using the density matrix methodology[cite: 620].
    d_delta = (
        1j * omega_t.conjugate() * sigma
        - 1j * omega_t * sigma.conjugate()
        + 4 * GI * sigma * sigma.conjugate()
        - (delta - (-1)) / T1
    )
    d_sigma = (
        -1j * sigma / T2
        + 1j * (0) * sigma
        + 1j * (omega_t / 2) * delta
        + 1j * G * delta * sigma
    )

    # Add detuning and phase term from equation 1b[cite: 623].
    detuning = 0  # Assume zero detuning as in the paper's example analysis [cite: 713]
    # chirp rate c is defined above in Omega function
    a = 1e-24
    tau_0 = 1e-12
    chirp_rate = a / (a**2 + tau_0**4)
    d_sigma += 1j * (detuning + chirp_rate) * sigma

    # Return the real and imaginary parts of the derivatives
    return [d_delta.real, d_sigma.real, d_sigma.imag]


# Set initial conditions.
# Delta(0) = 1 (ground state population)
# sigma(0) = 0 (coherence is zero)
y0 = [1.0, 0.0, 0.0]

# Time span for the simulation (based on pulse duration).
t_span = (0, 10e-12)  # 10 ps

# Solve the ODE system.
with tqdm(total=1000) as pbar:
    sol = solve_ivp(
        coupled_sqd_mnp_system,
        t_span,
        y0,
        dense_output=True,
        rtol=1e-6,
        atol=1e-9,
        args=[pbar, [t_span[0], (t_span[1] - t_span[0]) / 1000]],
    )

# Extract the results.
t = sol.t
delta = sol.y[0, :]
sigma_re = sol.y[1, :]
sigma_im = sol.y[2, :]

# Calculate final exciton population.
final_exciton_population = (1 - delta) / 2
rho11 = (1 - delta) / 2

# Plot the results.
plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

# Plot population difference
ax1.plot(t * 1e12, delta, label="$\\Delta(t)$", color="blue")
ax1.set_xlabel("Time (ps)")
ax1.set_ylabel("Population Difference")
ax1.set_title("Population Difference vs. Time")
ax1.legend()

# Plot final exciton population
ax2.plot(t * 1e12, rho11, label="$\\rho_{11}(t)$", color="red")
ax2.set_xlabel("Time (ps)")
ax2.set_ylabel("Exciton Population")
ax2.set_title("Exciton Population vs. Time")
ax2.legend()

plt.tight_layout()
plt.show()

# Print the final exciton population
print(f"Final exciton population at t = {t_span[1]*1e12:.2f} ps: {rho11[-1]:.4f}")
