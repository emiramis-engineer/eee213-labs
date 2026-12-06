import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parameters
Vs = 5.0      # V
R = 1000.0    # Ohm
C = 0.001     # F
tau = R * C   # 1.0 s
t_end = 5.0   # s
V0 = 0.0      # V

def g(t, Vc):
    return (Vs - Vc) / tau

def exact_Vc(t):
    return Vs * (1.0 - np.exp(-t / tau))

def solve_euler(h):
    n = int(round(t_end / h))
    t = np.linspace(0, t_end, n + 1)
    V = np.zeros(n + 1)
    V[0] = V0
    for i in range(n):
        V[i + 1] = V[i] + h * g(t[i], V[i])
    return t, V

def solve_rk4(h):
    n = int(round(t_end / h))
    t = np.linspace(0, t_end, n + 1)
    V = np.zeros(n + 1)
    V[0] = V0
    for i in range(n):
        k1 = g(t[i], V[i])
        k2 = g(t[i] + 0.5 * h, V[i] + 0.5 * h * k1)
        k3 = g(t[i] + 0.5 * h, V[i] + 0.5 * h * k2)
        k4 = g(t[i] + h, V[i] + h * k3)
        V[i + 1] = V[i] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, V

# Step-size table at t = 5 s
V_exact_5 = exact_Vc(t_end)
V_exact_1 = exact_Vc(1.0)
print(f"Exact V_c(1 s) = {V_exact_1:.6f} V, Exact V_c(5 s) = {V_exact_5:.6f} V\n")
print("Method | h (s) | V_c(5 s) (V) | Error (V)")
for name, solver in [("Euler", solve_euler), ("RK4", solve_rk4)]:
    for h in [0.2, 0.1, 0.05]:
        t, V = solver(h)
        err = abs(V[-1] - V_exact_5)
        print(f"{name:5s}  | {h:4.2f}  | {V[-1]:.6f}     | {err:.2e}")

# Independent check with scipy.integrate.solve_ivp
sol = solve_ivp(g, [0, t_end], [V0], rtol=1e-12, atol=1e-12)
t_rk4, V_rk4 = solve_rk4(0.05)
t_eu, V_eu = solve_euler(0.05)
print(f"\nRK4 (h=0.05 s) V_c(1 s) = {V_rk4[int(1.0/0.05)]:.6f} V")
print(f"solve_ivp V_c(5 s)      = {sol.y[0, -1]:.6f} V")
print(f"Diff (RK4 vs solve_ivp) = {abs(V_rk4[-1] - sol.y[0, -1]):.2e} V")

# Plot
t_fine = np.linspace(0, t_end, 200)
plt.figure(figsize=(7, 4.5))
plt.plot(t_fine, exact_Vc(t_fine), 'k-', label='Analytic exact')
plt.plot(t_eu, V_eu, 'r--', label='Euler (h = 0.05 s)')
plt.plot(t_rk4, V_rk4, 'b:', linewidth=2, label='RK4 (h = 0.05 s)')
plt.xlabel('Time t (s)')
plt.ylabel('Capacitor voltage V_c (V)')
plt.title('Series RC Circuit Charging (V_s = 5 V, tau = 1 s)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('rc_charging.png', dpi=150)
