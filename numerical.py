import numpy as np
import matplotlib.pyplot as plt

V_s = 5.0
tau = 1.0  # RC = 1 s
t_end = 5.0

def dv_dt(t, v):
    return (V_s - v) / tau

def exact_solution(t):
    return V_s * (1.0 - np.exp(-t / tau))

def euler(h):
    t = np.arange(0.0, t_end + h / 2, h)
    v = np.zeros_like(t)
    for i in range(len(t) - 1):
        v[i + 1] = v[i] + h * dv_dt(t[i], v[i])
    return t, v

def rk4(h):
    t = np.arange(0.0, t_end + h / 2, h)
    v = np.zeros_like(t)
    for i in range(len(t) - 1):
        k1 = dv_dt(t[i], v[i])
        k2 = dv_dt(t[i] + h / 2, v[i] + h * k1 / 2)
        k3 = dv_dt(t[i] + h / 2, v[i] + h * k2 / 2)
        k4 = dv_dt(t[i] + h, v[i] + h * k3)
        v[i + 1] = v[i] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, v

v_exact_end = exact_solution(t_end)
print("| Method | h (s) | v_C(5) (V) | Error (V) |")
print("| :--- | :---: | :---: | :---: |")

for method_name, solver in [("Euler", euler), ("RK4", rk4)]:
    for h in [0.20, 0.10, 0.05]:
        t, v = solver(h)
        err = abs(v_exact_end - v[-1])
        print(f"| {method_name} | {h:.2f} | {v[-1]:.6f} | {err:.2e} |")

# Plot comparison for h = 0.20 s
t_fine = np.linspace(0, t_end, 500)
t_e, v_e = euler(0.20)
t_r, v_r = rk4(0.20)

plt.figure(figsize=(7, 4.5))
plt.plot(t_fine, exact_solution(t_fine), "k-", label="Exact", linewidth=2)
plt.plot(t_e, v_e, "o--", label="Euler (h=0.20 s)", markersize=4)
plt.plot(t_r, v_r, "s:", label="RK4 (h=0.20 s)", markersize=4)
plt.xlabel("Time t (s)")
plt.ylabel("Capacitor Voltage v_C(t) (V)")
plt.title("Series RC Circuit Charging (V_s = 5 V, RC = 1 s)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("rc_charging.png", dpi=150)
