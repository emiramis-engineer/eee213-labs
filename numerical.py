# Numerical Methods — Series RC Charging Circuit

## 1. Problem Statement
We model a series RC charging circuit with source voltage $V_s = 5\text{ V}$, time constant $\tau = RC = 1\text{ s}$, and initial capacitor voltage $V_c(0) = 0\text{ V}$ over the interval $t \in [0, 5]\text{ s}$:

$$\frac{dV_c}{dt} = \frac{V_s - V_c}{\tau}$$

## 2. Numerical Methods
The ODE is solved using **Explicit Euler** (1st-order) and **Classical 4th-Order Runge-Kutta (RK4)** with step sizes $h = 0.20\text{ s}, 0.10\text{ s}, 0.05\text{ s}$.

## 3. Results

| Method | h (s) | V_c(5 s) (V) | Error (V) |
| :--- | :---: | :---: | :---: |
| Euler | 0.20 | 4.981111 | 1.48e-02 |
| Euler | 0.10 | 4.974231 | 7.92e-03 |
| Euler | 0.05 | 4.970397 | 4.09e-03 |
| RK4 | 0.20 | 4.966308 | 2.65e-06 |
| RK4 | 0.10 | 4.966310 | 1.53e-07 |
| RK4 | 0.05 | 4.966310 | 9.15e-09 |

Using RK4 with step size $h = 0.05\text{ s}$ (100 steps), the capacitor voltage is $V_c(1\text{ s}) = 3.160603\text{ V}$ and $V_c(5\text{ s}) = 4.966310\text{ V}$ (exact: $4.966310\text{ V}$).

![RC Charging Curve](rc_charging.png)

*Figure 1. Capacitor voltage $V_c$ (V) versus time $t$ (s) from 0 s to 5 s for the series RC charging circuit ($V_s = 5\text{ V}$, $\tau = 1\text{ s}$), comparing Explicit Euler ($h = 0.05\text{ s}$), RK4 ($h = 0.05\text{ s}$), and the analytic solution. RK4 matches the exact curve closely, while Euler slightly overshoots.*

## 4. Verification
* **Order check:** When $h$ is halved from $0.20\text{ s}$ to $0.10\text{ s}$ and $0.05\text{ s}$, the Euler error ratio is $1.48\times 10^{-2} / 7.92\times 10^{-3} = 1.87$ and $7.92\times 10^{-3} / 4.09\times 10^{-3} = 1.94$ (about 2), confirming 1st-order convergence. For RK4, the error ratios are $2.65\times 10^{-6} / 1.53\times 10^{-7} = 17.3$ and $1.53\times 10^{-7} / 9.15\times 10^{-9} = 16.7$ (about 16), confirming 4th-order convergence.
* **Independent check:** Compared against the exact analytic solution $V_c(t) = 5(1 - e^{-t})$ and `scipy.integrate.solve_ivp` (`rtol=1e-12, atol=1e-12`). Both give $V_c(5\text{ s}) = 4.966310\text{ V}$. The difference between RK4 ($h = 0.05\text{ s}$) and both checks is $9.15\times 10^{-9}\text{ V}$.

## 5. Interpretation
* **Physical meaning:** The capacitor charges fast at first and then slows down as it approaches the 5 V source. It reaches 3.16 V (63.2%) in 1 s and 4.97 V (99.3%) in 5 s. As the capacitor fills up, the current in the circuit drops toward zero and the circuit settles into steady state.
* **Limitation:** The model assumes ideal components with no leakage in the capacitor. In a real circuit, a small leakage current flows through the capacitor, which prevents the voltage from reaching the full 5 V and makes the final voltage slightly lower.

## 6. Reproducibility
* **Script:** `numerical.py`
* **Run command:** `python numerical.py`
* **Software versions:** Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2
