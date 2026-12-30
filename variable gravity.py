
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Constants
G = 6.674e-11
M = 5.972e24
R = 6.371e6

# Initial conditions
h0 = 1000       # Initial height (m)
v0 = 0          # Initial velocity (m/s)

dt = 0.1
total_time = 100


def variable_gravity(t, y):
    h, v = y

    g = -G * M / (R + h)**2

    dh_dt = v
    dv_dt = g

    return [dh_dt, dv_dt]

t = np.arange(0, total_time + dt, dt)


solution = solve_ivp(
    variable_gravity,
    [0, total_time],
    [h0, v0],
    method='RK45',
    t_eval=t
)


height = solution.y[0]
velocity = solution.y[1]


print("Time\tHeight\t\tVelocity")

for i in range(len(solution.t)):
    print(f"{solution.t[i]:.2f}\t{height[i]:.4f}\t{velocity[i]:.4f}")

plt.plot(solution.t, height)
plt.xlabel("Time (s)")
plt.ylabel("Height (m)")
plt.title("Variable Gravity: Height vs Time")
plt.grid()
plt.show()
plt.plot(solution.t, velocity)
plt.xlabel("Time (s)")
plt.ylabel("Velocity (m/s)")
plt.title("Variable Gravity: Velocity vs Time")
plt.grid()
plt.show()
