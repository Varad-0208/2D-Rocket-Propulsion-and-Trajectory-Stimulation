import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.constants import G
import math


Theta = float(input("Enter the angle in degree:"))

g = 9.81
Cd = 0.12
A = 6.16
v0 = 20
theta = np.radians(Theta)
vx0 = v0*np.cos(theta)
vy0 = v0*np.sin(theta)
M_earth = 5.972 * 10**24
R_earth = 6.371 * 10**6
Dry_mass = 200
Prop_mass = 800
mdot = 10
Ve = 2500
m0 = 1000
t_burn = (Prop_mass/mdot)


# Defining the function for velocity
def V(v_x, v_y):
  return math.sqrt(v_x**2 + v_y**2)


# Defining the function to incorporate the change in the density of air with height
def atmospheric_density(y):
  
  if y < 11000: # Troposphere
    T = 15.04 - 0.00649*y
    P = 101.29 * ((T + 273.1)/288.08)**5.256
    rho = P/(0.2869*(T + 273.1))

  elif 11000 <= y < 25000: # Lower Stratosphere
    T = -56.46
    P = 22.65 * math.exp(1.73 - 0.000157*y)
    rho = P/(0.2869*(T + 273.1))

  elif 25000 <= y < 40000: # Upper Stratosphere
    T = -131.21 + 0.00299*y
    P = 2.488 * ((T + 273.1)/216.6)**-11.388
    rho = P/(0.2869*(T + 273.1))

  else: # Above 40 km
    rho = 0
    
  return rho

def variable_gravity(y):
  g = G*M_earth/(R_earth + y)**2
  return g
  
  
def projectile(t,y, burning):

   x = y[0]
   h = y[1]

   vx = y[2]
   vy = y[3]

   m = y[4]

   rho = atmospheric_density(h)
   g = variable_gravity(h)
   speed = V(vx,vy)

   if burning:
     F = mdot*Ve
     dmdt = -mdot
   else:
     F = 0 
     dmdt = 0

   dxdt = vx
   dhdt = vy

   if speed >= 1e-5:
    ux = (vx)/speed
    uy = (vy)/speed
   else: 
    ux = 0
    uy = 0

   dvxdt = (F/m-(0.5*rho*Cd*A*speed**2)/m)*ux
   dvydt = (F/m-(0.5*rho*Cd*A*speed**2)/m)*uy-g

   return [dxdt, dhdt, dvxdt, dvydt,dmdt]


def hit_ground(t,y,*args):
  return y[1]

hit_ground.terminal = True
hit_ground.direction = -1


T = t_burn
t_span = (0,T)
y0 =[0,0,vx0,vy0,m0]
t_eval =np.linspace(0,T,5000)

sol1 = solve_ivp(
    projectile,
    t_span,
    y0,
    method = "RK45",
    args = (True,),
    t_eval = t_eval,
    events = hit_ground,
    dense_output=True,
    rtol=1e-8,
    atol=1e-10
    )

if sol1.status == 1:          
    sol2 = None
    t_end = sol1.t[-1]
else:                         
    sol2 = solve_ivp(
        projectile, (t_burn, 5000), 
        sol1.y[:, -1],
        args=(False,), 
        events=hit_ground,
        max_step=0.5, 
        dense_output=True,
        rtol=1e-8,
        atol=1e-10
    )
    t_end = sol2.t[-1]

t = np.arange(0, t_end, 1.0)

states = []
for ti in t:
    if sol2 is None or ti <= t_burn:
        states.append(sol1.sol(ti))
    else:
        states.append(sol2.sol(ti))

x, h, vx, vy, m = np.array(states).T

if sol2 is None:
   x = sol1.y[0]
   h = sol1.y[1]

   vx = sol1.y[2]
   vy = sol1.y[3]
else:
   x = np.concatenate([sol1.y[0],sol2.y[0]])
   h = np.concatenate([sol1.y[1],sol2.y[1]])

   vx = np.concatenate([sol1.y[2],sol2.y[2]])
   vy = np.concatenate([sol1.y[3],sol2.y[3]])

if sol2 is None: 
 print(sol1.t_events[0])
 print(sol1.y_events[0])
else:
 print(sol2.t_events[0])
 print(sol2.y_events[0])

plt.plot(x,h, label ="Trajectory")

plt.xlabel("Horizontal displacement")
plt.ylabel("Height")
plt.title("Projectile motion")

plt.legend()
plt.grid(True)
plt.show()

if sol1.status == 1:

    print("\nGROUND IMPACT DURING BURN")

    print("Impact time:", sol1.t[-1])
    print("Altitude:", sol1.y[1, -1])
    print("Mass:", sol1.y[4, -1])
    print("Horizontal velocity:", sol1.y[2, -1])
    print("Vertical velocity:", sol1.y[3, -1])

    print("Vertical acceleration:",
          projectile(sol1.t[-1], sol1.y[:, -1], True)[3])