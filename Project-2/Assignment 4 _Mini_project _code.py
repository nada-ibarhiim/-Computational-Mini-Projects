!pip -q install scikit-fuzzy

import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
import random

np.random.seed(42)
random.seed(42)

# ============================================================
# STEP 1: INPUTS, OUTPUTS, UNIVERSES AND BASELINE MEMBERSHIP FUNCTIONS
# ============================================================
x_urg  = np.arange(0, 10.01, 0.01)
x_dist = np.arange(0, 5.001, 0.005)
x_bat  = np.arange(0, 100.1, 0.1)
x_spd  = np.arange(0, 1.001, 0.001)

urg = {
    "Low": fuzz.trapmf(x_urg, [0, 0, 2, 4]),
    "Medium": fuzz.trimf(x_urg, [2, 5, 8]),
    "High": fuzz.trapmf(x_urg, [6, 8, 10, 10])
}
dist = {
    "Near": fuzz.trapmf(x_dist, [0, 0, 0.5, 1.5]),
    "Medium": fuzz.trimf(x_dist, [0.75, 2.25, 3.75]),
    "Far": fuzz.trapmf(x_dist, [3, 4, 5, 5])
}
bat = {
    "Low": fuzz.trapmf(x_bat, [0, 0, 15, 40]),
    "Medium": fuzz.trimf(x_bat, [25, 50, 75]),
    "High": fuzz.trapmf(x_bat, [60, 85, 100, 100])
}
spd = {
    "Stop": fuzz.trapmf(x_spd, [0, 0, 0.05, 0.15]),
    "Slow": fuzz.trimf(x_spd, [0.10, 0.30, 0.50]),
    "Medium": fuzz.trimf(x_spd, [0.40, 0.60, 0.80]),
    "Fast": fuzz.trapmf(x_spd, [0.70, 0.85, 1, 1])
}

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (title, universe, sets) in zip(
    axes.ravel(),
    [("Urgency", x_urg, urg), ("Distance (m)", x_dist, dist),
     ("Battery (%)", x_bat, bat), ("Speed (m/s)", x_spd, spd)]
):
    for label, mf in sets.items():
        ax.plot(universe, mf, label=label)
    ax.set_title(title)
    ax.set_ylabel("Membership degree")
    ax.grid(True)
    ax.legend()
plt.tight_layout()
plt.show()

# ============================================================
# STEP 2: MAMDANI RULE BASE (27 RULES) - SAME AS ASSIGNMENT 3
# Format: (Distance, Urgency, Battery, Speed)
# ============================================================
rules = [
    ("Near","Low","Low","Stop"), ("Near","Low","Medium","Stop"), ("Near","Low","High","Stop"),
    ("Near","Medium","Low","Stop"), ("Near","Medium","Medium","Stop"), ("Near","Medium","High","Stop"),
    ("Near","High","Low","Slow"), ("Near","High","Medium","Slow"), ("Near","High","High","Slow"),
    ("Medium","Low","Low","Slow"), ("Medium","Low","Medium","Slow"), ("Medium","Low","High","Slow"),
    ("Medium","Medium","Low","Slow"), ("Medium","Medium","Medium","Medium"), ("Medium","Medium","High","Medium"),
    ("Medium","High","Low","Medium"), ("Medium","High","Medium","Medium"), ("Medium","High","High","Medium"),
    ("Far","Low","Low","Slow"), ("Far","Low","Medium","Medium"), ("Far","Low","High","Medium"),
    ("Far","Medium","Low","Medium"), ("Far","Medium","Medium","Medium"), ("Far","Medium","High","Fast"),
    ("Far","High","Low","Medium"), ("Far","High","Medium","Fast"), ("Far","High","High","Fast")
]
print("Number of rules =", len(rules))

# ============================================================
# STEP 3: FUZZIFICATION -> RULE EVALUATION -> AGGREGATION -> COG
# AND=min, implication=min, aggregation=max
# ============================================================
def run_fuzzy_controller(u, d, b, show_details=False):
    ud = {k: float(fuzz.interp_membership(x_urg, mf, u)) for k, mf in urg.items()}
    dd = {k: float(fuzz.interp_membership(x_dist, mf, d)) for k, mf in dist.items()}
    bd = {k: float(fuzz.interp_membership(x_bat, mf, b)) for k, mf in bat.items()}

    aggregated = np.zeros_like(x_spd)
    fired = []
    for number, (D, U, B, S) in enumerate(rules, start=1):
        strength = min(dd[D], ud[U], bd[B])
        if strength > 0:
            fired.append((number, D, U, B, S, strength))
            aggregated = np.fmax(aggregated, np.fmin(strength, spd[S]))

    speed = 0.0 if np.max(aggregated) == 0 else float(fuzz.defuzz(x_spd, aggregated, "centroid"))

    if show_details:
        print("Urgency memberships:", ud)
        print("Distance memberships:", dd)
        print("Battery memberships:", bd)
        print("Fired rules:", len(fired), "/", len(rules))
        for item in fired:
            print(f"Rule {item[0]}: IF D={item[1]} AND U={item[2]} AND B={item[3]} "
                  f"THEN Speed={item[4]} | strength={item[5]:.3f}")
        plt.figure(figsize=(8, 4))
        plt.plot(x_spd, aggregated, label="MAX aggregated output")
        plt.axvline(speed, color="red", linestyle="--", label=f"COG={speed:.3f}")
        plt.xlabel("Robot speed (m/s)")
        plt.ylabel("Membership degree")
        plt.title("Mamdani Defuzzification")
        plt.grid(True)
        plt.legend()
        plt.show()
    return speed

# Worked example from the project: Urgency=7, Distance=1.2m, Battery=35%
example_speed = run_fuzzy_controller(7, 1.2, 35, show_details=True)
print("Worked example speed =", round(example_speed, 3), "m/s")

# ============================================================
# STEP 4: CONTROL SURFACE
# ============================================================
def flc(u, d, b):
    return run_fuzzy_controller(u, d, b)

U = np.linspace(0, 10, 31)
D = np.linspace(0, 5, 31)
DD, UU = np.meshgrid(D, U)
Z = np.array([[flc(u, d, 60) for d in D] for u in U])

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(DD, UU, Z, cmap="viridis")
ax.set_xlabel("Obstacle distance (m)")
ax.set_ylabel("Task urgency")
ax.set_zlabel("Robot speed (m/s)")
ax.set_title("Baseline FLC Control Surface - Battery 60%")
fig.colorbar(surf, shrink=0.6)
plt.show()

# ============================================================
# STEP 5: OPTIMIZATION PARAMETERS AND CONSTRAINT REPAIR
# Table 4 and 12 inequalities from Assignment 4
# ============================================================
LOWER = np.array([.15,.70,1.40,.75,2.20,2.50,4.50,20,45,.04,.12,.45,.60])
UPPER = np.array([.90,2.20,3.20,2.00,4.00,5.50,7.50,55,80,.25,.42,.72,.85])
BASE = np.array([.50,1.50,2.25,1.50,3.00,4.00,6.00,40,60,.15,.30,.60,.70])

def repair(x):
    x = np.clip(np.asarray(x, dtype=float), LOWER, UPPER)
    # Keep the parameter vector feasible; constraints are checked after repair.
    x[0] = min(x[0], x[1]-.20)
    x[1] = max(x[1], x[0]+.20)
    x[2] = np.clip(x[2], max(1.40,x[1]+.15,x[4]-1.95),
                   min(3.20,x[4]-.15,x[1]+1.95))
    x[3] = np.clip(x[3], max(.75,x[2]-x[1]+.05),
                   min(2.00,x[2]-x[1]+1.95,x[4]-x[2]-.05))
    x[4] = np.clip(x[4], max(2.20,x[2]+.15), min(4.00,x[2]+x[3]-.05))
    x[6] = np.clip(x[6], max(4.50,x[5]+.50), 7.50)
    x[8] = np.clip(x[8], max(45,x[7]+5), 80)
    x[10] = np.clip(x[10], max(.12,x[9]+.03), min(.42,x[9]+.18))
    x[11] = np.clip(x[11], max(.45,x[10]+.12), .72)
    x[12] = np.clip(x[12], max(.60,x[11]+.05), min(.85,x[11]+.18))
    return np.clip(x, LOWER, UPPER)

def feasible(x):
    x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13 = x
    g = [x1+.20-x2, x2+.15-x3, x3-x4-(x2-.05), x3+.15-x5,
         x5-(x3+x4-.05), x6+.50-x7, x8+5-x9, x10+.03-x11,
         x11-.20-(x10-.02), x11+.12-x12, x12+.05-x13,
         x13-(x12+.18)]
    return np.all(np.array(g) <= 1e-8)

print("Baseline constraints satisfied:", feasible(BASE))
print("Repaired baseline constraints satisfied:", feasible(repair(BASE)))

# ============================================================
# STEP 6: TUNABLE MEMBERSHIP FUNCTIONS - SAME 27 RULES
# ============================================================
def make_sets(p):
    p = repair(p)
    us = {
        "Low": fuzz.trapmf(x_urg,[0,0,p[5],p[5]+1]),
        "Medium": fuzz.trimf(x_urg,[p[5]-1.5,(p[5]+p[6])/2,p[6]+1.5]),
        "High": fuzz.trapmf(x_urg,[p[6]-1.5,p[6],10,10])
    }
    ds = {
        "Near": fuzz.trapmf(x_dist,[0,0,p[0],p[1]]),
        "Medium": fuzz.trimf(x_dist,[p[2]-p[3],p[2],p[2]+p[3]]),
        "Far": fuzz.trapmf(x_dist,[p[4],min(5,p[4]+1),5,5])
    }
    bs = {
        "Low": fuzz.trapmf(x_bat,[0,0,p[7]*.5,p[7]]),
        "Medium": fuzz.trimf(x_bat,[p[7]*.625,(p[7]+p[8])/2,p[8]+(100-p[8])*.25]),
        "High": fuzz.trapmf(x_bat,[p[8],min(100,p[8]+25),100,100])
    }
    ss = {
        "Stop": fuzz.trapmf(x_spd,[0,0,p[9]*.5,p[9]]),
        "Slow": fuzz.trimf(x_spd,[p[9]*.75,p[10],min(1,p[10]+.20)]),
        "Medium": fuzz.trimf(x_spd,[p[10]+.10,p[11],min(1,p[11]+.20)]),
        "Fast": fuzz.trapmf(x_spd,[p[12],min(1,p[12]+.15),1,1])
    }
    return us,ds,bs,ss

def tuned_flc(u,d,b,p):
    us,ds,bs,ss = make_sets(p)
    ud = {k:float(fuzz.interp_membership(x_urg,m,u)) for k,m in us.items()}
    dd = {k:float(fuzz.interp_membership(x_dist,m,d)) for k,m in ds.items()}
    bd = {k:float(fuzz.interp_membership(x_bat,m,b)) for k,m in bs.items()}
    agg = np.zeros_like(x_spd)
    for Dn,Un,Bn,Sn in rules:
        strength = min(dd[Dn],ud[Un],bd[Bn])
        if strength > 0:
            agg = np.fmax(agg,np.fmin(strength,ss[Sn]))
    return 0.0 if np.max(agg)==0 else float(fuzz.defuzz(x_spd,agg,"centroid"))

# ============================================================
# STEP 7: TRAIN / UNSEEN DATA AND OBJECTIVE FUNCTION
# Separate seeds: training=42, unseen testing=2026.
# Assignment 4 weights: 0.45 safety, 0.25 urgency,
# 0.15 battery, 0.15 smoothness.
# The report does not expose every sub-cost equation as selectable text;
# these are transparent educational definitions, not a reproduction
# of the report's exact published result table.
# ============================================================
def make_data(n,seed):
    rng = np.random.default_rng(seed)
    n1=int(n*.50); n2=int(n*.20); n3=int(n*.15); n4=n-n1-n2-n3
    a=np.column_stack([rng.uniform(0,10,n1),rng.uniform(0,5,n1),rng.uniform(0,100,n1)])
    b=np.column_stack([rng.uniform(0,10,n2),rng.uniform(0,1.35,n2),rng.uniform(0,100,n2)])
    c=np.column_stack([rng.uniform(0,10,n3),rng.uniform(0,5,n3),rng.uniform(0,35,n3)])
    d=np.column_stack([rng.uniform(6.5,10,n4),rng.uniform(0,5,n4),rng.uniform(0,100,n4)])
    return np.vstack([a,b,c,d])

train_data=make_data(48,42)
test_data=make_data(64,2026)

def safe_speed(d):
    # Kinematic safety envelope from Assignment 4, page 8
    return min(1.0,np.sqrt(max(0,2*.45*max(0,d-.40))))

def target_speed(u,d,b):
    urgency_factor=.25+.075*u
    distance_factor=np.clip((d-.35)/2.5,0,1)
    battery_factor=.55+.45*b/100
    return min(1.0,urgency_factor*(.45+.55*distance_factor)*battery_factor)

def objective(p,data):
    p=repair(p)
    if not feasible(p): return 10.0
    speeds=np.array([tuned_flc(u,d,b,p) for u,d,b in data])
    safe=np.array([safe_speed(d) for u,d,b in data])
    target=np.array([target_speed(u,d,b) for u,d,b in data])
    battery=data[:,2]/100
    safety_cost=np.mean(np.maximum(0,speeds-safe)**2)
    urgency_cost=np.mean((speeds-target)**2)
    battery_cost=np.mean(speeds**2*(1-battery))
    smooth_cost=np.mean(np.abs(np.diff(speeds))) if len(speeds)>1 else 0
    return float(.45*safety_cost+.25*urgency_cost+.15*battery_cost+.15*smooth_cost)

print("Baseline train cost:",round(objective(BASE,train_data),5))
print("Baseline unseen test cost:",round(objective(BASE,test_data),5))

# ============================================================
# STEP 8: GENETIC ALGORITHM - LAB 6
# Real-valued chromosomes, tournament selection, crossover,
# Gaussian mutation and elitism.
# ============================================================
def genetic_algorithm(data,pop_size=10,generations=8,seed=101):
    rng=np.random.default_rng(seed)
    pop=np.array([repair(BASE+rng.normal(0,.08,13)*(UPPER-LOWER)) for _ in range(pop_size)])
    pop[0]=BASE.copy()
    history=[]
    for gen in range(generations):
        costs=np.array([objective(ind,data) for ind in pop])
        order=np.argsort(costs); pop=pop[order]; costs=costs[order]
        new=[pop[0].copy(),pop[1].copy()] # elitism
        while len(new)<pop_size:
            ids=rng.choice(pop_size,3,replace=False)
            p1=pop[ids[np.argmin(costs[ids])]]
            ids=rng.choice(pop_size,3,replace=False)
            p2=pop[ids[np.argmin(costs[ids])]]
            alpha=rng.random(13)
            child=alpha*p1+(1-alpha)*p2 # blend crossover
            mask=rng.random(13)<.18
            child+=mask*rng.normal(0,.04,13)*(UPPER-LOWER)
            new.append(repair(child))
        pop=np.array(new)
        history.append(float(costs[0]))
        print("GA generation",gen+1,"best cost",round(costs[0],5))
    costs=np.array([objective(ind,data) for ind in pop])
    return pop[np.argmin(costs)].copy(),history

ga_best,ga_history=genetic_algorithm(train_data)
print("GA test cost:",round(objective(ga_best,test_data),5))
plt.plot(ga_history,marker="o"); plt.title("GA Convergence"); plt.xlabel("Generation"); plt.ylabel("Cost"); plt.grid(); plt.show()

# ============================================================
# STEP 9: PARTICLE SWARM OPTIMIZATION - LAB 7
# Position, velocity, Pbest, Gbest, inertia and velocity clamp.
# ============================================================
def particle_swarm(data,n_particles=10,iterations=8,seed=202):
    rng=np.random.default_rng(seed)
    pos=np.array([repair(BASE+rng.normal(0,.10,13)*(UPPER-LOWER)) for _ in range(n_particles)])
    pos[0]=BASE.copy()
    vel=np.zeros_like(pos)
    pbest=pos.copy()
    pcost=np.array([objective(x,data) for x in pbest])
    k=np.argmin(pcost); gbest=pbest[k].copy(); gcost=pcost[k]
    vmax=.20*(UPPER-LOWER); history=[]
    for it in range(iterations):
        w=.85-.50*it/max(1,iterations-1)
        r1=rng.random((n_particles,13)); r2=rng.random((n_particles,13))
        vel=w*vel+1.7*r1*(pbest-pos)+1.7*r2*(gbest-pos)
        vel=np.clip(vel,-vmax,vmax)
        pos=np.array([repair(x+v) for x,v in zip(pos,vel)])
        costs=np.array([objective(x,data) for x in pos])
        better=costs<pcost
        pbest[better]=pos[better]; pcost[better]=costs[better]
        k=np.argmin(pcost)
        if pcost[k]<gcost: gbest=pbest[k].copy(); gcost=pcost[k]
        history.append(float(gcost))
        print("PSO iteration",it+1,"best cost",round(gcost,5))
    return gbest,history

pso_best,pso_history=particle_swarm(train_data)
print("PSO test cost:",round(objective(pso_best,test_data),5))
plt.plot(pso_history,marker="o"); plt.title("PSO Convergence"); plt.xlabel("Iteration"); plt.ylabel("Cost"); plt.grid(); plt.show()

# ============================================================
# STEP 10: ANT COLONY OPTIMIZATION - LAB 8
# 13 parameter layers, 9 discrete levels, pheromone,
# roulette-wheel selection, evaporation and reinforcement.
# ============================================================
def ant_colony(data,n_ants=10,iterations=8,levels=9,seed=303):
    rng=np.random.default_rng(seed)
    choices=[np.linspace(LOWER[j],UPPER[j],levels) for j in range(13)]
    pheromone=np.ones((13,levels))
    alpha,beta,rho=1.0,.5,.25
    best=repair(BASE); best_cost=objective(best,data); history=[]
    for it in range(iterations):
        colony=[]; costs=[]
        for ant in range(n_ants):
            indices=[]; vector=[]
            for j in range(13):
                weights=pheromone[j]**alpha # heuristic is uniform
                probs=weights/weights.sum()
                idx=rng.choice(levels,p=probs)
                indices.append(idx); vector.append(choices[j][idx])
            vector=repair(vector); cost=objective(vector,data)
            colony.append((vector,indices)); costs.append(cost)
            if cost<best_cost: best=vector.copy(); best_cost=cost
        pheromone*=1-rho
        for idx in np.argsort(costs)[:min(6,n_ants)]:
            vector,levels_used=colony[idx]
            deposit=1/(costs[idx]+.05)
            for j,level in enumerate(levels_used):
                pheromone[j,level]+=deposit
        history.append(float(best_cost))
        print("ACO iteration",it+1,"best cost",round(best_cost,5))
    return best,history

aco_best,aco_history=ant_colony(train_data)
print("ACO test cost:",round(objective(aco_best,test_data),5))
plt.plot(aco_history,marker="o"); plt.title("ACO Convergence"); plt.xlabel("Iteration"); plt.ylabel("Cost"); plt.grid(); plt.show()

# ============================================================
# STEP 11: COMPARE OPTIMIZERS ON THE SAME UNSEEN TEST SET
# ============================================================
solutions={"Baseline":BASE,"GA":ga_best,"PSO":pso_best,"ACO":aco_best}
print(f"{'Method':<12}{'Train cost':>15}{'Unseen test':>15}")
print("-"*42)
for name,p in solutions.items():
    print(f"{name:<12}{objective(p,train_data):>15.5f}{objective(p,test_data):>15.5f}")

plt.figure(figsize=(8,5))
for name,hist in [("GA",ga_history),("PSO",pso_history),("ACO",aco_history)]:
    plt.plot(hist,marker="o",label=name)
plt.title("GA vs PSO vs ACO")
plt.xlabel("Iteration / Generation"); plt.ylabel("Best objective cost")
plt.grid(); plt.legend(); plt.show()

# ============================================================
# STEP 12: PROJECT BENCHMARK SCENARIOS - TABLE 8
# ============================================================
scenarios=[
("S01",1.5,4.50,90),("S02",9,4.50,88),("S03",9,.40,80),
("S04",2,3.50,15),("S05",8.5,3.50,18),("S06",5,2,60),
("S07",10,.25,50),("S08",5,3,60),("S09",7,1.20,35),
("S10",6,.10,75),("S11",4,4.80,8),("S12",9.5,1.30,70)
]
chosen_params=BASE # replace with ga_best, pso_best, or aco_best
print(f"{'ID':<6}{'U':>7}{'D(m)':>9}{'Battery':>10}{'Speed':>10}")
for sid,u,d,b in scenarios:
    print(f"{sid:<6}{u:>7.1f}{d:>9.2f}{b:>9.1f}%{tuned_flc(u,d,b,chosen_params):>9.3f}")

# ============================================================
# STEP 13: SIMPLE SOFTWARE-ONLY CORRIDOR SIMULATION
# The safety stop is independent of fuzzy output.
# ============================================================
def corridor_simulation(params=BASE,dt=.5,length=30):
    position=0.0; battery=70.0; urgency=8.5
    times=[]; positions=[]; speeds=[]; batteries=[]
    for step in range(1000):
        if position<8.5: distance=4.0
        elif position<11: distance=1.0
        elif position<22: distance=3.0
        else: distance=2.0
        speed=tuned_flc(urgency,distance,battery,params)
        if distance<=.40: speed=0.0 # independent emergency-stop safeguard
        position+=speed*dt
        battery=max(0,battery-(.015+.025*speed)*dt)
        times.append(step*dt); positions.append(position)
        speeds.append(speed); batteries.append(battery)
        if position>=length or battery<=0: break

    fig,axs=plt.subplots(3,1,figsize=(9,8),sharex=True)
    axs[0].plot(times,positions); axs[0].set_ylabel("Position (m)"); axs[0].grid()
    axs[1].plot(times,speeds); axs[1].set_ylabel("Speed (m/s)"); axs[1].grid()
    axs[2].plot(times,batteries); axs[2].set_ylabel("Battery (%)")
    axs[2].set_xlabel("Time (s)"); axs[2].grid()
    plt.suptitle("Illustrative 30 m Corridor Simulation")
    plt.tight_layout(); plt.show()
    print("Destination reached:",position>=length)
    print("Final position:",round(position,2),"m")
    print("Final battery:",round(battery,2),"%")
    print("Simulation time:",round(len(times)*dt,2),"s")

corridor_simulation(BASE)

