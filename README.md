# EVRP-SCS: Genetic Algorithm Solver

**Electric Vehicle Routing Problem with Shared Charging Stations**  
*EMU676 – Optimization Models and Algorithms in Transportation and Distribution*  
*Hacettepe University, Department of Industrial Engineering*

---

## Problem Description

The EVRP-SCS minimises total operational cost for a fleet of EVs serving geographically dispersed customers subject to:

- Battery capacity and energy consumption constraints
- Customer time windows
- Vehicle payload capacity
- Shared charging station synchronisation

---

## Algorithm Overview

| Component | Choice |
|-----------|--------|
| Encoding | Giant-tour permutation (customer IDs) |
| Crossover | Order Crossover (OX) |
| Selection | Tournament Selection |
| Mutation | Two-point swap |
| Local Search | 2-opt (applied every N generations to top 20%) |
| Station Insertion | Greedy nearest-reachable heuristic |

---

## Repository Structure

```
evrp_ga/
├── ga_evrp.py        # Core GA implementation
├── analysis.py       # Benchmark runner & statistical analysis
├── README.md         # This file
└── results/          # Generated after running analysis.py
    ├── results.json
    ├── convergence.png
    ├── boxplot.png
    ├── summary_table.png
    └── statistical_tests.txt
```

---

## Requirements

```
Python >= 3.9
numpy
matplotlib
scipy
```

Install with:

```bash
pip install numpy matplotlib scipy
```

---

## How to Run

### 1. Single demo run (20-customer instance)

```bash
cd evrp_ga
python ga_evrp.py
```

Expected output:
```
EVRP-SCS Genetic Algorithm Solver
Solving demo_20: 20 customers, 6 stations, 5 vehicles
Gen    0 | Best:    642.31 | Avg:    891.44 | Feasible: False
Gen   20 | Best:    521.07 | Avg:    634.22 | Feasible: True
...
FINAL RESULT
  Best Cost   : 512.XX
  Feasible    : True
  CPU Time    : X.XX seconds
```

### 2. Full benchmark study (all instances, 5 runs each)

```bash
python analysis.py
```

Outputs are saved to `results/`.

---

## GA Parameters

| Parameter | Default (≤50 customers) | Large (>50 customers) |
|-----------|------------------------|----------------------|
| Population Size | 50 | 80 |
| Max Generations | 200 | 300 |
| Crossover Rate | 0.85 | 0.88 |
| Mutation Rate | 0.15 | 0.12 |
| Tournament Size | 3 | 4 |
| Elitism Count | 2 | 2 |
| Local Search Frequency | every 10 gen | every 10 gen |

---

## Benchmark Instances

Instances are generated following the conventions of **Schneider et al. (2014)**:

| Name | Customers | Stations | Vehicles |
|------|-----------|----------|----------|
| c101_20 | 20 | 6 | 5 |
| c101_50 | 50 | 8 | 8 |
| c101_100 | 100 | 10 | 10 |

Coordinates are uniformly distributed in [0, 100] × [0, 100].  
Time windows are derived from travel times from the depot.

---

## References

- Schneider, M., Stenger, A., & Goeke, D. (2014). The electric vehicle-routing problem with time windows and recharging stations. *Transportation Science*, 48(4), 500–520.
- Vidal, T., Crainic, T. G., Gendreau, M., & Prins, C. (2013). A hybrid genetic algorithm with adaptive diversity management. *Computers & Operations Research*, 40(1), 475–489.
- Goeke, D., & Schneider, M. (2015). Routing a mixed fleet of electric and conventional vehicles. *EJOR*, 245(1), 81–99.
