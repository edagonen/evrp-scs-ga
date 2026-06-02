"""
Genetic Algorithm for Electric Vehicle Routing Problem
with Shared Charging Stations (EVRP-SCS)

Tamamen Gurobi modeliyle (evrp_trial_gurobi.py) uyumlu:
  - Aynı veri kaynağı: trial_instance.json veya evrp_trial_template.xlsx
  - Aynı parametreler: energy_per_km, battery_capacity, charging_time_weight...
  - Aynı amaç fonksiyonu: Σ distance_cost*d[i,j] + Σ charging_time_weight*(f[s,k]/charge_rate)
  - Aynı kısıtlar: TW, kapasite, batarya

Encoding  : Giant-tour permutasyonu (müşteri ID listesi)
Crossover : Order Crossover (OX)
Selection : Tournament Selection
Mutation  : Two-point swap
LocalSearch: Intra-route 2-opt
"""

import json, math, random, time, copy
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np


# ──────────────────────────────────────────────────────
# VERİ YÜKLEME
# ──────────────────────────────────────────────────────

def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def load_excel(path: str) -> dict:
    """Excel'den Gurobi kodundaki okuma mantığıyla aynı şekilde yükle."""
    import pandas as pd

    def flexible_read(sheet, key):
        tmp = pd.read_excel(path, sheet_name=sheet, header=None)
        h = tmp[tmp.eq(key).any(axis=1)].index[0]
        return pd.read_excel(path, sheet_name=sheet, header=h)

    p_df = flexible_read("Params", "parameter")
    p    = {str(r["parameter"]).strip(): r["value"]
            for _, r in p_df.iterrows() if pd.notnull(r["parameter"])}

    customers = flexible_read("Customers", "id").dropna(subset=["id"]).to_dict("records")
    stations  = flexible_read("Stations",  "id").dropna(subset=["id"]).to_dict("records")
    depot_row = flexible_read("Depot",     "id").iloc[0].to_dict()

    return {
        "params":    p,
        "depot":     depot_row,
        "customers": customers,
        "stations":  stations,
    }


def load_instance(path: str) -> dict:
    p = Path(path)
    if p.suffix == ".json":
        return load_json(path)
    elif p.suffix in (".xlsx", ".xls"):
        return load_excel(path)
    else:
        raise ValueError(f"Desteklenmeyen dosya formatı: {p.suffix}")


# ──────────────────────────────────────────────────────
# PROBLEM YAPISI
# ──────────────────────────────────────────────────────

@dataclass
class EVRPData:
    # Parametreler
    num_vehicles:      int
    vehicle_capacity:  float
    battery_capacity:  float
    start_soc:         float
    speed:             float
    energy_per_km:     float
    distance_cost:     float
    charging_weight:   float   # charging_time_weight
    big_m:             float

    # Düğümler
    depot:      dict                        # D0
    customers:  List[dict]
    stations:   List[dict]

    # Türetilmiş
    coords:      Dict[str, Tuple[float,float]] = field(default_factory=dict)
    cust_map:    Dict[str, dict]               = field(default_factory=dict)
    stat_map:    Dict[str, dict]               = field(default_factory=dict)
    cust_ids:    List[str]                     = field(default_factory=list)
    stat_ids:    List[str]                     = field(default_factory=list)

    def __post_init__(self):
        # Koordinat haritası (Gurobi'deki harita ile aynı mantık)
        self.coords["D0"] = (self.depot["x"], self.depot["y"])
        self.coords["D1"] = (self.depot["x"], self.depot["y"])
        for c in self.customers:
            self.coords[c["id"]] = (c["x"], c["y"])
            self.cust_map[c["id"]] = c
        for s in self.stations:
            self.coords[s["id"]] = (s["x"], s["y"])
            self.stat_map[s["id"]] = s
        self.cust_ids = [c["id"] for c in self.customers]
        self.stat_ids = [s["id"] for s in self.stations]

    def dist(self, i: str, j: str) -> float:
        xi, yi = self.coords[i]
        xj, yj = self.coords[j]
        return math.hypot(xi - xj, yi - yj)


def build_data(instance: dict) -> EVRPData:
    p = instance["params"]
    return EVRPData(
        num_vehicles     = int(float(p["vehicle_count"])),
        vehicle_capacity = float(p["vehicle_capacity"]),
        battery_capacity = float(p["battery_capacity"]),
        start_soc        = float(p["start_soc"]),
        speed            = float(p["speed"]),
        energy_per_km    = float(p["energy_per_km"]),
        distance_cost    = float(p["distance_cost"]),
        charging_weight  = float(p["charging_time_weight"]),
        big_m            = float(p.get("big_m", 10000.0)),
        depot            = instance["depot"],
        customers        = instance["customers"],
        stations         = instance["stations"],
    )


# ──────────────────────────────────────────────────────
# ROTA DEĞERLENDİRME  (Gurobi'deki amaç + kısıtlarla birebir)
# ──────────────────────────────────────────────────────

INFEASIBLE_PENALTY = 1e5   # Gurobi'deki big_m yerine orantılı ceza

def _insert_station(cur: str, nxt: str, batt: float, data: EVRPData) -> Optional[str]:
    """
    Batarya yetersizse en iyi istasyonu döndür.
    'En iyi' = argmin(dist(cur,s) + dist(s,nxt))  —  detour minimization
    Gurobi'deki implicit station routing mantığının GA karşılığı.
    """
    best_s, best_cost = None, float("inf")
    for s in data.stations:
        sid = s["id"]
        e_to_s = data.dist(cur, sid) * data.energy_per_km
        if e_to_s <= batt:                      # ulaşılabilir mi?
            detour = data.dist(cur, sid) + data.dist(sid, nxt)
            if detour < best_cost:
                best_cost, best_s = detour, sid
    return best_s


def eval_route(route: List[str], data: EVRPData) -> Tuple[float, bool]:
    """
    Tek bir rota için maliyet ve feasibility hesabı.
    Gurobi'deki:
      - Amaç:   distance_cost * dist + charging_time_weight * (f/charge_rate)
      - Kısıt:  TW [ready, due], kapasite, batarya
    """
    if not route:
        return 0.0, True

    cost    = 0.0
    penalty = 0.0
    batt    = data.start_soc
    payload = data.vehicle_capacity
    time_   = 0.0
    cur     = "D0"

    for nxt in route + ["D1"]:
        energy_needed = data.dist(cur, nxt) * data.energy_per_km

        # ── Batarya Yetersizse Şarj İstasyonu Ekle ──────────────────
        if energy_needed > batt:
            sid = _insert_station(cur, nxt, batt, data)
            if sid is None:
                penalty += INFEASIBLE_PENALTY  # ulaşılamaz durum
            else:
                s = data.stat_map[sid]
                d_to_s = data.dist(cur, sid)

                # Şarj istasyonuna git
                cost  += data.distance_cost * d_to_s
                time_ += d_to_s / data.speed
                batt  -= d_to_s * data.energy_per_km

                # Tam şarj et  (Gurobi'de f[s,k] = battery_capacity - batt)
                sarj_miktari = data.battery_capacity - batt
                sarj_suresi  = sarj_miktari / s["charge_rate"]
                # Gurobi'deki objective terimi: charging_time_weight * (f[s,k]/charge_rate)
                cost  += data.charging_weight * sarj_suresi
                time_ += sarj_suresi
                batt   = data.battery_capacity

                cur           = sid
                energy_needed = data.dist(cur, nxt) * data.energy_per_km

        # ── Seyahat ─────────────────────────────────────────────────
        d     = data.dist(cur, nxt)
        cost += data.distance_cost * d
        batt  = max(0.0, batt - energy_needed)
        time_ += d / data.speed

        # ── Müşteri Kısıtları ────────────────────────────────────────
        if nxt in data.cust_map:
            c = data.cust_map[nxt]
            # Zaman penceresi
            if time_ < c["ready"]:
                time_ = c["ready"]        # bekleme serbest
            if time_ > c["due"]:
                penalty += INFEASIBLE_PENALTY * (time_ - c["due"])
            # Kapasite
            if payload < c["demand"]:
                penalty += INFEASIBLE_PENALTY
            else:
                payload -= c["demand"]
            time_ += c["service"]

        cur = nxt

    return cost + penalty, penalty == 0.0


def eval_solution(routes: List[List[str]], data: EVRPData) -> Tuple[float, bool]:
    total, ok = 0.0, True
    for r in routes:
        c, f = eval_route(r, data)
        total += c
        ok = ok and f
    return total, ok


# ──────────────────────────────────────────────────────
# POPÜLASYON İNİSYALİZASYONU
# ──────────────────────────────────────────────────────

def _split(perm: List[str], data: EVRPData) -> List[List[str]]:
    """Giant tour → kapasite-tabanlı rota bölme."""
    routes, cur, load = [], [], 0.0
    for cid in perm:
        d = data.cust_map[cid]["demand"]
        if load + d > data.vehicle_capacity and cur:
            routes.append(cur)
            cur, load = [], 0.0
        cur.append(cid)
        load += d
    if cur:
        routes.append(cur)
    while len(routes) < data.num_vehicles:
        routes.append([])
    # Fazla rota varsa son ikisini birleştir
    while len(routes) > data.num_vehicles:
        last = routes.pop()
        routes[-1].extend(last)
    return routes


def init_population(data: EVRPData, pop_size: int,
                    rng: random.Random) -> List[List[List[str]]]:
    pop = []
    for _ in range(pop_size):
        perm = data.cust_ids[:]
        rng.shuffle(perm)
        pop.append(_split(perm, data))
    return pop


# ──────────────────────────────────────────────────────
# SEÇİM / CROSSOVER / MUTASYON
# ──────────────────────────────────────────────────────

def tournament(scored: List[Tuple], k: int, rng: random.Random):
    return min(rng.sample(scored, min(k, len(scored))), key=lambda x: x[1])[0]


def ox_crossover(r1, r2, data: EVRPData, rng: random.Random):
    """
    Order Crossover (OX) — Gurobi GA'sıyla aynı operatör,
    düzeltilmiş indeks yönetimi ile.
    """
    t1 = [c for r in r1 for c in r]
    t2 = [c for r in r2 for c in r]
    n  = len(t1)
    if n < 2:
        return r1, r2
    a, b = sorted(rng.sample(range(n), 2))
    def _ox(ta, tb):
        seg  = ta[a:b+1]
        rest = [x for x in tb if x not in seg]
        return rest[:a] + seg + rest[a:]
    return _split(_ox(t1, t2), data), _split(_ox(t2, t1), data)


def mutate(routes, data: EVRPData, rate: float, rng: random.Random):
    if rng.random() > rate:
        return routes
    tour = [c for r in routes for c in r]
    if len(tour) < 2:
        return routes
    i, j = rng.sample(range(len(tour)), 2)
    tour[i], tour[j] = tour[j], tour[i]
    return _split(tour, data)


# ──────────────────────────────────────────────────────
# YEREL ARAMA: 2-OPT
# ──────────────────────────────────────────────────────

def two_opt(routes, data: EVRPData, max_iter: int = 30):
    improved = [r[:] for r in routes]
    for ri, route in enumerate(improved):
        if len(route) < 4:
            continue
        best, bc = route[:], eval_route(route, data)[0]
        for _ in range(max_iter):
            moved = False
            for i in range(len(best) - 1):
                for j in range(i+1, len(best)):
                    cand = best[:i] + best[i:j+1][::-1] + best[j+1:]
                    cc = eval_route(cand, data)[0]
                    if cc < bc:
                        best, bc, moved = cand, cc, True
            if not moved:
                break
        improved[ri] = best
    return improved


# ──────────────────────────────────────────────────────
# GENETİK ALGORİTMA
# ──────────────────────────────────────────────────────

@dataclass
class GAConfig:
    pop_size:        int   = 100   # Gurobi GA'sındaki varsayılan
    max_generations: int   = 200
    mutation_rate:   float = 0.10
    crossover_rate:  float = 0.90
    tournament_size: int   = 5     # Gurobi GA'sı top-20'den seçiyor, biz daha sağlam TRN
    elitism_count:   int   = 2
    ls_freq:         int   = 10
    seed:            int   = 42


@dataclass
class GAResult:
    best_routes:       List[List[str]]
    best_cost:         float
    feasible:          bool
    best_cost_history: List[float]
    avg_cost_history:  List[float]
    cpu_time:          float
    generations:       int


def run_ga(data: EVRPData, cfg: GAConfig = None) -> GAResult:
    if cfg is None:
        cfg = GAConfig()
    rng = random.Random(cfg.seed)
    t0  = time.time()

    pop   = init_population(data, cfg.pop_size, rng)
    costs = [eval_solution(r, data)[0] for r in pop]

    bi      = costs.index(min(costs))
    best_r  = [r[:] for r in pop[bi]]
    best_c  = costs[bi]
    best_f  = eval_solution(best_r, data)[1]

    hist_best, hist_avg = [], []

    for gen in range(cfg.max_generations):
        scored  = list(zip(pop, costs))
        ranked  = sorted(scored, key=lambda x: x[1])

        new_pop = [[r[:] for r in ranked[i][0]] for i in range(cfg.elitism_count)]
        new_c   = [ranked[i][1]                  for i in range(cfg.elitism_count)]

        while len(new_pop) < cfg.pop_size:
            p1 = tournament(scored, cfg.tournament_size, rng)
            p2 = tournament(scored, cfg.tournament_size, rng)
            if rng.random() < cfg.crossover_rate:
                c1, c2 = ox_crossover(p1, p2, data, rng)
            else:
                c1, c2 = [r[:] for r in p1], [r[:] for r in p2]
            c1 = mutate(c1, data, cfg.mutation_rate, rng)
            c2 = mutate(c2, data, cfg.mutation_rate, rng)
            for child in (c1, c2):
                if len(new_pop) < cfg.pop_size:
                    new_pop.append(child)
                    new_c.append(eval_solution(child, data)[0])

        # Periyodik 2-opt (top %20)
        if gen % cfg.ls_freq == 0:
            top = max(1, cfg.pop_size // 5)
            idx = sorted(range(len(new_c)), key=lambda i: new_c[i])[:top]
            for i in idx:
                new_pop[i] = two_opt(new_pop[i], data)
                new_c[i]   = eval_solution(new_pop[i], data)[0]

        pop, costs = new_pop, new_c
        gmin = min(costs)
        if gmin < best_c:
            best_c = gmin
            best_r = [r[:] for r in pop[costs.index(gmin)]]
            best_f = eval_solution(best_r, data)[1]

        hist_best.append(best_c)
        hist_avg.append(sum(costs) / len(costs))

        if gen % 20 == 0:
            print(f"  Gen {gen:4d} | Best: {best_c:10.2f} | "
                  f"Avg: {hist_avg[-1]:10.2f} | Feasible: {best_f}")

    return GAResult(
        best_routes=best_r, best_cost=best_c, feasible=best_f,
        best_cost_history=hist_best, avg_cost_history=hist_avg,
        cpu_time=time.time() - t0, generations=cfg.max_generations,
    )


# ──────────────────────────────────────────────────────
# DETAYLI ROTA RAPORU  (Gurobi output'uyla aynı format)
# ──────────────────────────────────────────────────────

def print_solution(result: GAResult, data: EVRPData):
    print(f"\n{'='*80}")
    print(f"SONUÇ | Toplam Maliyet: {result.best_cost:.2f} | "
          f"Feasible: {result.feasible} | CPU: {result.cpu_time:.2f}s")
    print(f"{'='*80}")

    for k, route in enumerate(result.best_routes):
        if not route:
            continue
        print(f"\n>>> ARAÇ {k} GÜZERGAH DETAYLARI")
        print(f"{'-'*80}")
        print(f"{'Nokta':<8} | {'Varış':<8} | {'Kalan Yük':<10} | "
              f"{'Batarya':<10} | {'Şarj':<8} | Tür")
        print(f"{'-'*80}")

        batt    = data.start_soc
        payload = data.vehicle_capacity
        time_   = 0.0
        cur     = "D0"

        def print_node(nid, sarj=0.0):
            if nid in data.cust_map:
                tur = "MÜŞTERİ"
            elif nid in data.stat_map:
                tur = "İSTASYON"
            else:
                tur = "DEPO"
            print(f"{nid:<8} | {time_:8.2f} | {payload:10.2f} | "
                  f"{batt:10.2f} | {sarj:8.2f} | {tur}")

        print_node("D0")

        for nxt in route + ["D1"]:
            energy_needed = data.dist(cur, nxt) * data.energy_per_km

            if energy_needed > batt:
                sid = _insert_station(cur, nxt, batt, data)
                if sid:
                    s      = data.stat_map[sid]
                    d_to_s = data.dist(cur, sid)
                    time_ += d_to_s / data.speed
                    batt  -= d_to_s * data.energy_per_km
                    sarj   = data.battery_capacity - batt
                    time_ += sarj / s["charge_rate"]
                    batt   = data.battery_capacity
                    cur    = sid
                    print_node(sid, sarj)
                    energy_needed = data.dist(cur, nxt) * data.energy_per_km

            d      = data.dist(cur, nxt)
            time_ += d / data.speed
            batt   = max(0.0, batt - energy_needed)

            if nxt in data.cust_map:
                c = data.cust_map[nxt]
                if time_ < c["ready"]:
                    time_ = c["ready"]
                payload -= c["demand"]
                print_node(nxt)
                time_ += c["service"]
            elif nxt == "D1":
                print_node("D1")

            cur = nxt

        print(f"{'-'*80}")


# ──────────────────────────────────────────────────────
# BENCHMARK CONFIGS
# ──────────────────────────────────────────────────────

GA_CONFIGS = {
    "default": GAConfig(pop_size=150, max_generations=400,
                        mutation_rate=0.10, crossover_rate=0.90,
                        tournament_size=5, seed=42),
    "fast":    GAConfig(pop_size=50,  max_generations=100,
                        mutation_rate=0.10, crossover_rate=0.90,
                        tournament_size=3, seed=42),
}


# ──────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    instance_path = sys.argv[1] if len(sys.argv) > 1 else "trial_instance.json"

    print(f"EVRP-SCS Genetic Algorithm")
    print(f"Instance: {instance_path}")
    print("=" * 60)

    instance = load_instance(instance_path)
    data     = build_data(instance)
    cfg      = GA_CONFIGS["default"]

    print(f"Araç: {data.num_vehicles} | Kapasite: {data.vehicle_capacity} | "
          f"Batarya: {data.battery_capacity}")
    print(f"energy_per_km: {data.energy_per_km} | speed: {data.speed} | "
          f"charging_weight: {data.charging_weight}")
    print("-" * 60)

    result = run_ga(data, cfg)
    print_solution(result, data)
