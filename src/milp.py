"""精确模型（OR-Tools CP-SAT）：小算例求最优解，用来给 ALNS 算 gap。

对应纪要 §8.2 待办 9「小算例跑通 MILP，拿到最优解」。

建模技巧（"整车调拨"的关键）：
  把"车 k 去 d 仓装货"展开成虚拟车次 (k, d)：
      S(k,d) 起点在 d 仓，E(k,d) 终点在 h(k) 仓；
      h(k)->d 的空驶距离与时间直接算进初值；
      每台真实车最多启用一个虚拟车次：Σ_d u[k,d] ≤ 1。
  于是"车-仓指派"和"仓内路径"被同一个模型耦合，不需要两段式。

单位约定（全部整数，避免 CP-SAT 浮点误差）：
  时间 = 毫分钟（1 分钟 = 1000）；体积 = 升（1 m3 = 1000 L）；
  距离 = 分米（0.1 km）；成本 = 0.001 分。
"""
from __future__ import annotations

from typing import List, Tuple

from ortools.sat.python import cp_model

from evaluator import Route
from instance import Instance

MM = 1000                 # 毫分钟
BIG = 2000 * MM           # 时间大 M


def solve(inst: Instance, allow_support: bool = True, time_limit: float = 60.0,
          workers: int = 8) -> Tuple[List[Route], float, str, float]:
    m = cp_model.CpModel()

    depots = list(inst.depots)
    vehicles = list(inst.vehicles.values())
    orders = list(inst.orders.values())

    t0 = inst.day_start * MM
    pen_cents_milli = int(round(inst.soft_late_penalty * 100))     # 分/分钟（再乘 late_mm 得 0.001 分）

    def dm(a: str, b: str) -> int:
        return int(round(inst.dist(a, b) * 10))

    def travel_mm(a: str, b: str, v) -> int:
        return int(round(inst.travel_min(a, b, v.speed_kmh) * MM))

    def service_mm(o) -> int:
        return int(round(o.volume_m3 * o.service_min_per_m3 * MM))

    def load_mm(o, d) -> int:
        return int(round(inst.depots[d].load_min_per_m3 * o.volume_m3 * MM))

    def liters(o) -> int:
        return int(round(o.volume_m3 * 1000))

    def cap_l(v) -> int:
        return int(round(v.capacity_m3 * inst.capacity_ratio * 1000))

    # ---------------- 变量 ----------------
    pairs = []
    for v in vehicles:
        cands = [v.home] + ([d for d in depots if d != v.home] if allow_support else [])
        for d in cands:
            pairs.append((v, d))

    u, sE, x, y = {}, {}, {}, {}
    s = {o.id: m.NewIntVar(0, BIG, f"s_{o.id}") for o in orders}
    late = {o.id: m.NewIntVar(0, 600 * MM, f"late_{o.id}") for o in orders if not o.hard}
    uns = {o.id: m.NewBoolVar(f"uns_{o.id}") for o in orders}      # 压单/外协

    for v, d in pairs:
        key = (v.id, d)
        u[key] = m.NewBoolVar(f"u_{v.id}_{d}")
        sE[key] = m.NewIntVar(0, BIG, f"sE_{v.id}_{d}")
        oids = [o.id for o in inst.orders_of(d)]
        nodes = ["S"] + oids + ["E"]
        for i in nodes:
            for j in nodes:
                if i == j or i == "E" or j == "S":
                    continue
                x[(key, i, j)] = m.NewBoolVar(f"x_{v.id}_{d}_{i}_{j}")
        for oid in oids:
            y[(key, oid)] = m.NewBoolVar(f"y_{v.id}_{d}_{oid}")

        # 起终点成对
        m.Add(sum(x[(key, "S", j)] for j in oids + ["E"]) == u[key])
        m.Add(sum(x[(key, i, "E")] for i in oids + ["S"]) == u[key])
        # 流量守恒 + 与服务变量一致
        for oid in oids:
            m.Add(sum(x[(key, i, oid)] for i in ["S"] + [q for q in oids if q != oid]) == y[(key, oid)])
            m.Add(sum(x[(key, oid, j)] for j in ["E"] + [q for q in oids if q != oid]) == y[(key, oid)])
        # H4 80% 容积
        m.Add(sum(y[(key, oid)] * liters(inst.orders[oid]) for oid in oids) <= cap_l(v) * u[key])
        # H5 里程：空驶去 + 配送段 + 空驶回
        dist_expr = dm(v.home, d) * u[key]
        for (kk, i, j), var in x.items():
            if kk != key:
                continue
            a = d if i == "S" else i
            b = v.home if j == "E" else j
            if i == "S" and j == "E":     # 空跑，不计
                continue
            dist_expr += var * dm(a, b)
        m.Add(dist_expr <= int(v.max_distance_km * 10) * u[key])

    # H1 每单恰好在"某一车次"或"压单"里二者其一
    for o in orders:
        terms = [var for (key, oid), var in y.items() if oid == o.id]
        m.Add(sum(terms) + uns[o.id] == 1)

    # H8 单趟 + 车籍只允许一个目标仓
    for v in vehicles:
        m.Add(sum(u[k] for k in u if k[0] == v.id) <= 1)

    # ---------------- 时间 ----------------
    for v, d in pairs:
        key = (v.id, d)
        oids = [o.id for o in inst.orders_of(d)]
        load_expr = sum(y[(key, oid)] * load_mm(inst.orders[oid], d) for oid in oids)
        for oid in oids:
            if (key, "S", oid) not in x:
                continue
            m.Add(s[oid] >= t0 + travel_mm(v.home, d, v) + load_expr + travel_mm(d, oid, v)
                  - BIG * (1 - x[(key, "S", oid)]))
        for i in oids:
            for j in oids:
                if i == j or (key, i, j) not in x:
                    continue
                m.Add(s[j] >= s[i] + service_mm(inst.orders[i]) + travel_mm(i, j, v)
                      - BIG * (1 - x[(key, i, j)]))
        for i in oids:
            if (key, i, "E") not in x:
                continue
            m.Add(sE[key] >= s[i] + service_mm(inst.orders[i]) + travel_mm(i, v.home, v)
                  - BIG * (1 - x[(key, i, "E")]))
        # H6 工时（含空驶、装货、服务、等待）
        m.Add(sE[key] >= t0)
        m.Add(sE[key] <= t0 + int(v.max_hours * 60) * MM + BIG * (1 - u[key]))

    # ---------------- 时间窗 ----------------
    for o in orders:
        m.Add(s[o.id] >= o.tw_start * MM)
        if o.hard:
            m.Add(s[o.id] <= o.tw_end * MM)
        else:
            m.Add(late[o.id] >= s[o.id] - o.tw_end * MM)
            m.Add(s[o.id] <= 1440 * MM)

    # ---------------- 目标（0.001 分）----------------
    obj = []
    for v, d in pairs:
        key = (v.id, d)
        obj.append(u[key] * int(round(v.fixed_cost * 100)) * 1000)
        for (kk, i, j), var in x.items():
            if kk != key or (i == "S" and j == "E"):
                continue
            a = d if i == "S" else i
            b = v.home if j == "E" else j
            cpk = int(round(v.cost_per_km * 10))          # 分 / 0.1km
            obj.append(var * dm(a, b) * cpk * 1000)
        obj.append(u[key] * dm(v.home, d) * int(round(v.cost_per_km * 10)) * 1000)
    for o in orders:
        if not o.hard:
            obj.append(late[o.id] * pen_cents_milli)
        obj.append(uns[o.id] * int(round(inst.unserved_penalty * 100)) * 1000)
    m.Minimize(sum(obj))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    status = solver.Solve(m)
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT 未找到可行解：{name}")

    routes: List[Route] = []
    for v, d in pairs:
        key = (v.id, d)
        if solver.Value(u[key]) == 0:
            continue
        nxt = {i: j for (kk, i, j), var in x.items() if kk == key and solver.Value(var) == 1}
        seq, cur = [], "S"
        while cur in nxt and len(seq) < 500:
            cur = nxt[cur]
            if cur == "E":
                break
            seq.append(cur)
        if seq:
            routes.append(Route(v.id, d, seq))

    obj_yuan = solver.ObjectiveValue() / 100000.0
    unserved = [o.id for o in orders if solver.Value(uns[o.id]) == 1]
    return routes, unserved, obj_yuan, name, (0.0 if status == cp_model.OPTIMAL else float("nan"))
