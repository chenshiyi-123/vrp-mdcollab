"""精确模型（OR-Tools CP-SAT）：在小算例上求最优解，用于给 ALNS 计算 gap。

建模思路（"整车调拨"的关键）：
    把"车 k 去 d 仓装货"展开成虚拟车次 (k, d)：
        S(k,d) 起点在 d 仓，E(k,d) 终点在 h(k) 仓；
        h(k) -> d 的空驶距离与时间直接算进初值；
        每台真实车最多启用一个虚拟车次：Σ_d u[k,d] ≤ 1。
    于是"车-仓指派"和"仓内路径"被同一个模型耦合，不需要两段式求解。

单位约定（全部整数，避免 CP-SAT 浮点误差）：
    时间 = 毫分钟（1 分钟 = 1000）
    体积 = 升（1 m³ = 1000 L）
    距离 = 分米（0.1 km）
    成本 = 0.001 分（即 1e-5 元）

调用前提：
    - 仅适用于小规模算例（建议订单数 ≤ 15、车辆数 ≤ 5），
      更大规模在 60 s 内很难证明最优；
    - 第一阶段（只做配送、禁止调拨）应传 allow_support=False，
      此时每辆车只有 (v, v.home) 一个虚拟车次，模型退化为各仓独立 VRPTW。
"""
from __future__ import annotations

from typing import List, Tuple

from ortools.sat.python import cp_model

from evaluator import Route
from instance import Instance

# 时间单位换算：1 分钟 = 1000 毫分钟。
MM = 1000

# 时间大 M：2000 分钟，远大于单日 1440 分钟，用于松弛未选中弧的时间约束。
BIG = 2000 * MM


def solve(
    inst: Instance,
    allow_support: bool = True,
    time_limit: float = 60.0,
    workers: int = 8,
) -> Tuple[List[Route], float, str, float]:
    """用 CP-SAT 求解算例，返回路线、未服务订单、目标值与求解状态。

    Args:
        inst: 算例对象。
        allow_support: 是否允许车辆跨仓调拨。
            True  时每辆车有 |D| 个候选虚拟车次 (k, d)；
            False 时每辆车只有 (k, k.home) 一个候选，模型退化为各仓独立 VRPTW。
            第一阶段应传 False。
        time_limit: 求解时间上限，单位：秒。超时后返回当前最好可行解。
        workers: CP-SAT 并行搜索线程数。

    Returns:
        实际返回一个 5 元组：
            routes     List[Route]  每条被启用的车次（车辆、目标仓、订单顺序）
            unserved   List[str]    未被服务、被标记为压单的订单 id 列表
            obj_yuan   float        目标值，单位：元
            status     str          CP-SAT 状态名（OPTIMAL / FEASIBLE / ...）
            gap        float        若状态为 OPTIMAL 返回 0.0，否则返回 nan

        注意：函数签名中的类型注解 Tuple[List[Route], float, str, float]
        只列了 4 个类型，与实际返回的 5 个元素不一致，属于原代码的注解笔误。
        调用方按 5 元组解包即可。

    Raises:
        RuntimeError: CP-SAT 在时间上限内未找到任何可行解。
    """
    m = cp_model.CpModel()

    depots = list(inst.depots)
    vehicles = list(inst.vehicles.values())
    orders = list(inst.orders.values())

    # 当日最早出车时刻，单位：毫分钟。
    t0 = inst.day_start * MM

    # 软窗罚系数，单位：分/分钟。
    # 乘以 late（毫分钟）后得到 0.001 分，与目标函数整体单位一致。
    pen_cents_milli = int(round(inst.soft_late_penalty * 100))

    # ---------- 单位换算辅助函数 ----------

    def dm(a: str, b: str) -> int:
        """两节点距离，单位：分米（0.1 km）。"""
        return int(round(inst.dist(a, b) * 10))

    def travel_mm(a: str, b: str, v) -> int:
        """两节点行驶时间，单位：毫分钟。速度取车辆自身速度。"""
        return int(round(inst.travel_min(a, b, v.speed_kmh) * MM))

    def service_mm(o) -> int:
        """客户处卸货时长，单位：毫分钟。"""
        return int(round(o.volume_m3 * o.service_min_per_m3 * MM))

    def load_mm(o, d) -> int:
        """仓库 d 装订单 o 的装货时长，单位：毫分钟。"""
        return int(round(inst.depots[d].load_min_per_m3 * o.volume_m3 * MM))

    def liters(o) -> int:
        """订单体积，单位：升。"""
        return int(round(o.volume_m3 * 1000))

    def cap_l(v) -> int:
        """车辆有效容积（已乘 capacity_ratio），单位：升。"""
        return int(round(v.capacity_m3 * inst.capacity_ratio * 1000))

    # ---------------- 变量 ----------------

    # 虚拟车次候选集合：每辆车 × 每个允许的目标仓。
    # allow_support=False 时，每辆车只保留 (v, v.home) 一个候选。
    pairs = []
    for v in vehicles:
        cands = [v.home] + (
            [d for d in depots if d != v.home] if allow_support else []
        )
        for d in cands:
            pairs.append((v, d))

    u, sE, x, y = {}, {}, {}, {}

    # 每个订单的开始服务时刻，单位：毫分钟。
    s = {o.id: m.NewIntVar(0, BIG, f"s_{o.id}") for o in orders}

    # 软窗订单的迟到分钟数，单位：毫分钟。
    # 上界 600 分钟是硬编码的，若某订单 tw_end 很早且允许晚到超过 600 分钟，
    # 该变量会被截断，导致罚分被低估。见文末"已知缺口"。
    late = {
        o.id: m.NewIntVar(0, 600 * MM, f"late_{o.id}")
        for o in orders
        if not o.hard
    }

    # 订单是否被压单/外协。允许压单与任务书 H1"订单完整服务"可能冲突，
    # 若业务要求强制全服务，应在调用前确认或在此处去掉该变量。
    uns = {o.id: m.NewBoolVar(f"uns_{o.id}") for o in orders}

    for v, d in pairs:
        key = (v.id, d)

        # u[key] = 1 表示虚拟车次 (v, d) 被启用。
        u[key] = m.NewBoolVar(f"u_{v.id}_{d}")

        # sE[key] = 该虚拟车次返回归属仓的时刻，单位：毫分钟。
        sE[key] = m.NewIntVar(0, BIG, f"sE_{v.id}_{d}")

        # 该虚拟车次可服务的订单：目标仓 d 的全部订单。
        oids = [o.id for o in inst.orders_of(d)]

        # 路径节点：S 为起点（d 仓），E 为终点（v.home），中间为客户订单。
        nodes = ["S"] + oids + ["E"]

        # 弧变量 x[key, i, j]：虚拟车次 key 是否走弧 i -> j。
        # 不创建 i == j、i == "E"、j == "S" 的弧。
        for i in nodes:
            for j in nodes:
                if i == j or i == "E" or j == "S":
                    continue
                x[(key, i, j)] = m.NewBoolVar(f"x_{v.id}_{d}_{i}_{j}")

        # 服务变量 y[key, oid]：虚拟车次 key 是否服务订单 oid。
        for oid in oids:
            y[(key, oid)] = m.NewBoolVar(f"y_{v.id}_{d}_{oid}")

        # 起终点成对：启用则该虚拟车次恰有一条从 S 出发、一条到达 E 的弧。
        m.Add(sum(x[(key, "S", j)] for j in oids + ["E"]) == u[key])
        m.Add(sum(x[(key, i, "E")] for i in oids + ["S"]) == u[key])

        # 流量守恒 + 服务变量一致：
        # 每个客户节点的入弧数 = 出弧数 = y[key, oid]。
        for oid in oids:
            m.Add(
                sum(
                    x[(key, i, oid)]
                    for i in ["S"] + [q for q in oids if q != oid]
                )
                == y[(key, oid)]
            )
            m.Add(
                sum(
                    x[(key, oid, j)]
                    for j in ["E"] + [q for q in oids if q != oid]
                )
                == y[(key, oid)]
            )

        # H4 80% 容积：被服务订单总体积 <= 有效容积 × u[key]。
        m.Add(
            sum(y[(key, oid)] * liters(inst.orders[oid]) for oid in oids)
            <= cap_l(v) * u[key]
        )

        # H5 里程：去程空驶 + 配送段 + 回程空驶。
        # 去程空驶距离单独用 u[key] 计入，配送段和回程由弧变量累加。
        dist_expr = dm(v.home, d) * u[key]
        for (kk, i, j), var in x.items():
            if kk != key:
                continue
            a = d if i == "S" else i
            b = v.home if j == "E" else j
            # S -> E 直接空跑不计配送距离；该情况只在 u=1 但无订单时出现。
            if i == "S" and j == "E":
                continue
            dist_expr += var * dm(a, b)
        m.Add(dist_expr <= int(v.max_distance_km * 10) * u[key])

    # H1 每单恰好在"某一虚拟车次"或"压单"里二者其一。
    for o in orders:
        terms = [var for (key, oid), var in y.items() if oid == o.id]
        m.Add(sum(terms) + uns[o.id] == 1)

    # H8 单趟：每辆真实车最多启用一个虚拟车次。
    for v in vehicles:
        m.Add(sum(u[k] for k in u if k[0] == v.id) <= 1)

    # ---------------- 时间约束 ----------------

    for v, d in pairs:
        key = (v.id, d)
        oids = [o.id for o in inst.orders_of(d)]

        # 该虚拟车次的总装货时长（所有被服务订单的装货时间之和）。
        # 装货是一次性在 d 仓全部完成后再出发，因此对第一个客户也计入全部装货时间。
        load_expr = sum(
            y[(key, oid)] * load_mm(inst.orders[oid], d) for oid in oids
        )

        # 第一个客户：出发时刻 = t0 + 去程空驶 + 装货 + d 到该客户。
        for oid in oids:
            if (key, "S", oid) not in x:
                continue
            m.Add(
                s[oid]
                >= t0
                + travel_mm(v.home, d, v)
                + load_expr
                + travel_mm(d, oid, v)
                - BIG * (1 - x[(key, "S", oid)])
            )

        # 客户之间：时间推进 = 前客户开始 + 服务时长 + 行驶时长。
        for i in oids:
            for j in oids:
                if i == j or (key, i, j) not in x:
                    continue
                m.Add(
                    s[j]
                    >= s[i]
                    + service_mm(inst.orders[i])
                    + travel_mm(i, j, v)
                    - BIG * (1 - x[(key, i, j)])
                )

        # 最后一个客户到 E：返回归属仓时刻。
        for i in oids:
            if (key, i, "E") not in x:
                continue
            m.Add(
                sE[key]
                >= s[i]
                + service_mm(inst.orders[i])
                + travel_mm(i, v.home, v)
                - BIG * (1 - x[(key, i, "E")])
            )

        # H6 工时：返回时刻 <= t0 + max_hours × 60 分钟。
        # u[key]=0 时用 BIG 松弛，约束不生效。
        m.Add(sE[key] >= t0)
        m.Add(
            sE[key]
            <= t0 + int(v.max_hours * 60) * MM + BIG * (1 - u[key])
        )

    # ---------------- 时间窗约束 ----------------

    for o in orders:
        # 早到等待：开始服务时刻不早于 tw_start。
        m.Add(s[o.id] >= o.tw_start * MM)
        if o.hard:
            # 硬窗：开始服务时刻不晚于 tw_end。
            m.Add(s[o.id] <= o.tw_end * MM)
        else:
            # 软窗：迟到分钟数 >= 开始 − tw_end，罚分进目标。
            m.Add(late[o.id] >= s[o.id] - o.tw_end * MM)
            # 软窗订单的开始时刻限制在 24h 内，防止求解器给出跨日解。
            m.Add(s[o.id] <= 1440 * MM)

    # ---------------- 目标函数（单位：0.001 分） ----------------

    obj = []
    for v, d in pairs:
        key = (v.id, d)

        # 固定启用成本。
        obj.append(u[key] * int(round(v.fixed_cost * 100)) * 1000)

        # 配送段 + 回程的变动成本。
        for (kk, i, j), var in x.items():
            if kk != key or (i == "S" and j == "E"):
                continue
            a = d if i == "S" else i
            b = v.home if j == "E" else j
            cpk = int(round(v.cost_per_km * 10))  # 分 / 0.1 km
            obj.append(var * dm(a, b) * cpk * 1000)

        # 去程空驶的变动成本（去程弧不在 x 中，单独计）。
        obj.append(
            u[key]
            * dm(v.home, d)
            * int(round(v.cost_per_km * 10))
            * 1000
        )

    for o in orders:
        # 软窗罚分。
        if not o.hard:
            obj.append(late[o.id] * pen_cents_milli)
        # 压单/外协惩罚。
        obj.append(uns[o.id] * int(round(inst.unserved_penalty * 100)) * 1000)

    m.Minimize(sum(obj))

    # ---------------- 求解 ----------------

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    status = solver.Solve(m)
    name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT 未找到可行解：{name}")

    # ---------------- 从解中还原路线 ----------------

    routes: List[Route] = []
    for v, d in pairs:
        key = (v.id, d)
        if solver.Value(u[key]) == 0:
            continue

        # 构建 "当前节点 -> 下一节点" 的映射，只保留被选中的弧。
        nxt = {
            i: j
            for (kk, i, j), var in x.items()
            if kk == key and solver.Value(var) == 1
        }

        # 从 S 出发沿弧追踪，直到 E。
        # 长度上限 500 是防御性限制，正常情况下路径长度不超过订单数 + 2。
        seq, cur = [], "S"
        while cur in nxt and len(seq) < 500:
            cur = nxt[cur]
            if cur == "E":
                break
            seq.append(cur)

        if seq:
            routes.append(Route(v.id, d, seq))

    # 目标值从 0.001 分换算为元：1 元 = 100 分 = 100000 × 0.001 分。
    obj_yuan = solver.ObjectiveValue() / 100000.0

    # 压单清单。
    unserved = [o.id for o in orders if solver.Value(uns[o.id]) == 1]

    # gap：OPTIMAL 时为 0，否则为 nan（CP-SAT 不直接给出最优性间隙）。
    gap = 0.0 if status == cp_model.OPTIMAL else float("nan")

    return routes, unserved, obj_yuan, name, gap