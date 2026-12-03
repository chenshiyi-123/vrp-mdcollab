"""精确求解跨仓协同 MDVRPTW 的 MILP 模型（SciPy/HiGHS）。

调用 ``solve(inst)``，其中 ``inst`` 是 ``cordeau.build_instance`` 返回的
``Instance``。每台车从所属仓空驶到唯一装货仓，服务该仓绑定的订单后返回
所属仓；空驶段、配送段均计入成本、里程和工时。

SciPy 1.9+ 的 ``scipy.optimize.milp`` 使用 HiGHS 求解器。模型为连续时间
变量与二进制路径变量的标准 MILP，不对时间或成本做整数缩放。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass
class MilpResult:
    """MILP 求解结果；routes 为 (vehicle_id, target_depot, order_ids)。"""

    status: str
    objective: float
    bound: float
    proven: bool
    routes: List[Tuple[str, str, List[str]]]
    runtime: float
    n_vars: int
    n_constraints: int
    extra: Dict[str, object] = field(default_factory=dict)


def _require_scipy():
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "MILP 求解需要 SciPy 1.9 或更新版本（内置 HiGHS）；"
            "请安装 scipy。"
        ) from exc
    return Bounds, LinearConstraint, milp, coo_matrix


def solve(
    inst,
    time_limit: Optional[float] = 120.0,
    workers: Optional[int] = None,
    symmetry_break: bool = False,
    max_routes: Optional[int] = None,
    log: bool = False,
    hint: Optional[Sequence[Sequence[int]]] = None,
    soft_latest: Optional[Mapping[str, float]] = None,
) -> MilpResult:
    """构建并求解 MILP。

    ``soft_latest`` 可按订单 ID 指定软窗可接受迟到上限 L_i（分钟）。
    ``Instance/Order`` 当前没有该字段，未提供时以可工作的最晚时刻
    ``T0 + max_k(T_max,k)`` 作为 L_i。其余时间窗、服务时间、容量、成本、
    车队和距离数据直接从 ``Instance`` 解包。

    ``workers``、``symmetry_break`` 和 ``hint`` 仅为兼容同目录原求解接口；
    HiGHS 当前接口不使用这些参数。
    """
    # 兼容旧调用签名；SciPy 暴露的 HiGHS 接口不支持这三项控制参数。
    del workers, symmetry_break, hint
    Bounds, LinearConstraint, milp, coo_matrix = _require_scipy()

    depots = list(inst.depots.values())
    orders = list(inst.orders.values())
    vehicles = list(inst.vehicles.values())
    if max_routes is not None:
        vehicles = vehicles[:max(0, int(max_routes))]
    if not orders:
        return MilpResult("OPTIMAL", 0.0, 0.0, True, [], 0.0, 0, 0)
    if not vehicles:
        raise RuntimeError("算例有订单但没有可用车辆")

    D = [d.id for d in depots]
    I = [o.id for o in orders]
    K = [v.id for v in vehicles]
    depot = inst.depots
    order = inst.orders
    vehicle = inst.vehicles
    t0 = float(inst.day_start)
    horizon = t0 + max(float(v.max_hours) * 60.0 for v in vehicles)
    latest = {
        i: float((soft_latest or {}).get(i, max(horizon, float(order[i].tw_end))))
        for i in I if not order[i].hard
    }

    # 连续变量及其边界：s_i 是开始服务时刻，delta_i 是软窗迟到，tau_k 是回仓时刻。
    names: List[Tuple] = []
    objective: List[float] = []
    lower: List[float] = []
    upper: List[float] = []
    integrality: List[int] = []
    index: Dict[Tuple, int] = {}

    def add_var(key: Tuple, cost: float = 0.0, lb: float = 0.0,
                ub: float = np.inf, integer: bool = False) -> int:
        idx = len(names)
        names.append(key)
        index[key] = idx
        objective.append(float(cost))
        lower.append(float(lb))
        upper.append(float(ub))
        integrality.append(1 if integer else 0)
        return idx

    def dist(a: str, b: str) -> float:
        return float(inst.dist(a, b))

    def travel(a: str, b: str, v) -> float:
        return float(inst.travel_min(a, b, v.speed_kmh))

    def service(i: str) -> float:
        o = order[i]
        return float(o.volume_m3 * o.service_min_per_m3)

    # 决策变量：y 分配订单，z 选唯一装货仓；first/next/ret 串起首段、客户间弧和回仓弧。
    # u 表示车辆启用。每条路线仅在一个装货仓装货，最后回到车辆原属仓。
    y, z, first, nxt, ret, u = {}, {}, {}, {}, {}, {}
    for k in K:
        v = vehicle[k]
        u[k] = add_var(("u", k), v.fixed_cost, 0, 1, True)
        for d in D:
            if not any(order[i].depot == d for i in I):
                continue
            z[k, d] = add_var(("z", k, d), 0, 0, 1, True)
            for i in I:
                if order[i].depot == d:
                    first[k, d, i] = add_var(
                        ("first", k, d, i),
                        v.cost_per_km * (dist(v.home, d) + dist(d, i)),
                        0, 1, True,
                    )
        for i in I:
            y[k, i] = add_var(("y", k, i), 0, 0, 1, True)
            ret[k, i] = add_var(
                ("ret", k, i), v.cost_per_km * dist(i, v.home), 0, 1, True
            )
        for i in I:
            for j in I:
                if i != j and order[i].depot == order[j].depot:
                    nxt[k, i, j] = add_var(
                        ("next", k, i, j),
                        v.cost_per_km * dist(i, j), 0, 1, True,
                    )

    for i in I:
        o = order[i]
        s_ub = min(float(o.tw_end) if o.hard else horizon, horizon)
        if float(o.tw_start) > s_ub:
            raise RuntimeError(f"订单 {i} 的最早时间窗晚于可工作时段")
        add_var(("s", i), 0, float(o.tw_start), s_ub)
        if not o.hard:
            if latest[i] < float(o.tw_end):
                raise ValueError(f"软窗订单 {i} 的 L_i 早于理想截止时刻 tw_end")
            add_var(("delta", i), inst.soft_late_penalty, 0,
                    latest[i] - float(o.tw_end))
    for k in K:
        add_var(("tau", k), 0, 0, horizon)

    # Sparse linear constraints in lb <= A x <= ub form.
    row_idx: List[int] = []
    col_idx: List[int] = []
    coeff: List[float] = []
    row_lb: List[float] = []
    row_ub: List[float] = []

    def add_row(terms, lb=-np.inf, ub=np.inf):
        r = len(row_lb)
        for key, value in terms.items():
            if value:
                row_idx.append(r)
                col_idx.append(index[key])
                coeff.append(float(value))
        row_lb.append(float(lb))
        row_ub.append(float(ub))

    # (1) 每个订单恰好服务一次。
    for i in I:
        add_row({("y", k, i): 1 for k in K}, 1, 1)

    for k in K:
        v = vehicle[k]
        # (2) 启用车辆恰好选择一个装货仓；选中的仓恰好对应一条首客户弧。
        terms = {("z", k, d): 1 for kk, d in z if kk == k}
        terms[("u", k)] = -1
        add_row(terms, 0, 0)
        for d in D:
            if (k, d) not in z:
                continue
            terms = {("first", k, d, i): 1 for kk, dd, i in first if kk == k and dd == d}
            terms[("z", k, d)] = -1
            add_row(terms, 0, 0)

        for i in I:
            # (3) 订单只可由其固定归属仓装货的车辆服务（车辆可先从原属仓空驶支援）。
            add_row({("y", k, i): 1, ("z", k, order[i].depot): -1}
                    if (k, order[i].depot) in z else {("y", k, i): 1}, ub=0)
            incoming = {("y", k, i): -1}
            for d in D:
                if (k, d, i) in first:
                    incoming[("first", k, d, i)] = 1
            for j in I:
                if (k, j, i) in nxt:
                    incoming[("next", k, j, i)] = 1
            add_row(incoming, 0, 0)

            outgoing = {("y", k, i): -1, ("ret", k, i): 1}
            for j in I:
                if (k, i, j) in nxt:
                    outgoing[("next", k, i, j)] = 1
            add_row(outgoing, 0, 0)

        # (4) 各客户流量守恒，且启用车辆恰有一条末端弧返回自己的原属仓。
        terms = {("ret", k, i): 1 for i in I}
        terms[("u", k)] = -1
        add_row(terms, 0, 0)

        # (5) 容量上限；(6) 总里程含“原属仓→装货仓”、配送弧和“末客户→原属仓”。
        terms = {("y", k, i): order[i].volume_m3 for i in I}
        terms[("u", k)] = -float(v.capacity_m3 * inst.capacity_ratio)
        add_row(terms, ub=0)
        terms = {("u", k): -float(v.max_distance_km)}
        for d in D:
            for i in I:
                key = ("first", k, d, i)
                if key in index:
                    terms[key] = dist(v.home, d) + dist(d, i)
        for i in I:
            terms[("ret", k, i)] = dist(i, v.home)
            for j in I:
                if (k, i, j) in nxt:
                    terms[("next", k, i, j)] = dist(i, j)
        add_row(terms, ub=0)

    # (7) 时间递推：原属仓空驶至装货仓、装货后到首客、客户间服务衔接、末客回原属仓。
    for k in K:
        v = vehicle[k]
        for d in D:
            zkey = ("z", k, d)
            if zkey not in index:
                continue
            customers = [i for i in I if order[i].depot == d]
            # 装货时长按该车承担的该仓订单体积累计，体积系数取目标仓的装货效率。
            load_expr = {
                ("y", k, i): float(depot[d].load_min_per_m3 * order[i].volume_m3)
                for i in customers
            }
            departure = max(t0 + travel(v.home, d, v), float(depot[d].open_min))
            for i in customers:
                key = ("first", k, d, i)
                if key not in index:
                    continue
                # 首段时序约束；M 由该仓全部订单可能装货时长和客户最早时刻紧化。
                big_m = max(0.0, departure + sum(load_expr.values()) +
                            travel(d, i, v) - float(order[i].tw_start))
                terms = {("s", i): 1, key: -big_m}
                for qkey, amount in load_expr.items():
                    terms[qkey] = terms.get(qkey, 0) - amount
                add_row(terms, lb=departure + travel(d, i, v) - big_m)

        for i in I:
            for j in I:
                key = ("next", k, i, j)
                if key not in index:
                    continue
                big_m = max(0.0, float(order[i].tw_end if order[i].hard else horizon)
                            + service(i) + travel(i, j, v) - float(order[j].tw_start))
                add_row({("s", j): 1, ("s", i): -1, key: -big_m},
                        lb=service(i) + travel(i, j, v) - big_m)

            rkey = ("ret", k, i)
            big_m = max(0.0, horizon + service(i) + travel(i, v.home, v))
            add_row({("tau", k): 1, ("s", i): -1, rkey: -big_m},
                    lb=service(i) + travel(i, v.home, v) - big_m)

        # (8) 回仓时刻不超过车辆班次上限；tau 的绝对时刻以 T0 为起点。
        add_row({("tau", k): 1, ("u", k): -float(v.max_hours * 60.0)}, ub=t0)

    # (9) 软窗迟到量 delta >= s_i - 理想截止时刻，且服务时刻不得超过可接受上限 L_i。
    for i in I:
        o = order[i]
        if o.hard:
            continue
        add_row({("delta", i): 1, ("s", i): -1}, lb=-float(o.tw_end))
        add_row({("s", i): 1}, ub=latest[i])

    A = coo_matrix((coeff, (row_idx, col_idx)), shape=(len(row_lb), len(names))).tocsr()
    options = {"disp": bool(log)}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    start = perf_counter()
    # 交给 HiGHS 分支定界；只有 status=OPTIMAL 才表示已证明全局最优。
    result = milp(
        c=np.asarray(objective), integrality=np.asarray(integrality),
        bounds=Bounds(np.asarray(lower), np.asarray(upper)),
        constraints=LinearConstraint(A, np.asarray(row_lb), np.asarray(row_ub)),
        options=options,
    )
    runtime = perf_counter() - start
    statuses = {0: "OPTIMAL", 1: "LIMIT", 2: "INFEASIBLE", 3: "UNBOUNDED", 4: "ERROR"}
    status = statuses.get(int(result.status), str(result.status))
    if result.x is None:
        raise RuntimeError(f"MILP 求解未找到可行解（{status}）：{result.message}")

    routes: List[Tuple[str, str, List[str]]] = []
    for k in K:
        if result.x[index[("u", k)]] < 0.5:
            continue
        target = next(d for d in D if ("z", k, d) in index and
                      result.x[index[("z", k, d)]] > 0.5)
        first_i = next(i for i in I if ("first", k, target, i) in index and
                       result.x[index[("first", k, target, i)]] > 0.5)
        seq, current = [], first_i
        while current not in seq:
            seq.append(current)
            next_i = next((j for j in I if ("next", k, current, j) in index and
                           result.x[index[("next", k, current, j)]] > 0.5), None)
            if next_i is None:
                break
            current = next_i
        routes.append((k, target, seq))

    bound = float(result.fun)
    if getattr(result, "mip_dual_bound", None) is not None:
        bound = float(result.mip_dual_bound)
    return MilpResult(
        status=status, objective=float(result.fun), bound=bound,
        proven=int(result.status) == 0, routes=routes, runtime=runtime,
        n_vars=len(names), n_constraints=len(row_lb),
        extra={"message": str(result.message), "mip_gap": getattr(result, "mip_gap", None)},
    )
