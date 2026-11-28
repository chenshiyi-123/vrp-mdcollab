"""单仓同构 VRPTW 的紧凑数据结构、**快速路线评估器**与贪心构造。

为什么单独写一个评估器，而不直接用 ``evaluator.evaluate_route``？
    后者会为每个停靠点生成 Stop 对象、构造 dataclass、返回完整时刻表，
    适合"最终方案落地"，但 ALNS 每轮要调用上万次，开销太大。
    本模块把算例压成纯数组（下标 0 = 仓库，1..n = 订单），只算
    "可行？成本多少？"，速度大约快一个数量级。

两者会不会算出不一样的结果？
    语义被刻意写成一一对应（容量 → 装货 → 逐站行驶/等待/卸货 → 回程 →
    里程 → 工时 → 成本）。``selftest.py`` 会在随机路线上逐条比对两个实现，
    一旦分叉立刻报错。**最终方案一律用 evaluator/validator 复核**，
    快速评估器只作为搜索内循环。

单位：距离 km、体积 m³、时间分钟（时刻从当日 0:00 起算）、成本元。
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from evaluator import Route
from instance import Instance

INF = float("inf")

# 浮点比较容差：体积/m³ 与分钟量级下的求和误差。
EPS = 1e-9


class RouteEval(NamedTuple):
    """一条车次的快速评估结果（无停靠点明细）。"""

    feasible: bool
    # 是否满足全部硬约束。

    cost: float
    # 总成本 = 固定启用成本 + 里程成本 + 软窗迟到罚分；不可行时为 INF。

    dist: float
    # 全天累计里程（含回程），km。

    late: float
    # 软窗累计迟到分钟。

    load: float
    # 装载体积，m³。

    ret: float
    # 回仓时刻，分钟。


INFEASIBLE_EVAL = RouteEval(False, INF, 0.0, 0.0, 0.0, 0.0)


@dataclass
class Packed:
    """把 Instance 压成的纯数组视图（单仓、同构车队）。

    所有下标都是整数：0 是仓库，1..n 是订单。数组比字典查询快很多，
    是 ALNS 能在 100 客户规模上跑几千轮的前提。
    """

    n: int
    # 订单数。

    ids: List[str]
    # 下标 → 订单 id；ids[0] 为仓库 id。

    D: List[List[float]]
    # D[i][j] 距离，km（已含绕行系数）。

    T: List[List[float]]
    # T[i][j] 行驶时间，分钟。

    q: List[float]
    # 体积，m³；q[0] = 0。

    e: List[float]
    # 时间窗开始，分钟；e[0] = 0。

    l: List[float]
    # 时间窗结束，分钟；l[0] = 0。

    svc: List[float]
    # 卸货时长，分钟；svc[0] = 0。等于 α_i·q_i。

    hard: List[bool]
    # 是否硬时间窗；hard[0] = True。

    Q: float
    # 单车有效容积 ρQ，m³。

    L: float
    # 单车最大里程，km。

    Tmax: float
    # 单司机最大工时，分钟。

    T0: float
    # 出车时刻，分钟。

    F: float
    # 固定启用成本，元/车。

    c: float
    # 单位里程成本，元/km。

    pi: float
    # 软窗迟到惩罚，元/min。

    beta: float
    # 仓库装货时间系数，min/m³。

    close: float
    # 仓库截单时刻，分钟（装货完成不得晚于它）。

    speed: float
    # 平均速度，km/h。

    # ---------- 基础查询 ----------

    def single_feasible(self, i: int) -> bool:
        """判断"客户 i 单独占一条线"是否可行（用于构造前体检）。"""
        return self.evaluate([i]).feasible

    def evaluate(self, seq: Sequence[int]) -> RouteEval:
        """评估一条车次。

        Args:
            seq: 按访问顺序排列的订单下标（1..n），不得为空。

        Returns:
            RouteEval。不可行时 cost 为 INF。

        评估顺序与 ``evaluator.evaluate_route`` 完全一致，任一硬约束失败立即返回：
            1. 空车次（调用方不应传空序列）
            2. 容积 ≤ ρQ
            3. 装货完成 ≤ 仓库截单时刻
            4. 逐客户：行驶 → 早到等待 → 硬窗检查（软窗累计迟到）→ 卸货
            5. 回程
            6. 里程 ≤ L
            7. 工时 ≤ T_max
        """
        if not seq:
            return INFEASIBLE_EVAL

        q, e, l, svc, hard = self.q, self.e, self.l, self.svc, self.hard
        D, T = self.D, self.T

        load = 0.0
        for i in seq:
            load += q[i]
        if load > self.Q + EPS:
            return INFEASIBLE_EVAL

        clock = self.T0 + self.beta * load
        if clock > self.close + EPS:
            return INFEASIBLE_EVAL

        dist = 0.0
        late = 0.0
        pos = 0
        for i in seq:
            dist += D[pos][i]
            clock += T[pos][i]
            start = clock if clock > e[i] else e[i]
            if start > l[i] + EPS:
                if hard[i]:
                    return INFEASIBLE_EVAL
                late += start - l[i]
            clock = start + svc[i]
            pos = i

        dist += D[pos][0]
        clock += T[pos][0]

        if dist > self.L + EPS:
            return INFEASIBLE_EVAL
        if clock - self.T0 > self.Tmax + EPS:
            return INFEASIBLE_EVAL

        return RouteEval(
            True,
            self.F + self.c * dist + self.pi * late,
            dist,
            late,
            load,
            clock,
        )

    def cost(self, seq: Sequence[int]) -> float:
        """只要成本的便捷入口；不可行返回 INF。"""
        return self.evaluate(seq).cost

    def feasible(self, seq: Sequence[int]) -> bool:
        """只要可行性的便捷入口。"""
        return self.evaluate(seq).feasible


def pack(inst: Instance) -> Packed:
    """把 Instance 压成 Packed 数组视图。

    Args:
        inst: 只含一个仓库、且车队同构的算例。

    Returns:
        Packed。

    Raises:
        ValueError: 算例含多个仓库，或车辆参数不一致（本模型只支持同构车队）。

    Note:
        订单顺序取 ``list(inst.orders.values())`` 的顺序，与 JSON 中的书写顺序一致，
        因此同一算例文件每次 pack 出来的下标都是稳定的。
    """
    if len(inst.depots) != 1:
        raise ValueError(
            f"{inst.name}: vrptw_core 只支持单仓算例，当前有 {len(inst.depots)} 个仓库"
        )

    depot = next(iter(inst.depots.values()))
    vehicles = list(inst.vehicles.values())
    if not vehicles:
        raise ValueError(f"{inst.name}: 算例没有车辆")
    v0 = vehicles[0]

    # 同构校验：除 id 外所有参数必须一致。
    for v in vehicles[1:]:
        same = (
            abs(v.capacity_m3 - v0.capacity_m3) < EPS
            and abs(v.max_distance_km - v0.max_distance_km) < EPS
            and abs(v.max_hours - v0.max_hours) < EPS
            and abs(v.fixed_cost - v0.fixed_cost) < EPS
            and abs(v.cost_per_km - v0.cost_per_km) < EPS
            and abs(v.speed_kmh - v0.speed_kmh) < EPS
            and v.home == v0.home
        )
        if not same:
            raise ValueError(
                f"{inst.name}: 检测到异构车辆（{v0.id} 与 {v.id} 参数不同），"
                "第 3 章模型要求同构车队；异构请走 3.7 的分组扩展"
            )

    orders = list(inst.orders.values())
    n = len(orders)

    ids = [depot.id] + [o.id for o in orders]
    q = [0.0] + [o.volume_m3 for o in orders]
    e = [0.0] + [float(o.tw_start) for o in orders]
    l = [0.0] + [float(o.tw_end) for o in orders]
    svc = [0.0] + [o.volume_m3 * o.service_min_per_m3 for o in orders]
    hard = [True] + [bool(o.hard) for o in orders]

    D = [[0.0] * (n + 1) for _ in range(n + 1)]
    T = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            d = inst.dist(ids[i], ids[j])
            D[i][j] = d
            T[i][j] = d / v0.speed_kmh * 60.0

    return Packed(
        n=n,
        ids=ids,
        D=D,
        T=T,
        q=q,
        e=e,
        l=l,
        svc=svc,
        hard=hard,
        Q=v0.capacity_m3 * inst.capacity_ratio,
        L=v0.max_distance_km,
        Tmax=v0.max_hours * 60.0,
        T0=float(inst.day_start),
        F=v0.fixed_cost,
        c=v0.cost_per_km,
        pi=inst.soft_late_penalty,
        beta=depot.load_min_per_m3,
        close=float(depot.close_min),
        speed=v0.speed_kmh,
    )


# --------------------------------------------------------------------------- #
# 构造：贪心顺序插入（同时用于车队规模估计）
# --------------------------------------------------------------------------- #
def greedy_construct(
    P: Packed,
    max_routes: Optional[int] = None,
    seed: int = 0,
    randomized: bool = False,
    candidate_k: Optional[int] = 20,
) -> Tuple[List[List[int]], List[int]]:
    """贪心顺序插入构造初始解（Solomon I1 的简化版）。

    做法：
        每开一条新线，先挑"离仓库最远的未服务客户"作种子（Solomon 的远端种子策略），
        然后反复把"插入代价最小的客户"塞进这条线，直到再也塞不进去；
        若车辆还有剩余，就再开一条线。

    Args:
        P: 打包后的算例。
        max_routes: 最多允许开几条线（即车队规模）；None 表示不限。
        seed: 随机种子，仅在 randomized=True 时影响种子客户的选择。
        randomized: 是否随机化种子客户（用于多起点构造）。
        candidate_k: 每轮只考虑"离当前线路尾节点最近的 k 个未服务客户"作为候选。
            这是纯粹的加速手段：n=100 时把构造从 O(n·len²) 降到 O(k·len²)，
            把算例构造时间从十几秒压到一秒以内。None 表示不剪枝（精确贪心），
            车队规模估计与最终可行性检查用 None 的那一版。

    Returns:
        (routes, unrouted)：routes 为若干条订单下标序列，
        unrouted 为在给定车辆数内塞不进去的订单（正常参数下为空）。

    Note:
        本函数只做"可行插入"，不追求质量；它的作用是 (1) 给 ALNS 一个可行起点，
        (2) 让 build_instance 用"实际开出的线数"反推一个够用的车队规模。
    """
    rng = random.Random(seed)
    free = [False] + [True] * P.n  # free[i] 表示订单 i 还没被安排
    remaining = P.n
    routes: List[List[int]] = []

    def cheapest_insertion(
        route: List[int],
    ) -> Optional[Tuple[float, int, List[int]]]:
        """在 route 中寻找"插入代价最小"的可行插入，返回 (delta, 客户, 新序列)。"""
        base = P.cost(route)
        if base == INF:  # 理论上不会发生
            return None
        # 候选集：离当前线路尾节点最近的 k 个未服务客户（k 见 candidate_k）。
        free_ids = [i for i in range(1, P.n + 1) if free[i]]
        if candidate_k is not None and len(free_ids) > candidate_k:
            tail = route[-1] if route else 0
            free_ids.sort(key=lambda i: P.D[tail][i])
            free_ids = free_ids[:candidate_k]
        best = None
        for u in free_ids:
            for pos in range(len(route) + 1):
                seq = route[:pos] + [u] + route[pos:]
                ev = P.evaluate(seq)
                if not ev.feasible:
                    continue
                delta = ev.cost - base
                if best is None or delta < best[0]:
                    best = (delta, u, seq)
        return best

    while remaining > 0 and (max_routes is None or len(routes) < max_routes):
        cands = [i for i in range(1, P.n + 1) if free[i]]
        # 远端种子：离仓库最远；randomized 时在"最远的一批"里随机取一个。
        if randomized:
            cands.sort(key=lambda i: -P.D[0][i])
            seed_i = rng.choice(cands[: max(1, min(5, len(cands)))])
        else:
            seed_i = max(cands, key=lambda i: P.D[0][i])

        if not P.single_feasible(seed_i):
            # 单车都不可行：直接放弃该订单，交由调用方报告（build_instance 会拦截）。
            free[seed_i] = False
            remaining -= 1
            continue

        route = [seed_i]
        free[seed_i] = False
        remaining -= 1

        while True:
            best = cheapest_insertion(route)
            if best is None:
                break
            _, u, seq = best
            route = seq
            free[u] = False
            remaining -= 1
        routes.append(route)

    unrouted = [i for i in range(1, P.n + 1) if free[i]]
    return routes, unrouted


def estimate_fleet_size(P: Packed) -> int:
    """用贪心构造估计"够用的车队规模"。

    Returns:
        贪心解开出的线数（至少 1）。

    Note:
        这是一个**上界估计**，不是最优用车数：贪心解用的车只会比最优多。
        车队规模取它再加 1，既能保证存在可行解，也给求解器留出合并余地。
        这里用 candidate_k=None 的精确贪心，保证估计出的线数真的能把所有订单装下。
    """
    routes, _ = greedy_construct(P, candidate_k=None)
    return max(len(routes), 1)


# --------------------------------------------------------------------------- #
# 与 Instance / Route 的互转
# --------------------------------------------------------------------------- #
def to_routes(P: Packed, seqs: Sequence[Sequence[int]]) -> List[Route]:
    """把下标序列转成 evaluator.Route 列表（装货仓恒为车辆归属仓）。"""
    out: List[Route] = []
    for k, seq in enumerate(seqs):
        if not seq:
            continue
        vid = f"V{k + 1:02d}"
        out.append(Route(vid, P.ids[0], [P.ids[i] for i in seq]))
    return out


def total_cost(P: Packed, seqs: Sequence[Sequence[int]]) -> Tuple[float, bool]:
    """计算一组车次的总成本与是否全部可行。"""
    tot = 0.0
    for seq in seqs:
        if not seq:
            continue
        ev = P.evaluate(seq)
        if not ev.feasible:
            return INF, False
        tot += ev.cost
    return tot, True


def summarize_routes(P: Packed, seqs: Sequence[Sequence[int]]) -> Dict[str, float]:
    """汇总一组车次的指标（成本、里程、迟到、用车数、装载率等）。"""
    tot_cost = tot_dist = tot_late = tot_load = 0.0
    used = 0
    max_ret = 0.0
    near_cap = near_dist = near_hour = 0
    for seq in seqs:
        if not seq:
            continue
        ev = P.evaluate(seq)
        if not ev.feasible:
            continue
        used += 1
        tot_cost += ev.cost
        tot_dist += ev.dist
        tot_late += ev.late
        tot_load += ev.load
        max_ret = max(max_ret, ev.ret)
        if ev.load >= 0.95 * P.Q:
            near_cap += 1
        if ev.dist >= 0.95 * P.L:
            near_dist += 1
        if ev.ret - P.T0 >= 0.95 * P.Tmax:
            near_hour += 1
    return {
        "cost": tot_cost,
        "distance_km": tot_dist,
        "late_min": tot_late,
        "vehicles_used": used,
        "load_rate": (tot_load / (used * P.Q)) if used and P.Q > 0 else 0.0,
        "max_return": max_ret,
        # 约束活跃度：有多少条线分别"用满了 95% 的容积 / 里程 / 工时"，
        # 论文里用来说明三类资源约束是否真的在起作用。
        "routes_near_capacity": near_cap,
        "routes_near_distance": near_dist,
        "routes_near_hours": near_hour,
    }
