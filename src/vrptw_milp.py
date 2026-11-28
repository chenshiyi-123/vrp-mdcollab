"""单仓同构 VRPTW 的精确模型（OR-Tools CP-SAT），对应数学建模第 3.4 节。

本模块**逐条实现** 3.4 节的 (1)–(16) 号公式，用于在 n ≤ 15 的小规模算例上
求得可证明的最优解，从而为 ALNS 提供"偏差 ≤ 10%"这条指标的分母。

模型（与论文公式编号一一对应）：

    min  Z = F·Σ_k u_k + c·Σ_k Σ_i Σ_j d_ij x_ijk + π·Σ_{i∈S} δ_i        (1)
    s.t.
    Σ_k Σ_{j≠i} x_ijk = 1                       ∀ i ∈ N                 (2)
    Σ_{j∈N} x_{0jk} = u_k,  Σ_{i∈N} x_{i0k} = u_k   ∀ k ∈ K              (3)(4)
    Σ_{i≠j} x_ijk = Σ_{h≠j} x_jhk               ∀ j ∈ N, k ∈ K          (5)
    Σ_i q_i (Σ_j x_ijk) ≤ ρQ·u_k                ∀ k ∈ K                 (6)
    s_j ≥ s_i + α_i q_i + t_ij − M_ij(1−x_ijk)  ∀ i≠j∈N, k              (7)
    s_j ≥ t_0 + β Σ_i q_i(Σ_h x_ihk) + t_0j − M_j(1−x_0jk)               (8)
    s_i ≥ e_i;  s_i ≤ l_i (i∈H);  δ_i ≥ s_i − l_i, δ_i ≥ 0 (i∈S)         (9)(10)(11)
    Σ_i Σ_j d_ij x_ijk ≤ L·u_k                  ∀ k ∈ K                 (12)
    τ_k ≥ s_i + α_i q_i + t_i0 − M_k(1−x_i0k)   ∀ i ∈ N, k               (13)
    τ_k ≤ t_0 + T_max + M(1−u_k)                ∀ k ∈ K                 (14)
    x ∈ {0,1}, u ∈ {0,1}, s,δ,τ ≥ 0;  s_i ≤ t_0 + T_max                  (15)(16)

大 M 全部按 3.5.2 节的**紧化上界**取，不用 10⁶；此外利用同构车队的对称性
加了 u_1 ≥ u_2 ≥ … 的对称性破除（同构下把"用了哪几辆车"排到前几号车总是合法的），
并对"无论如何都不可能成立的弧"做了安全剪枝，详见 `_arc_allowed`。

整数化（CP-SAT 只能处理整数）：
    时间 1 分钟 = 1000 毫分钟 (TS)；距离 1 km = 10000 单位 (DS)；
    金额 1 元 = 10⁶ 微元。误差分别小于 0.001 min / 0.0001 km / 10⁻⁶ 元，
    相对算例量级可忽略，且远小于任何有意义的成本差。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from instance import Instance
from vrptw_core import Packed, pack

# 时间缩放：1 分钟 = 1000 毫分钟。
TS = 1000
# 距离缩放：1 km = 10000 单位（即 0.1 m）。
DS = 10000


def _require_ortools():
    """惰性导入 OR-Tools；缺失时给出可操作的提示，而不是 ImportError 栈。"""
    try:
        from ortools.sat.python import cp_model  # noqa: F401

        return cp_model
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ImportError(
            "精确模型需要 OR-Tools。请在项目里执行：\n"
            "    python -m pip install ortools\n"
            "若只想跑启发式（ALNS），不需要安装它。"
        ) from exc


@dataclass
class MilpResult:
    """精确模型的求解结果。"""

    status: str
    # CP-SAT 状态名：OPTIMAL / FEASIBLE / INFEASIBLE / UNKNOWN。

    objective: float
    # 目标值（元）。OPTIMAL 时即可证明的最优值。

    bound: float
    # CP-SAT 给出的目标下界（元）。OPTIMAL 时等于 objective。

    proven: bool
    # 是否已证明最优。

    routes: List[List[int]]
    # 每个元素是一条车次的**订单下标**序列（对应 Packed 的下标）。

    runtime: float
    # 求解耗时，秒。

    n_vars: int
    # 变量个数（论文里报模型规模用）。

    n_constraints: int
    # 约束条数（论文里报模型规模用）。

    extra: Dict[str, object] = field(default_factory=dict)
    # 其他诊断信息（例如剪枝掉的弧数）。


def solve(
    inst: Instance,
    time_limit: float = 120.0,
    workers: int = 8,
    symmetry_break: bool = True,
    max_routes: Optional[int] = None,
    log: bool = False,
    hint: Optional[Sequence[Sequence[int]]] = None,
) -> MilpResult:
    """用 CP-SAT 精确求解单仓同构 VRPTW。

    Args:
        inst: 单仓、同构车队算例（第 3 章口径）。
        time_limit: 求解时间上限，秒。超时返回当前最好可行解与下界。
        workers: 并行搜索线程数；0 表示交给 CP-SAT 自适应。
        symmetry_break: 是否启用 u_1 ≥ u_2 ≥ … 对称性破除（同构下恒合法）。
        max_routes: 允许启用的车辆数上限；默认用算例里全部车辆。
        log: 是否打印 CP-SAT 搜索日志。
        hint: 可选的初始解（订单下标序列），作为 warm start 交给求解器。

    Returns:
        MilpResult。

    Raises:
        ImportError: 未安装 OR-Tools。
        RuntimeError: 模型无可行解，或求解器没能给出任何解。
    """
    cp_model = _require_ortools()

    P = pack(inst)
    n, m = P.n, len(inst.vehicles)
    if max_routes is not None:
        m = min(m, int(max_routes))

    model = cp_model.CpModel()

    t0 = int(round(P.T0 * TS))
    tmax = int(round(P.Tmax * TS))              # T_max，毫分钟
    horizon = t0 + tmax                          # 收工时刻
    qcap = int(round(P.Q * 1000))                # 有效容积，升
    Lmax = int(round(P.L * DS))                  # 里程上限，距离单位
    beta = P.beta

    # 目标系数（微元）
    F_u = int(round(P.F * 1e6))
    c_arc = int(round(P.c * 1e6 / DS))
    pi_late = int(round(P.pi * 1e6 / TS))

    # ---- 时间参数（毫分钟） ----
    def dist_u(i: int, j: int) -> int:
        """距离，距离单位。"""
        return int(round(P.D[i][j] * DS))

    def travel_ms(i: int, j: int) -> int:
        """行驶时间，毫分钟。"""
        return int(round(P.T[i][j] * TS))

    svc_ms = [int(round(s * TS)) for s in P.svc]
    e_ms = [int(round(x * TS)) for x in P.e]
    l_ms = [int(round(x * TS)) for x in P.l]
    q_liter = [int(round(x * 1000)) for x in P.q]

    # 每个订单开始时刻的紧上界：硬窗用 l_i，软窗用 t_0 + T_max（公式 (16)）。
    ub_s = [0] * (n + 1)
    for i in range(1, n + 1):
        ub_s[i] = l_ms[i] if P.hard[i] else horizon
        if e_ms[i] > ub_s[i]:
            raise RuntimeError(
                f"订单 {P.ids[i]} 的时间窗开始 {P.e[i]:.0f} 晚于其可服务上界 "
                f"{ub_s[i] / TS:.0f}（班次结束），该算例无解"
            )

    def arc_allowed(i: int, j: int) -> bool:
        """判断弧 i→j 是否**有可能**出现在可行解中（安全剪枝）。

        判据全部来自"最早到达"：s_i ≥ e_i 且服务时长固定，因此
            s_j ≥ e_i + α_i q_i + t_ij。
        若 j 是硬窗且上式已超过 l_j，这条弧永远不可能成立，可以安全删掉。
        软窗订单允许迟到，因此进入软窗的弧一律保留。
        回到仓库的弧同理：若最早返回都超过收工时刻，删掉。
        """
        earliest_arrive = e_ms[i] + svc_ms[i] + travel_ms(i, j)
        if not P.hard[j]:
            return True
        return earliest_arrive <= l_ms[j]

    # ---------------- 变量 ----------------
    u = [model.NewBoolVar(f"u_{k}") for k in range(m)]

    x: Dict[Tuple[int, int, int], object] = {}
    removed_arcs = 0
    for k in range(m):
        # 0 -> j
        for j in range(1, n + 1):
            # 装货至少要花 beta 时间，故首站最早到达 t0 + t_0j（不含装货）已可判死
            if P.hard[j] and t0 + travel_ms(0, j) > l_ms[j]:
                removed_arcs += 1
                continue
            x[(k, 0, j)] = model.NewBoolVar(f"x_{k}_0_{j}")
        # i -> 0
        for i in range(1, n + 1):
            if e_ms[i] + svc_ms[i] + travel_ms(i, 0) > horizon:
                removed_arcs += 1
                continue
            x[(k, i, 0)] = model.NewBoolVar(f"x_{k}_{i}_0")
        # i -> j
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if i == j:
                    continue
                if not arc_allowed(i, j):
                    removed_arcs += 1
                    continue
                x[(k, i, j)] = model.NewBoolVar(f"x_{k}_{i}_{j}")

    s = [
        model.NewIntVar(e_ms[i], ub_s[i], f"s_{i}") for i in range(n + 1)
    ]  # s[0] 不参与建模，仅占位
    delta = [
        model.NewIntVar(0, max(0, horizon - l_ms[i]), f"delta_{i}")
        for i in range(n + 1)
    ]
    tau = [model.NewIntVar(0, horizon, f"tau_{k}") for k in range(m)]

    # ---------------- 约束 ----------------
    # (2) 订单全覆盖且不重复
    for i in range(1, n + 1):
        terms = [
            x[(k, i, j)]
            for k in range(m)
            for j in range(0, n + 1)
            if (k, i, j) in x
        ]
        if not terms:
            raise RuntimeError(
                f"订单 {P.ids[i]} 没有可行出弧：该订单在给定班次/里程下无解"
            )
        model.Add(sum(terms) == 1)

    for k in range(m):
        # (3)(4) 起止于本仓
        model.Add(sum(x[(k, 0, j)] for j in range(1, n + 1) if (k, 0, j) in x) == u[k])
        model.Add(sum(x[(k, i, 0)] for i in range(1, n + 1) if (k, i, 0) in x) == u[k])

        # (5) 流量守恒
        for j in range(1, n + 1):
            inflow = [x[(k, i, j)] for i in range(0, n + 1) if (k, i, j) in x]
            outflow = [x[(k, j, h)] for h in range(0, n + 1) if (k, j, h) in x]
            model.Add(sum(inflow) == sum(outflow))

        # (6) 装载体积（y_ik 用 Σ_j x_ijk 直接展开，不再单设变量）
        load_expr = sum(
            q_liter[i] * x[(k, i, j)]
            for i in range(1, n + 1)
            for j in range(0, n + 1)
            if (k, i, j) in x
        )
        model.Add(load_expr <= qcap * u[k])

        # (12) 最大行驶里程
        dist_expr = sum(
            dist_u(i, j) * var for (kk, i, j), var in x.items() if kk == k
        )
        model.Add(dist_expr <= Lmax * u[k])

        # (8) 首站时间：出车 + 装货 + 行驶
        # 装货时长 β·Σ q_i y_ik，毫分钟。注意 β[min/m³]×q[m³]×TS[ms/min] 即毫分钟。
        load_ms_expr = sum(
            int(round(beta * P.q[i] * TS)) * x[(k, i, j)]
            for i in range(1, n + 1)
            for j in range(0, n + 1)
            if (k, i, j) in x
        )
        for j in range(1, n + 1):
            if (k, 0, j) not in x:
                continue
            # 3.5.2 的紧化取值：M_j = t_0 + β·ρQ + t_{0j} − e_j
            big = t0 + int(round(beta * P.Q * TS)) + travel_ms(0, j) - e_ms[j]
            if big <= 0:
                # 即使装满货、最早出发，也比 e_j 早，约束被 (9) 蕴含
                continue
            model.Add(
                s[j]
                >= t0 + load_ms_expr + travel_ms(0, j) - big * (1 - x[(k, 0, j)])
            )

        # (13) 回仓时刻
        # 3.5.2 的紧化取值：M_k = t_0 + T_max + α_i q_i + t_{i0}；
        # τ_k 的下界是 0，故这里的 M 用同样的量级即可把约束在 x=0 时完全松弛。
        for i in range(1, n + 1):
            if (k, i, 0) not in x:
                continue
            big = horizon + svc_ms[i] + travel_ms(i, 0)
            model.Add(
                tau[k]
                >= s[i] + svc_ms[i] + travel_ms(i, 0) - big * (1 - x[(k, i, 0)])
            )

        # (14) 工时上限：tau 的取值域已限制在 [0, t0+T_max]，
        # 因此 u_k=1 时 (14) 自动成立；u_k=0 时 tau 取 0 也不影响目标。
        # 这里再显式写一遍，保留与论文公式的对应关系。
        model.Add(tau[k] <= horizon)

    # (7) 站点间时间递推 + (11) 软窗迟到
    for k in range(m):
        for (kk, i, j), var in x.items():
            if kk != k or i == 0 or j == 0:
                continue
            big = ub_s[i] + svc_ms[i] + travel_ms(i, j) - e_ms[j]
            if big <= 0:
                # 最早到达即早于 e_j，约束被 (9) 蕴含
                continue
            model.Add(
                s[j] >= s[i] + svc_ms[i] + travel_ms(i, j) - big * (1 - var)
            )

    for i in range(1, n + 1):
        # (9) 早到等待：s_i ≥ e_i 已由变量下界保证
        # (10) 硬窗：s_i ≤ l_i 已由变量上界保证
        if not P.hard[i]:
            # (11) 软窗迟到量 δ_i ≥ s_i − l_i，δ_i ≥ 0
            model.Add(delta[i] >= s[i] - l_ms[i])

    # 冗余但有益的容量下界：至少要这么多车才能装完
    total_q = sum(q_liter[1:])
    if total_q > 0:
        lb_veh = -(-total_q // max(qcap, 1))  # 向上取整
        model.Add(sum(u) >= min(lb_veh, m))

    # 对称性破除：同构车队下总能假设"被启用的车排在前几号"
    if symmetry_break:
        for k in range(m - 1):
            model.Add(u[k] >= u[k + 1])

    # ---------------- 目标 (1) ----------------
    obj = []
    for k in range(m):
        obj.append(F_u * u[k])
    for (k, i, j), var in x.items():
        obj.append(c_arc * dist_u(i, j) * var)
    for i in range(1, n + 1):
        if not P.hard[i]:
            obj.append(pi_late * delta[i])
    model.Minimize(sum(obj))

    # ---------------- 求解 ----------------
    if hint:
        # warm start：把已知可行解的弧标记出来（不合法的忽略，CP-SAT 会自行修复）
        hinted = set()
        for seq in hint:
            prev = 0
            for node in seq:
                hinted.add((prev, node))
                prev = node
            hinted.add((prev, 0))
        for k in range(m):
            for (kk, i, j), var in x.items():
                if kk == k:
                    model.AddHint(var, 1 if (i, j) in hinted else 0)
            model.AddHint(u[k], 1 if k < len(hint) else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    if workers and workers > 0:
        solver.parameters.num_search_workers = int(workers)
    if log:
        solver.parameters.log_search_progress = True
    status = solver.Solve(model)
    name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT 未找到可行解（{name}），请检查算例参数")

    # ---------------- 还原路线 ----------------
    routes: List[List[int]] = []
    for k in range(m):
        if solver.Value(u[k]) == 0:
            continue
        nxt = {
            i: j
            for (kk, i, j), var in x.items()
            if kk == k and solver.Value(var) == 1
        }
        seq: List[int] = []
        cur = 0
        while cur in nxt and len(seq) <= n:
            cur = nxt[cur]
            if cur == 0:
                break
            seq.append(cur)
        if seq:
            routes.append(seq)

    return MilpResult(
        status=name,
        objective=solver.ObjectiveValue() / 1e6,
        bound=solver.BestObjectiveBound() / 1e6,
        proven=(status == cp_model.OPTIMAL),
        routes=routes,
        runtime=float(solver.WallTime()),
        n_vars=len(model.Proto().variables),
        n_constraints=len(model.Proto().constraints),
        extra={
            "removed_arcs": removed_arcs,
            "n_vehicles_available": m,
            "branches": solver.NumBranches(),
            "conflicts": solver.NumConflicts(),
        },
    )
