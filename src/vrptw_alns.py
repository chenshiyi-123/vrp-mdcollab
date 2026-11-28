"""单仓同构 VRPTW 的自适应大邻域搜索（ALNS），本文第 3 章的求解算法。

算法骨架（Røpke & Pisinger 2006 的 ALNS + 模拟退火接受准则）：

    构造初始解 → 循环 { 选破坏算子 → 移除若干订单 → 修复算子插回
                       → 受影响线路的车内局部搜索 → 模拟退火接受/拒绝 → 更新算子权重 }

与"通用 ALNS"相比，本实现针对第 3 章模型做了三处改造：

1. **硬窗违规一律判不可行**：``Packed.evaluate`` 对硬窗迟到直接返回 INF，
   候选解在插入阶段就被淘汰，等价于"可行性 > 成本"的字典序——这正是
   3.5.4 节要求写进论文的算法层落地方式；软窗迟到则按分钟计罚、允许进搜索。
2. **车辆数约束**：最多使用 m 辆车（m 即算例车队规模），开新线前先看余量；
   闲置车辆不产生固定成本，与目标函数 (1) 的 F·Σu_k 一致。
3. **成本只走 ``Packed.evaluate``**：固定成本 + 里程成本 + 软窗罚分一次算清，
   与精确模型 (1) 的口径完全一致，因此 gap 可以直接相除。

破坏算子（6 个）：随机 / 最差 / 时空相关(Shaw) / 整条线 / 连续片段(SISR 风格) /
              时间窗切片；
修复算子（2 个）：贪心插入 / regret-2 插入；
局部搜索：车内 2-opt + Or-opt（每轮只对受影响的线路做），收尾时再做
          跨线 relocate / swap / 2-opt* 打磨。

单位：成本元、距离 km、时间分钟。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from vrptw_core import INF, Packed, greedy_construct

# 未服务订单的惩罚（元/单）。第 3 章要求订单全覆盖，正常解里恒为 0；
# 给一个极大的数是为了让"漏单"在任何比较中都最先被淘汰。
UNSERVED_PENALTY = 1.0e9


@dataclass
class ALNSResult:
    """ALNS 的求解结果。"""

    routes: List[List[int]]
    # 每条车次的订单**下标**序列（对应 Packed 的下标）。

    cost: float
    # 目标值（元），与精确模型 (1) 同口径。

    history: List[float]
    # 每轮的"历史最优成本"，用于画收敛曲线。

    runtime: float
    # 耗时，秒。

    iterations: int
    # 实际迭代轮数。

    stats: Dict[str, object] = field(default_factory=dict)
    # 算子使用次数、改进次数等诊断信息。

    unserved: List[int] = field(default_factory=list)
    # 未能插入的订单下标（正常应为空；非空说明车队规模或参数不足）。


class ALNS:
    """单仓同构 VRPTW 的 ALNS 求解器。

    Args:
        P: 打包后的算例。
        max_routes: 可用车辆数；None 表示不限（按订单数兜底）。
        seed: 随机种子。
        iters: 最大迭代轮数。
        time_limit: 时间上限（秒），与 iters 先到先停；None 表示不限。
        polish_budget: 收尾跨线局部搜索的时间预算（秒）。
        verbose: 是否打印进度。
    """

    def __init__(
        self,
        P: Packed,
        max_routes: Optional[int] = None,
        seed: int = 0,
        iters: int = 3000,
        time_limit: Optional[float] = 60.0,
        polish_budget: Optional[float] = None,
        verbose: bool = False,
    ):
        self.P = P
        self.max_routes = int(max_routes) if max_routes else P.n
        self.rng = random.Random(seed)
        self.iters = iters
        self.time_limit = time_limit
        self.polish_budget = (
            polish_budget
            if polish_budget is not None
            else max(2.0, 0.15 * (time_limit or 30.0))
        )
        self.verbose = verbose

        # 路线成本缓存：同构车队下成本只取决于订单序列，key 用 tuple 即可。
        self._cache: Dict[Tuple[int, ...], float] = {}

        # 每个订单的 k 近邻（按距离），供 Shaw 相关移除使用。
        self._knn: List[List[int]] = [[] for _ in range(P.n + 1)]
        for i in range(1, P.n + 1):
            others = [j for j in range(1, P.n + 1) if j != i]
            others.sort(key=lambda j: P.D[i][j])
            self._knn[i] = others[: min(20, len(others))]

        self._stats: Dict[str, object] = {
            "ruin_used": {name: 0 for name in
                          ("random", "worst", "related", "route", "string", "time")},
            "repair_used": {"greedy": 0, "regret": 0},
            "improve_new_best": 0,
            "improve_current": 0,
            "accepted_worse": 0,
            "rejected": 0,
        }

    # ------------------------------------------------------------------ #
    # 成本与状态
    # ------------------------------------------------------------------ #
    def cost(self, seq: Sequence[int]) -> float:
        """一条车次的成本（带缓存）；不可行返回 INF。"""
        key = tuple(seq)
        c = self._cache.get(key)
        if c is None:
            c = self.P.cost(key)
            if len(self._cache) > 300_000:
                self._cache.clear()
            self._cache[key] = c
        return c

    def total(self, routes: List[List[int]], unassigned: List[int]) -> float:
        """整个解的成本：各线成本之和 + 漏单惩罚。"""
        tot = UNSERVED_PENALTY * len(unassigned)
        for r in routes:
            if not r:
                continue
            c = self.cost(r)
            if c == INF:
                return INF
            tot += c
        return tot

    # ------------------------------------------------------------------ #
    # 修复：插入算子
    # ------------------------------------------------------------------ #
    def _insertion_options(
        self, u: int, routes: List[List[int]]
    ) -> List[Tuple[float, int, int]]:
        """列出把订单 u 插入当前解的全部可行方案。

        Returns:
            [(delta_cost, route_index, position), ...]，按 delta 升序。
            route_index = -1 表示新开一条线（position 恒为 0）。
        """
        opts: List[Tuple[float, int, int]] = []
        for ri, r in enumerate(routes):
            base = self.cost(r)
            if base == INF:
                continue
            for pos in range(len(r) + 1):
                c = self.cost(r[:pos] + [u] + r[pos:])
                if c < INF:
                    opts.append((c - base, ri, pos))
        # 开新车：delta 是新线自身的成本（含固定成本），与"塞进已有线"可比，
        # 因为固定成本本来就是启用车要付的代价。
        if len(routes) < self.max_routes:
            c = self.cost([u])
            if c < INF:
                opts.append((c, -1, 0))
        opts.sort(key=lambda t: t[0])
        return opts

    def _apply_insertion(
        self,
        routes: List[List[int]],
        u: int,
        opt: Tuple[float, int, int],
        dirty: Set[int],
    ) -> None:
        """把 _insertion_options 选中的方案落到 routes 上，并标记受影响线路。"""
        _, ri, pos = opt
        if ri < 0:
            routes.append([u])
            dirty.add(len(routes) - 1)
        else:
            routes[ri].insert(pos, u)
            dirty.add(ri)

    def _repair_greedy(
        self, routes: List[List[int]], pool: List[int], dirty: Set[int]
    ) -> List[int]:
        """贪心插入：按"时间窗最紧优先"的顺序逐个插到最优位置。

        Returns:
            插不进去的订单列表（正常为空）。
        """
        left: List[int] = []
        # 时间窗越紧的越先插：迟到代价高、可选位置少。
        for u in sorted(pool, key=lambda i: self.P.l[i] - self.P.e[i]):
            opts = self._insertion_options(u, routes)
            if not opts:
                left.append(u)
                continue
            self._apply_insertion(routes, u, opts[0], dirty)
        return left

    def _repair_regret(
        self, routes: List[List[int]], pool: List[int], dirty: Set[int], k: int = 2
    ) -> List[int]:
        """regret-k 插入：优先插"再不插就没好位置"的订单。

        regret = 第 2..k+1 好位置的 delta 之和 − k × 最好 delta，
        即"次优方案比最优方案贵多少"。只有一个可行位置的订单 regret 记为 INF，
        最先被插入。
        """
        pending = list(pool)
        left: List[int] = []
        while pending:
            best_u = None
            best_regret = -INF
            best_opts: Optional[List[Tuple[float, int, int]]] = None
            for u in pending:
                opts = self._insertion_options(u, routes)
                if not opts:
                    continue
                if len(opts) == 1:
                    regret = INF
                else:
                    regret = sum(o[0] for o in opts[1 : k + 1]) - k * opts[0][0]
                if regret > best_regret:
                    best_regret, best_u, best_opts = regret, u, opts
            if best_u is None:
                break
            self._apply_insertion(routes, best_u, best_opts[0], dirty)
            pending.remove(best_u)
        left.extend(pending)
        return left

    # ------------------------------------------------------------------ #
    # 破坏算子
    # ------------------------------------------------------------------ #
    def _served(self, routes: List[List[int]]) -> List[int]:
        """当前解里被服务的全部订单下标。"""
        return [u for r in routes for u in r]

    def _ruin_size(self) -> int:
        """本轮的移除规模：随算例规模自适应（约 6%–30%，上限 30）。"""
        n = self.P.n
        lo = max(2, int(0.06 * n))
        hi = max(lo + 1, min(30, int(0.30 * n)))
        return min(n, self.rng.randint(lo, hi))

    def _ruin_random(self, routes: List[List[int]], q: int) -> List[int]:
        """随机移除 q 个订单（全局随机，不看位置）。"""
        ids = self._served(routes)
        return self.rng.sample(ids, min(q, len(ids)))

    def _ruin_worst(self, routes: List[List[int]], q: int) -> List[int]:
        """最差移除：移除"拿出来后这条线省得最多"的订单。

        用 u³ 的偏置随机选择而不是严格取前 q 个，避免每轮都删同一批订单。
        """
        gains: List[Tuple[float, int]] = []
        for r in routes:
            base = self.cost(r)
            for u in r:
                rest = [v for v in r if v != u]
                c = self.cost(rest) if rest else 0.0
                gains.append((base - c, u))
        gains.sort(key=lambda t: -t[0])
        chosen: List[int] = []
        while gains and len(chosen) < q:
            idx = int((self.rng.random() ** 3) * len(gains))
            chosen.append(gains.pop(min(idx, len(gains) - 1))[1])
        return chosen

    def _ruin_related(self, routes: List[List[int]], q: int) -> List[int]:
        """Shaw 相关移除：围绕一个种子订单，移除时空上最接近的一批订单。

        相关度 rel(i,j) = 1 / (1 + d_ij + 0.1·|e_i − e_j| + 10·[硬软属性不同])。
        """
        ids = self._served(routes)
        if not ids:
            return []
        seed_u = self.rng.choice(ids)
        P = self.P
        scored: List[Tuple[float, int]] = []
        for u in ids:
            rel = 1.0 / (
                1.0
                + P.D[seed_u][u]
                + 0.1 * abs(P.e[seed_u] - P.e[u])
                + (10.0 if P.hard[seed_u] != P.hard[u] else 0.0)
            )
            # 一点随机扰动，避免排序完全确定
            scored.append((rel * (0.9 + 0.2 * self.rng.random()), u))
        scored.sort(key=lambda t: -t[0])
        return [u for _, u in scored[:q]]

    def _ruin_route(self, routes: List[List[int]], q: int) -> List[int]:
        """整条线移除：随机挑一两条线，把它们服务过的订单全部拿出来。"""
        if len(routes) <= 1:
            return self._ruin_random(routes, q)
        order = list(range(len(routes)))
        self.rng.shuffle(order)
        chosen: List[int] = []
        for ri in order:
            chosen.extend(routes[ri])
            if len(chosen) >= q:
                break
        return chosen

    def _ruin_string(self, routes: List[List[int]], q: int) -> List[int]:
        """连续片段移除（SISR 风格）：在若干条线里各切掉一段连续的订单。

        整块腾空某一区域的时段，比逐点随机更容易跳出局部最优。
        """
        if not routes:
            return []
        order = list(range(len(routes)))
        self.rng.shuffle(order)
        chosen: List[int] = []
        for ri in order:
            r = routes[ri]
            if not r:
                continue
            seg_len = self.rng.randint(1, max(1, min(len(r), 8)))
            start = self.rng.randint(0, len(r) - seg_len)
            chosen.extend(r[start : start + seg_len])
            if len(chosen) >= q:
                break
        return chosen

    def _ruin_time(self, routes: List[List[int]], q: int) -> List[int]:
        """时间窗切片移除：随机取一个时刻，移除时间窗中点最接近它的订单。"""
        ids = self._served(routes)
        if not ids:
            return []
        t = self.rng.uniform(self.P.T0, self.P.T0 + self.P.Tmax)
        ids.sort(key=lambda i: abs((self.P.e[i] + self.P.l[i]) / 2 - t))
        return ids[:q]

    # ------------------------------------------------------------------ #
    # 局部搜索
    # ------------------------------------------------------------------ #
    def _improve_route(self, r: List[int]) -> List[int]:
        """单条线内的 2-opt + Or-opt，直到没有改进。

        Note:
            只接受**成本下降且可行**的移动；成本函数自带全部硬约束，
            因此这里不需要额外判可行。
        """
        if len(r) < 3:
            return r
        best = self.cost(r)
        guard = 0
        while guard < 50:
            guard += 1
            moved = False
            n = len(r)
            # 2-opt：反转 r[i..j]
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = r[:i] + r[i : j + 1][::-1] + r[j + 1 :]
                    c = self.cost(cand)
                    if c < best - 1e-9:
                        r, best, moved = cand, c, True
                        break
                if moved:
                    break
            if moved:
                continue
            # Or-opt：把长度 1..3 的片段搬到同一条线的其他位置
            for seg in (1, 2, 3):
                if len(r) <= seg:
                    continue
                done = False
                for i in range(len(r) - seg + 1):
                    block = r[i : i + seg]
                    rest = r[:i] + r[i + seg :]
                    for pos in range(len(rest) + 1):
                        if pos == i:
                            continue
                        cand = rest[:pos] + block + rest[pos:]
                        c = self.cost(cand)
                        if c < best - 1e-9:
                            r, best, moved, done = cand, c, True, True
                            break
                    if done:
                        break
                if done:
                    break
            if not moved:
                break
        return r

    def _polish(self, routes: List[List[int]], deadline: float) -> List[List[int]]:
        """跨线局部搜索：relocate / swap / 2-opt*，首次改进即接受。

        Args:
            routes: 当前解（会被原地修改并返回）。
            deadline: 时间截止点（time.time() 口径），超时立即停止。

        Note:
            复杂度 O(n²·len)，只在收尾（以及可选的定期打磨）时调用，
            放进每轮主循环会把时间预算吃光。
        """
        improved = True
        while improved:
            improved = False
            if time.time() > deadline:
                break

            # --- relocate：把一条线的一个订单搬到另一条线 ---
            for a in range(len(routes)):
                ra = routes[a]
                if len(ra) <= 1:
                    continue
                ca_cur = self.cost(ra)
                for i, u in enumerate(ra):
                    rest_a = ra[:i] + ra[i + 1 :]
                    ca_rest = self.cost(rest_a)
                    if ca_rest == INF:
                        continue
                    for b in range(len(routes)):
                        if a == b:
                            continue
                        rb = routes[b]
                        cb = self.cost(rb)
                        if cb == INF:
                            continue
                        for pos in range(len(rb) + 1):
                            cbn = self.cost(rb[:pos] + [u] + rb[pos:])
                            if cbn == INF:
                                continue
                            if ca_rest + cbn < ca_cur + cb - 1e-9:
                                routes[a] = rest_a
                                routes[b] = rb[:pos] + [u] + rb[pos:]
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                routes = [r for r in routes if r]
                continue

            # --- swap：交换两条线各一个订单 ---
            for a in range(len(routes)):
                for b in range(a + 1, len(routes)):
                    ra, rb = routes[a], routes[b]
                    base = self.cost(ra) + self.cost(rb)
                    done = False
                    for i in range(len(ra)):
                        for j in range(len(rb)):
                            na = ra[:i] + [rb[j]] + ra[i + 1 :]
                            nb = rb[:j] + [ra[i]] + rb[j + 1 :]
                            ca, cb = self.cost(na), self.cost(nb)
                            if ca < INF and cb < INF and ca + cb < base - 1e-9:
                                routes[a], routes[b] = na, nb
                                improved, done = True, True
                                break
                        if done:
                            break
                    if done:
                        break
                if improved:
                    break
            if improved:
                routes = [r for r in routes if r]
                continue

            # --- 2-opt*：两条线在某个位置"对调尾巴" ---
            for a in range(len(routes)):
                for b in range(a + 1, len(routes)):
                    ra, rb = routes[a], routes[b]
                    base = self.cost(ra) + self.cost(rb)
                    done = False
                    for i in range(len(ra) + 1):
                        for j in range(len(rb) + 1):
                            na = ra[:i] + rb[j:]
                            nb = rb[:j] + ra[i:]
                            if not na or not nb:
                                continue
                            ca, cb = self.cost(na), self.cost(nb)
                            if ca < INF and cb < INF and ca + cb < base - 1e-9:
                                routes[a], routes[b] = na, nb
                                improved, done = True, True
                                break
                        if done:
                            break
                    if done:
                        break
                if improved:
                    break
            routes = [r for r in routes if r]
        return [r for r in routes if r]

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def solve(self) -> ALNSResult:
        """执行 ALNS，返回最优解。"""
        P = self.P
        start = time.time()
        deadline = start + self.time_limit if self.time_limit else float("inf")

        # ---- 初始解：多次随机化贪心构造，取最好的一次 ----
        n_starts = 4 if P.n <= 60 else 2
        best_routes: List[List[int]] = []
        best_unassigned: List[int] = []
        best_cost = INF
        for k in range(n_starts):
            routes, _ = greedy_construct(
                P, max_routes=self.max_routes, seed=k, randomized=True
            )
            routes = [r for r in routes if r]
            served = {u for r in routes for u in r}
            unassigned = [i for i in range(1, P.n + 1) if i not in served]
            c = self.total(routes, unassigned)
            if c < best_cost:
                best_routes, best_unassigned, best_cost = routes, unassigned, c

        cur_routes = [list(r) for r in best_routes]
        cur_unassigned = list(best_unassigned)
        cur_cost = best_cost
        history = [best_cost]

        # ---- 模拟退火温度：初温让"差 5%"的解有 50% 概率被接受 ----
        t_start = max(0.05 * best_cost / math.log(2.0), 1e-3)
        t_end = max(1e-4 * best_cost, 1e-6)
        cool = (t_end / t_start) ** (1.0 / max(1, self.iters))
        temp = t_start

        # ---- 自适应算子权重（Røpke & Pisinger 的分段打分） ----
        ruin_ops = [
            ("random", self._ruin_random),
            ("worst", self._ruin_worst),
            ("related", self._ruin_related),
            ("route", self._ruin_route),
            ("string", self._ruin_string),
            ("time", self._ruin_time),
        ]
        w_ruin = [3.0, 3.0, 4.0, 2.0, 3.0, 2.0]
        s_ruin = [0.0] * len(ruin_ops)
        n_ruin = [0] * len(ruin_ops)

        w_rep = [3.0, 3.0]
        s_rep = [0.0, 0.0]
        n_rep = [0, 0]

        seg_len = 100          # 每 100 轮更新一次权重
        reaction = 0.1         # 反应系数
        sigma_best, sigma_cur, sigma_acc = 33.0, 9.0, 13.0

        it = 0
        while it < self.iters:
            if time.time() > deadline:
                break
            it += 1

            routes = [list(r) for r in cur_routes]
            unassigned = list(cur_unassigned)

            # ---- 破坏 ----
            ri = self.rng.choices(range(len(ruin_ops)), weights=w_ruin)[0]
            q = self._ruin_size()
            removed = ruin_ops[ri][1](routes, q)
            removed_set = set(removed)
            dirty: Set[int] = set()
            kept_routes: List[List[int]] = []
            for r in routes:
                kept = [u for u in r if u not in removed_set]
                if kept:
                    if len(kept) != len(r):
                        dirty.add(len(kept_routes))
                    kept_routes.append(kept)
            routes = kept_routes
            unassigned.extend(u for u in removed if u not in unassigned)

            # ---- 修复 ----
            pi_ = self.rng.choices([0, 1], weights=w_rep)[0]
            pool = list(unassigned)
            if pi_ == 0:
                unassigned = self._repair_greedy(routes, pool, dirty)
            else:
                unassigned = self._repair_regret(routes, pool, dirty, k=2)

            # ---- 车内局部搜索：只处理本次被改动过的线路 ----
            for idx in dirty:
                if idx < len(routes) and len(routes[idx]) >= 3:
                    routes[idx] = self._improve_route(routes[idx])
            routes = [r for r in routes if r]

            cand_cost = self.total(routes, unassigned)

            # ---- 接受准则 ----
            score = 0.0
            if cand_cost == INF:
                self._stats["rejected"] = int(self._stats["rejected"]) + 1
            elif cand_cost < best_cost - 1e-9:
                best_routes = [list(r) for r in routes]
                best_unassigned = list(unassigned)
                best_cost = cand_cost
                cur_routes, cur_unassigned, cur_cost = routes, unassigned, cand_cost
                score = sigma_best
                self._stats["improve_new_best"] = int(self._stats["improve_new_best"]) + 1
            elif cand_cost < cur_cost - 1e-9:
                cur_routes, cur_unassigned, cur_cost = routes, unassigned, cand_cost
                score = sigma_cur
                self._stats["improve_current"] = int(self._stats["improve_current"]) + 1
            else:
                accept_p = math.exp(-(cand_cost - cur_cost) / max(temp, 1e-9))
                if self.rng.random() < accept_p:
                    cur_routes, cur_unassigned, cur_cost = routes, unassigned, cand_cost
                    score = sigma_acc
                    self._stats["accepted_worse"] = int(self._stats["accepted_worse"]) + 1
                else:
                    self._stats["rejected"] = int(self._stats["rejected"]) + 1

            temp *= cool
            history.append(best_cost)

            # ---- 权重更新 ----
            s_ruin[ri] += score
            n_ruin[ri] += 1
            s_rep[pi_] += score
            n_rep[pi_] += 1
            if it % seg_len == 0:
                for idx in range(len(ruin_ops)):
                    if n_ruin[idx]:
                        w_ruin[idx] = max(
                            0.05,
                            (1 - reaction) * w_ruin[idx]
                            + reaction * s_ruin[idx] / n_ruin[idx],
                        )
                for idx in range(2):
                    if n_rep[idx]:
                        w_rep[idx] = max(
                            0.05,
                            (1 - reaction) * w_rep[idx]
                            + reaction * s_rep[idx] / n_rep[idx],
                        )
                s_ruin = [0.0] * len(ruin_ops)
                n_ruin = [0] * len(ruin_ops)
                s_rep = [0.0, 0.0]
                n_rep = [0, 0]

            if self.verbose and it % 500 == 0:
                print(
                    f"  [ALNS] it {it:5d}/{self.iters}  best {best_cost:.2f}  "
                    f"cur {cur_cost:.2f}  T {temp:.3f}  "
                    f"{time.time() - start:.1f}s"
                )

        # ---- 收尾：对历史最优解做一次完整跨线打磨 ----
        polish_deadline = time.time() + self.polish_budget
        best_routes = self._polish([list(r) for r in best_routes], polish_deadline)
        best_cost = self.total(best_routes, best_unassigned)

        # 统计算子使用情况（供论文分析"哪些算子起了作用"）
        stats = dict(self._stats)
        stats["ruin_weights"] = {
            name: round(w, 2) for (name, _), w in zip(ruin_ops, w_ruin)
        }
        stats["repair_weights"] = {
            "greedy": round(w_rep[0], 2),
            "regret": round(w_rep[1], 2),
        }

        return ALNSResult(
            routes=[r for r in best_routes if r],
            cost=best_cost,
            history=history,
            runtime=time.time() - start,
            iterations=it,
            stats=stats,
            unserved=list(best_unassigned),
        )


def solve(
    P: Packed,
    seed: int = 0,
    iters: int = 3000,
    time_limit: Optional[float] = 60.0,
    max_routes: Optional[int] = None,
    verbose: bool = False,
) -> ALNSResult:
    """便捷入口：对打包算例跑一次 ALNS。"""
    return ALNS(
        P,
        max_routes=max_routes,
        seed=seed,
        iters=iters,
        time_limit=time_limit,
        verbose=verbose,
    ).solve()
