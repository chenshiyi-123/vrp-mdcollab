"""ALNS：破坏-修复 + 模拟退火接受。一套代码同时支持独立调度与跨仓协同两种模式。

模式开关 allow_support：
    False -> 车辆只能服务本仓订单，即"各仓独立调度"基线；
    True  -> 允许整车调拨到其他仓装货，即"跨仓协同"。

为什么允许"订单不服务"：
    真实业务里运力不足时只能压单或临租外协，代价远高于一次调拨。
    因此把未满足订单记为高额惩罚，独立调度与协同调度才可比。
    若强制所有订单必须服务，自有车够用时调拨只会增加空驶，协同必然输。

算法结构：
    初始解：按仓、按时间窗排序后贪心填充，再用 regret-2 补压单；
    破坏算子：随机 / 最差 / 相关(Shaw) / 整条车次 / 合并同仓车次 / 拆支援块；
    修复算子：贪心插入 / regret-2 插入（含"启用闲置车开新线"，协同即由此长出）；
    接受准则：模拟退火；
    局部搜索：车内 2-opt。

单位约定：
    成本单位元；时间单位分钟；距离单位 km；体积单位 m³。
    所有成本计算委托给 evaluator.evaluate_route，本模块不重复实现时间轴。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from evaluator import Route, evaluate_route
from instance import Instance

INF = float("inf")


@dataclass
class State:
    """ALNS 的解状态。

    routes 中的每条 Route 是一辆被启用的车及其服务顺序；
    unserved 是未被任何路线服务、被标记为压单的订单 id 列表。
    """

    routes: List[Route] = field(default_factory=list)
    # 已启用的车次列表。每条 Route 的 orders 非空。

    unserved: List[str] = field(default_factory=list)
    # 压单订单 id 列表。这些订单不计入任何路线，但计入总成本的压单惩罚。

    def copy(self) -> "State":
        """深拷贝当前状态。

        routes 中每条 Route 通过 Route.copy() 复制，orders 列表被新建；
        unserved 列表也被新建。修改副本不会影响原状态。
        """
        return State([r.copy() for r in self.routes], list(self.unserved))

    def served(self) -> set:
        """返回当前已被服务（出现在任一路线中）的订单 id 集合。"""
        return {o for r in self.routes for o in r.orders}


class ALNS:
    """自适应大邻域搜索求解器。

    通过 allow_support 开关在"各仓独立调度"与"跨仓协同"两种模式间切换，
    两种模式共享同一套破坏-修复-接受框架，仅修复时是否允许启用跨仓车辆不同。
    """

    def __init__(
        self,
        inst: Instance,
        allow_support: bool = True,
        seed: int = 0,
        iters: int = 2000,
        time_limit: float | None = None,
    ):
        """构造求解器。

        Args:
            inst: 算例对象。
            allow_support: 是否允许车辆跨仓调拨。
                False 时，修复算子只考虑订单所属仓的闲置车辆；
                True  时，修复算子可以考虑任意仓的闲置车辆（产生调拨）。
            seed: 随机种子，控制算子选择、破坏采样等所有随机性。
            iters: 最大迭代次数。达到该次数或 time_limit 任一满足即停止。
            time_limit: 时间上限，单位：秒。None 表示不限制。
        """
        self.inst = inst
        self.allow_support = allow_support
        self.rng = random.Random(seed)
        self.iters = iters
        self.time_limit = time_limit
        self.vehicles = list(inst.vehicles.values())
        self.penalty = inst.unserved_penalty
        # 路线成本缓存。key 为 (车辆, 目标仓, 订单顺序元组)。
        # 订单顺序敏感：同一组订单不同顺序会分别缓存。
        self._cache: Dict[tuple, float] = {}

    # ---------------- 基础 ----------------

    def _cost(self, vehicle: str, target: str, orders: List[str]) -> float:
        """评估一条路线的成本，带缓存。

        Args:
            vehicle: 车辆 id。
            target: 装货仓库 id。
            orders: 按访问顺序排列的订单 id 列表。

        Returns:
            路线总成本（固定 + 变动 + 软窗罚分）；不可行时返回 INF。

        Note:
            缓存 key 使用 tuple(orders)，订单顺序不同视为不同 key。
            缓存超过 40 万条时整体清空，不是 LRU 淘汰；
            大算例时可能频繁清空导致性能抖动。
        """
        key = (vehicle, target, tuple(orders))
        c = self._cache.get(key)
        if c is None:
            ev = evaluate_route(self.inst, Route(vehicle, target, list(orders)))
            c = ev.cost if ev.feasible else INF
            if len(self._cache) > 400_000:
                self._cache.clear()
            self._cache[key] = c
        return c

    def total(self, st: State) -> float:
        """计算整个状态的总成本。

        Args:
            st: 解状态。

        Returns:
            总成本 = 压单惩罚 × 压单数 + 各路线成本之和。
            任一路线不可行时返回 INF，表示该状态不可接受。
        """
        tot = self.penalty * len(st.unserved)
        for r in st.routes:
            c = self._cost(r.vehicle, r.target, r.orders)
            if c == INF:
                return INF
            tot += c
        return tot

    @staticmethod
    def _used(st: State) -> set:
        """返回当前状态中已被启用的车辆 id 集合。"""
        return {r.vehicle for r in st.routes}

    # ---------------- 初始解 ----------------

    def _construct(self) -> State:
        """构造初始解。

        按仓库逐个处理：该仓订单按时间窗开始时刻升序排序，
        依次尝试追加到当前正在填充的路线；追加失败则封存当前路线、
        换下一辆本仓车辆开新线；本仓车辆用尽后，剩余订单进压单。

        Returns:
            初始 State。保证每条路线单独可行，但可能包含压单。

        Note:
            初始解只使用本仓车辆，即使 allow_support=True 也不会产生调拨。
            跨仓调拨完全依赖后续修复算子"启用闲置车开新线"产生。
            车辆池顺序取自 inst.vehicles.values()，未按容量排序；
            小车型先被启用时，大订单可能放不下而进压单。
        """
        st = State()
        for d in self.inst.depots.values():
            orders = sorted(
                self.inst.orders_of(d.id), key=lambda o: (o.tw_start, o.tw_end)
            )
            pool = [v for v in self.vehicles if v.home == d.id]
            i, cur = 0, None
            for o in orders:
                placed = False
                while True:
                    if cur is None:
                        # 尝试用车辆池中下一辆车开新线。
                        if i >= len(pool):
                            break
                        cand = Route(pool[i].id, d.id, [o.id])
                        if (
                            self._cost(cand.vehicle, cand.target, cand.orders)
                            < INF
                        ):
                            cur, placed = cand, True
                            break
                        i += 1
                        continue
                    # 尝试把订单追加到当前路线末尾。
                    trial = cur.copy()
                    trial.orders.append(o.id)
                    if (
                        self._cost(trial.vehicle, trial.target, trial.orders)
                        < INF
                    ):
                        cur, placed = trial, True
                        break
                    # 追加失败：封存当前路线，换下一辆车开新线。
                    st.routes.append(cur)
                    cur, i = None, i + 1
                if not placed:
                    st.unserved.append(o.id)
            if cur is not None:
                st.routes.append(cur)
        # 过滤空路线（防御性，正常流程不会产生）。
        st.routes = [r for r in st.routes if r.orders]
        return st

    # ---------------- 插入 ----------------

    def _insert_best(self, st: State, oid: str):
        """为单个订单寻找成本增量最小的插入位置。

        Args:
            st: 当前状态。
            oid: 待插入订单 id。

        Returns:
            (delta, route_idx, pos, new_vehicle) 或 None。
            delta: 插入带来的成本增量；
            route_idx: 插入到已有路线的索引；-1 表示新启用车辆；
            pos: 插入到路线 orders 中的位置；
            new_vehicle: 新启用车辆的 id；插入已有路线时为 None。
            若所有位置都不可行，返回 None。

        Note:
            已有路线的 delta = 新路线成本 − 原路线成本，不含固定成本
            （固定成本已在原路线成本中）；
            新启用车辆的 delta 直接取该车单独服务此订单的总成本，含固定成本。
            两者可比，因为新车的固定成本是启用它的真实代价。
        """
        o = self.inst.orders[oid]
        best = None

        # 尝试插入到已有路线。
        for i, r in enumerate(st.routes):
            if r.target != o.depot:
                continue
            base = self._cost(r.vehicle, r.target, r.orders)
            if base == INF:
                continue
            for pos in range(len(r.orders) + 1):
                seq = r.orders[:pos] + [oid] + r.orders[pos:]
                c = self._cost(r.vehicle, r.target, seq)
                if c == INF:
                    continue
                delta = c - base
                if best is None or delta < best[0]:
                    best = (delta, i, pos, None)

        # 尝试启用闲置车辆开新线。
        used = self._used(st)
        for v in self.vehicles:
            if v.id in used:
                continue
            # 独立调度模式下，闲置车只能服务本仓订单。
            if v.home != o.depot and not self.allow_support:
                continue
            c = self._cost(v.id, o.depot, [oid])
            if c == INF:
                continue
            if best is None or c < best[0]:
                best = (c, -1, 0, v.id)
        return best

    def _apply(self, st: State, oid: str, ins) -> None:
        """把 _insert_best 返回的插入方案应用到状态上。

        Args:
            st: 当前状态。
            oid: 被插入的订单 id。
            ins: _insert_best 的返回值，非 None。
        """
        _, i, pos, newv = ins
        if newv is not None:
            st.routes.append(Route(newv, self.inst.orders[oid].depot, [oid]))
        else:
            st.routes[i].orders.insert(pos, oid)
        if oid in st.unserved:
            st.unserved.remove(oid)

    def _insert_greedy(self, st: State, pool: List[str]) -> None:
        """贪心插入：按时间窗结束时刻升序逐个插入。

        Args:
            st: 当前状态，原地修改。
            pool: 待插入订单 id 列表。
        """
        for oid in sorted(pool, key=lambda x: self.inst.orders[x].tw_end):
            ins = self._insert_best(st, oid)
            if ins is not None:
                self._apply(st, oid, ins)
            elif oid not in st.unserved:
                st.unserved.append(oid)

    def _insert_regret2(self, st: State, pool: List[str]) -> None:
        """regret-2 插入：每轮选择"第二好与最好插入成本差距最大"的订单优先插入。

        Args:
            st: 当前状态，原地修改。
            pool: 待插入订单 id 列表。

        Note:
            只有一个可行插入位置的订单，regret 设为 1e7，优先插入。
            该值是硬编码的，当前算例成本量级下足够大；
            若成本量级超过 1e7，需调大该值。
        """
        pending = list(pool)
        while pending:
            best_choice, best_regret = None, -INF
            for oid in pending:
                o = self.inst.orders[oid]
                deltas = []
                # 收集插入已有路线的所有可行增量。
                for i, r in enumerate(st.routes):
                    if r.target != o.depot:
                        continue
                    base = self._cost(r.vehicle, r.target, r.orders)
                    for pos in range(len(r.orders) + 1):
                        seq = r.orders[:pos] + [oid] + r.orders[pos:]
                        c = self._cost(r.vehicle, r.target, seq)
                        if c < INF:
                            deltas.append((c - base, i, pos, None))
                # 收集启用闲置车辆的增量。
                used = self._used(st)
                for v in self.vehicles:
                    if v.id in used or (
                        v.home != o.depot and not self.allow_support
                    ):
                        continue
                    c = self._cost(v.id, o.depot, [oid])
                    if c < INF:
                        deltas.append((c, -1, 0, v.id))
                if not deltas:
                    continue
                deltas.sort(key=lambda z: z[0])
                regret = (
                    (deltas[1][0] - deltas[0][0]) if len(deltas) > 1 else 1e7
                )
                if regret > best_regret:
                    best_regret, best_choice = regret, (oid, deltas[0])
            if best_choice is None:
                break
            oid, ins = best_choice
            self._apply(st, oid, ins)
            pending.remove(oid)
        # 剩余无法插入的订单进压单。
        for oid in pending:
            if oid not in st.unserved:
                st.unserved.append(oid)

    # ---------------- 破坏算子 ----------------

    def _destroy_random(self, st: State) -> List[str]:
        """随机移除 10%—30% 的订单。"""
        ids = [o for r in st.routes for o in r.orders]
        if not ids:
            return []
        k = max(1, int(len(ids) * self.rng.uniform(0.1, 0.3)))
        return self.rng.sample(ids, min(k, len(ids)))

    def _destroy_worst(self, st: State) -> List[str]:
        """移除"节省成本最多"的 15% 订单。

        对每个订单计算移除它后该路线成本的下降量，降序排序后取前 15%。
        单独占一条路线的订单，移除 gain 包含整条路线固定成本，优先被移除。
        """
        gains = []
        for r in st.routes:
            base = self._cost(r.vehicle, r.target, r.orders)
            for oid in r.orders:
                rest = [o for o in r.orders if o != oid]
                # 路线为空时直接记 0，不能调用 _cost（空车次会被判不可行）。
                c = self._cost(r.vehicle, r.target, rest) if rest else 0.0
                gains.append((base - c, oid))
        if not gains:
            return []
        gains.sort(reverse=True)
        return [
            oid for _, oid in gains[: max(1, int(len(gains) * 0.15))]
        ]

    def _destroy_related(self, st: State) -> List[str]:
        """Shaw 相关移除：随机选一个种子订单，移除与其时空最相近的 15%—35% 订单。

        相关度 = 距离 + 时间窗开始时刻差 × 0.05；不同仓额外加 15。
        注意变量名 seed 是"种子订单"，与随机种子无关。
        """
        ids = [o for r in st.routes for o in r.orders]
        if not ids:
            return []
        seed = self.inst.orders[self.rng.choice(ids)]
        scored = []
        for oid in ids:
            o = self.inst.orders[oid]
            score = (
                self.inst.dist(seed.id, oid)
                + abs(seed.tw_start - o.tw_start) * 0.05
            )
            if o.depot != seed.depot:
                score += 15.0
            scored.append((score, oid))
        scored.sort()
        k = max(1, int(len(ids) * self.rng.uniform(0.15, 0.35)))
        return [oid for _, oid in scored[:k]]

    def _destroy_route(self, st: State) -> List[str]:
        """随机移除一整条车次的全部订单。至少保留一条路线，否则无法执行。"""
        if len(st.routes) <= 1:
            return []
        return list(self.rng.choice(st.routes).orders)

    def _destroy_merge(self, st: State) -> List[str]:
        """移除同一仓中订单最少的一条车次的全部订单。

        意图：腾出一辆车。修复时这些订单可能被并入同仓另一条路线，
        从而空出一辆本仓车辆，为跨仓调拨创造条件。
        allow_support=False 时该算子仍会被调用，但腾出的车不会调拨，
        只会闲置，属于无效搜索预算。
        """
        by_depot: Dict[str, List[Route]] = {}
        for r in st.routes:
            by_depot.setdefault(r.target, []).append(r)
        cands = [rs for rs in by_depot.values() if len(rs) >= 2]
        if not cands:
            return []
        rs = self.rng.choice(cands)
        return list(min(rs, key=lambda x: len(x.orders)).orders)

    def _destroy_support(self, st: State) -> List[str]:
        """移除最多两条调拨车次的全部订单。

        仅当 allow_support=True 时可能产生非空结果；
        独立调度模式下所有路线 target == home，blocks 为空。
        """
        blocks = [
            r for r in st.routes
            if r.target != self.inst.vehicles[r.vehicle].home
        ]
        if not blocks:
            return []
        return [o for r in blocks[:2] for o in r.orders]

    def _remove(self, st: State, ids: List[str]) -> None:
        """从所有路线中移除指定订单，并把它们加入压单清单。

        Args:
            st: 当前状态，原地修改。
            ids: 待移除订单 id 列表。

        Note:
            移除后为空的路线会被删除（车辆不再启用，固定成本归零）。
            已在 unserved 中的订单不会重复添加。
        """
        drop = set(ids)
        for r in st.routes:
            r.orders = [o for o in r.orders if o not in drop]
        st.routes = [r for r in st.routes if r.orders]
        st.unserved.extend(i for i in ids if i not in st.unserved)

    # ---------------- 局部搜索 ----------------

    def _local_search(self, st: State) -> None:
        """对每条路线内部做 2-opt 反转，直到无改进或达到轮数上限。

        仅做车内 2-opt，不做跨路线 relocate/swap。
        跨路线改进完全依赖破坏-修复算子。
        每条路线最多 20 轮改进，防止长路线无限循环。
        """
        for r in st.routes:
            if len(r.orders) < 3:
                continue
            improved, guard = True, 0
            while improved and guard < 20:
                improved, guard = False, guard + 1
                base = self._cost(r.vehicle, r.target, r.orders)
                for i in range(len(r.orders) - 1):
                    for j in range(i + 1, len(r.orders)):
                        seq = (
                            r.orders[:i]
                            + r.orders[i:j + 1][::-1]
                            + r.orders[j + 1:]
                        )
                        c = self._cost(r.vehicle, r.target, seq)
                        if c < base - 1e-6:
                            r.orders, base, improved = seq, c, True
                            break
                    if improved:
                        break

    # ---------------- 主循环 ----------------

    def solve(self) -> Tuple[List[Route], List[str], float, List[float]]:
        """运行 ALNS 主循环。

        Returns:
            (best.routes, best.unserved, best_cost, history)。
            best_cost 是 total(best) 的值，包含压单惩罚；
            若需要纯运输成本，应从 best_cost 中减去
            penalty × len(best.unserved)。
            history 是每轮迭代后的历史最优成本序列，长度 ≤ iters
            （不可行候选被 continue 时不记录）。

        主循环流程：
            1. 构造初始解，用 regret-2 尝试补回初始压单；
            2. 根据初始成本设定模拟退火初温、末温、降温系数；
            3. 每轮：选算子 → 破坏 → 移除 → 修复 → 局部搜索 → 计算成本；
            4. 按模拟退火准则接受或拒绝候选解；
            5. 记录历史最优，温度衰减。
        """
        cur = self._construct()
        if cur.unserved:
            # 初始构造比较贪心，用 regret-2 尝试把压单补回来。
            self._insert_regret2(cur, list(cur.unserved))
        cur_cost = self.total(cur)
        best, best_cost = cur.copy(), cur_cost
        history = [best_cost]

        # 模拟退火温度：初温为初始成本的 2%，末温为 0.05%，几何降温。
        t0 = max(cur_cost * 0.02, 1.0)
        t_end = max(cur_cost * 0.0005, 0.5)
        cool = (t_end / t0) ** (1.0 / max(self.iters, 1))
        temp = t0
        start = time.time()

        # 算子集合与固定权重。allow_support=False 时去掉 support 算子。
        ops = ["rand", "worst", "related", "route", "merge"] + (
            ["support"] if self.allow_support else []
        )
        weights = [3, 3, 3, 2, 2] + ([2] if self.allow_support else [])

        for _ in range(self.iters):
            if self.time_limit and time.time() - start > self.time_limit:
                break
            cand = cur.copy()
            op = self.rng.choices(ops, weights=weights)[0]
            removed = {
                "rand": self._destroy_random,
                "worst": self._destroy_worst,
                "related": self._destroy_related,
                "route": self._destroy_route,
                "merge": self._destroy_merge,
                "support": self._destroy_support,
            }[op](cand)
            self._remove(cand, removed)

            # 修复池 = 本次破坏的订单 + 历史遗留压单。
            # 必须包含历史压单，否则压单一旦产生就再也回不来。
            pool = list(cand.unserved)
            # 压单多时用贪心（快），压单少时 40% 概率用 regret-2（质量高）。
            if len(pool) > 25 or self.rng.random() >= 0.6:
                self._insert_greedy(cand, pool)
            else:
                self._insert_regret2(cand, pool)
            self._local_search(cand)

            c = self.total(cand)
            if c == INF:
                # 修复后仍有不可行路线，直接丢弃，但温度照常衰减。
                temp *= cool
                continue
            # 模拟退火接受准则：更好必接受，更差以 exp(-Δ/T) 概率接受。
            if c < cur_cost - 1e-9 or self.rng.random() < math.exp(
                -(c - cur_cost) / max(temp, 1e-9)
            ):
                cur, cur_cost = cand, c
                if c < best_cost - 1e-9:
                    best, best_cost = cand.copy(), c
            history.append(best_cost)
            temp *= cool

        return best.routes, best.unserved, best_cost, history