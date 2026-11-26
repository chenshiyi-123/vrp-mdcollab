"""ALNS：破坏-修复 + 模拟退火接受。一套代码同时解决研究点 1 和研究点 2。

开关 `allow_support`：
    False -> 车辆只能服务本仓订单 = 纪要里的"各仓独立调度"基线（研究点 1）
    True  -> 允许整车调拨到其他仓装货 = "跨仓协同"（研究点 2）

为什么允许"订单不服务"：
    真实业务里运力不足时只能压单或临租外协，代价远高于一次调拨。
    因此把"未满足订单"记为高额惩罚，独立调度与协同调度才可比 —— 否则
    只要自有车够用，调拨永远只会增加空驶，协同必然输（这个坑必须在开题时讲清）。

邻域设计（车-仓指派 与 仓内路径 两层耦合）：
    破坏：随机 / 最差 / 相关(Shaw) / 整条车次 / 支援块
    修复：贪心插入 / regret-2 插入（含"启用闲置车开新线"，支援即由此长出）
    接受：模拟退火
    局部：车内 2-opt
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
    routes: List[Route] = field(default_factory=list)
    unserved: List[str] = field(default_factory=list)

    def copy(self) -> "State":
        return State([r.copy() for r in self.routes], list(self.unserved))

    def served(self) -> set:
        return {o for r in self.routes for o in r.orders}


class ALNS:
    def __init__(
        self,
        inst: Instance,
        allow_support: bool = True,
        seed: int = 0,
        iters: int = 2000,
        time_limit: float | None = None,
    ):
        self.inst = inst
        self.allow_support = allow_support
        self.rng = random.Random(seed)
        self.iters = iters
        self.time_limit = time_limit
        self.vehicles = list(inst.vehicles.values())
        self.penalty = inst.unserved_penalty
        self._cache: Dict[tuple, float] = {}

    # ---------------- 基础 ----------------
    def _cost(self, vehicle: str, target: str, orders: List[str]) -> float:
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
        tot = self.penalty * len(st.unserved)
        for r in st.routes:
            c = self._cost(r.vehicle, r.target, r.orders)
            if c == INF:
                return INF
            tot += c
        return tot

    @staticmethod
    def _used(st: State) -> set:
        return {r.vehicle for r in st.routes}

    # ---------------- 初始解 ----------------
    def _construct(self) -> State:
        st = State()
        for d in self.inst.depots.values():
            orders = sorted(self.inst.orders_of(d.id), key=lambda o: (o.tw_start, o.tw_end))
            pool = [v for v in self.vehicles if v.home == d.id]
            i, cur = 0, None
            for o in orders:
                placed = False
                while True:
                    if cur is None:
                        if i >= len(pool):
                            break
                        cand = Route(pool[i].id, d.id, [o.id])
                        if self._cost(cand.vehicle, cand.target, cand.orders) < INF:
                            cur, placed = cand, True
                            break
                        i += 1
                        continue
                    trial = cur.copy()
                    trial.orders.append(o.id)
                    if self._cost(trial.vehicle, trial.target, trial.orders) < INF:
                        cur, placed = trial, True
                        break
                    st.routes.append(cur)
                    cur, i = None, i + 1
                if not placed:
                    st.unserved.append(o.id)
            if cur is not None:
                st.routes.append(cur)
        st.routes = [r for r in st.routes if r.orders]
        return st

    # ---------------- 插入 ----------------
    def _insert_best(self, st: State, oid: str):
        """返回 (delta, route_idx, pos, new_vehicle)；None 表示放不进去。"""
        o = self.inst.orders[oid]
        best = None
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
        used = self._used(st)
        for v in self.vehicles:
            if v.id in used:
                continue
            if v.home != o.depot and not self.allow_support:
                continue
            c = self._cost(v.id, o.depot, [oid])
            if c == INF:
                continue
            if best is None or c < best[0]:
                best = (c, -1, 0, v.id)
        return best

    def _apply(self, st: State, oid: str, ins) -> None:
        _, i, pos, newv = ins
        if newv is not None:
            st.routes.append(Route(newv, self.inst.orders[oid].depot, [oid]))
        else:
            st.routes[i].orders.insert(pos, oid)
        if oid in st.unserved:
            st.unserved.remove(oid)

    def _insert_greedy(self, st: State, pool: List[str]) -> None:
        for oid in sorted(pool, key=lambda x: self.inst.orders[x].tw_end):
            ins = self._insert_best(st, oid)
            if ins is not None:
                self._apply(st, oid, ins)
            elif oid not in st.unserved:
                st.unserved.append(oid)

    def _insert_regret2(self, st: State, pool: List[str]) -> None:
        pending = list(pool)
        while pending:
            best_choice, best_regret = None, -INF
            for oid in pending:
                o = self.inst.orders[oid]
                deltas = []
                for i, r in enumerate(st.routes):
                    if r.target != o.depot:
                        continue
                    base = self._cost(r.vehicle, r.target, r.orders)
                    for pos in range(len(r.orders) + 1):
                        seq = r.orders[:pos] + [oid] + r.orders[pos:]
                        c = self._cost(r.vehicle, r.target, seq)
                        if c < INF:
                            deltas.append((c - base, i, pos, None))
                used = self._used(st)
                for v in self.vehicles:
                    if v.id in used or (v.home != o.depot and not self.allow_support):
                        continue
                    c = self._cost(v.id, o.depot, [oid])
                    if c < INF:
                        deltas.append((c, -1, 0, v.id))
                if not deltas:
                    continue
                deltas.sort(key=lambda z: z[0])
                regret = (deltas[1][0] - deltas[0][0]) if len(deltas) > 1 else 1e7
                if regret > best_regret:
                    best_regret, best_choice = regret, (oid, deltas[0])
            if best_choice is None:
                break
            oid, ins = best_choice
            self._apply(st, oid, ins)
            pending.remove(oid)
        for oid in pending:
            if oid not in st.unserved:
                st.unserved.append(oid)

    # ---------------- 破坏算子 ----------------
    def _destroy_random(self, st: State) -> List[str]:
        ids = [o for r in st.routes for o in r.orders]
        if not ids:
            return []
        k = max(1, int(len(ids) * self.rng.uniform(0.1, 0.3)))
        return self.rng.sample(ids, min(k, len(ids)))

    def _destroy_worst(self, st: State) -> List[str]:
        gains = []
        for r in st.routes:
            base = self._cost(r.vehicle, r.target, r.orders)
            for oid in r.orders:
                rest = [o for o in r.orders if o != oid]
                c = self._cost(r.vehicle, r.target, rest) if rest else 0.0
                gains.append((base - c, oid))
        if not gains:
            return []
        gains.sort(reverse=True)
        return [oid for _, oid in gains[: max(1, int(len(gains) * 0.15))]]

    def _destroy_related(self, st: State) -> List[str]:
        ids = [o for r in st.routes for o in r.orders]
        if not ids:
            return []
        seed = self.inst.orders[self.rng.choice(ids)]
        scored = []
        for oid in ids:
            o = self.inst.orders[oid]
            score = self.inst.dist(seed.id, oid) + abs(seed.tw_start - o.tw_start) * 0.05
            if o.depot != seed.depot:
                score += 15.0
            scored.append((score, oid))
        scored.sort()
        k = max(1, int(len(ids) * self.rng.uniform(0.15, 0.35)))
        return [oid for _, oid in scored[:k]]

    def _destroy_route(self, st: State) -> List[str]:
        if len(st.routes) <= 1:
            return []
        return list(self.rng.choice(st.routes).orders)

    def _destroy_merge(self, st: State) -> List[str]:
        """同一仓的两条车次合并：腾出一台车，是"开调拨线"的前提动作。"""
        by_depot: Dict[str, List[Route]] = {}
        for r in st.routes:
            by_depot.setdefault(r.target, []).append(r)
        cands = [rs for rs in by_depot.values() if len(rs) >= 2]
        if not cands:
            return []
        rs = self.rng.choice(cands)
        return list(min(rs, key=lambda x: len(x.orders)).orders)

    def _destroy_support(self, st: State) -> List[str]:
        blocks = [r for r in st.routes if r.target != self.inst.vehicles[r.vehicle].home]
        if not blocks:
            return []
        return [o for r in blocks[:2] for o in r.orders]

    def _remove(self, st: State, ids: List[str]) -> None:
        drop = set(ids)
        for r in st.routes:
            r.orders = [o for o in r.orders if o not in drop]
        st.routes = [r for r in st.routes if r.orders]
        st.unserved.extend(i for i in ids if i not in st.unserved)

    # ---------------- 局部搜索 ----------------
    def _local_search(self, st: State) -> None:
        for r in st.routes:
            if len(r.orders) < 3:
                continue
            improved, guard = True, 0
            while improved and guard < 20:
                improved, guard = False, guard + 1
                base = self._cost(r.vehicle, r.target, r.orders)
                for i in range(len(r.orders) - 1):
                    for j in range(i + 1, len(r.orders)):
                        seq = r.orders[:i] + r.orders[i:j + 1][::-1] + r.orders[j + 1:]
                        c = self._cost(r.vehicle, r.target, seq)
                        if c < base - 1e-6:
                            r.orders, base, improved = seq, c, True
                            break
                    if improved:
                        break

    # ---------------- 主循环 ----------------
    def solve(self) -> Tuple[List[Route], List[str], float, List[float]]:
        cur = self._construct()
        if cur.unserved:                       # 先尽量用闲置车把压单补回来
            self._insert_regret2(cur, list(cur.unserved))
        cur_cost = self.total(cur)
        best, best_cost = cur.copy(), cur_cost
        history = [best_cost]

        t0 = max(cur_cost * 0.02, 1.0)
        t_end = max(cur_cost * 0.0005, 0.5)
        cool = (t_end / t0) ** (1.0 / max(self.iters, 1))
        temp = t0
        start = time.time()
        ops = ["rand", "worst", "related", "route", "merge"] + (["support"] if self.allow_support else [])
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
            # 关键：修复池 = 本次破坏的 + 历史遗留的压单，否则压单一旦产生就再也回不来了
            pool = list(cand.unserved)
            if len(pool) > 25 or self.rng.random() >= 0.6:
                self._insert_greedy(cand, pool)
            else:
                self._insert_regret2(cand, pool)
            self._local_search(cand)

            c = self.total(cand)
            if c == INF:
                temp *= cool
                continue
            if c < cur_cost - 1e-9 or self.rng.random() < math.exp(-(c - cur_cost) / max(temp, 1e-9)):
                cur, cur_cost = cand, c
                if c < best_cost - 1e-9:
                    best, best_cost = cand.copy(), c
            history.append(best_cost)
            temp *= cool

        return best.routes, best.unserved, best_cost, history
