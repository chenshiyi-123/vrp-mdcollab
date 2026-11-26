"""独立校验器：只吃 instance.json + solution.json，不信算法内部的任何中间结果。

为什么要有它（对应任务书指标 3「输出方案须满足全部硬约束」）：
  * 算法里的"增量评估"一旦写错，会一边违规一边自认为可行；
  * 论文里的可行性声明需要一份**可复现的报告**，而不是"我检查过了"；
  * 将来拿到业务方的参考方案，也要能用同一把尺子量。

注意：这里的时间/载重推演是**重新实现**的，刻意不 import evaluator，避免"同一段代码自己验自己"。
"""
from __future__ import annotations

from typing import Dict, List

from instance import Instance


def validate(inst: Instance, solution: dict) -> Dict[str, object]:
    violations: List[dict] = []

    def add(code: str, msg: str) -> None:
        violations.append({"code": code, "msg": msg})

    # ---------- H1 订单全覆盖且不重复 ----------
    seen: Dict[str, int] = {}
    for r in solution.get("routes", []):
        for oid in r.get("orders", []):
            seen[oid] = seen.get(oid, 0) + 1
    unserved = set(solution.get("unserved", []))
    for oid in inst.orders:
        n = seen.get(oid, 0)
        if n == 0 and oid not in unserved:
            add("H1", f"订单 {oid} 既未被服务也未被标记为压单")
        elif n > 1:
            add("H1", f"订单 {oid} 被服务 {n} 次（禁止拆分/重复）")
        elif n == 1 and oid in unserved:
            add("H1", f"订单 {oid} 既在车次里又在压单清单里")

    # ---------- 逐车次复核 ----------
    per_route = []
    for r in solution.get("routes", []):
        vid, tgt, oids = r["vehicle"], r["target"], r.get("orders", [])
        info = {"vehicle": vid, "target": tgt, "orders": len(oids), "ok": True}

        if vid not in inst.vehicles:
            add("H2", f"车辆 {vid} 不存在")
            info["ok"] = False
            per_route.append(info)
            continue
        v = inst.vehicles[vid]
        home = inst.depots[v.home]
        depot = inst.depots[tgt]

        # ---------- H2 车籍 + 货权 ----------
        if len(oids) == 0:
            add("H1", f"车辆 {vid} 存在空车次")
            info["ok"] = False
        for oid in oids:
            if oid not in inst.orders:
                add("H1", f"订单 {oid} 不存在")
                info["ok"] = False
                continue
            if inst.orders[oid].depot != tgt:
                add("H2", f"{vid} 在 {tgt} 装货却服务 {inst.orders[oid].depot} 的订单 {oid}")
                info["ok"] = False

        # ---------- H4 80% 容积 ----------
        vol = sum(inst.orders[o].volume_m3 for o in oids if o in inst.orders)
        cap = v.capacity_m3 * inst.capacity_ratio
        if vol > cap + 1e-9:
            add("H4", f"{vid} 装载 {vol:.2f} > {cap:.2f}")
            info["ok"] = False

        # ---------- 时间轴重算 ----------
        clock = float(inst.day_start)
        dist = 0.0
        pos = home.id
        if tgt != v.home:                      # H3 调拨段：空驶去
            dist += inst.dist(home.id, depot.id)
            clock += inst.travel_min(home.id, depot.id, v.speed_kmh)
            pos = depot.id
        clock += depot.load_min_per_m3 * vol    # 装货
        for oid in oids:
            if oid not in inst.orders:
                continue
            o = inst.orders[oid]
            dist += inst.dist(pos, oid)
            clock += inst.travel_min(pos, oid, v.speed_kmh)
            if clock > o.tw_end + 1e-9:
                # H7 硬窗 / S1 软窗
                if o.hard:
                    add("H7", f"{vid} 订单 {oid} 到达 {clock:.0f} 超硬窗 {o.tw_end}")
                    info["ok"] = False
            clock = max(clock, float(o.tw_start)) + o.volume_m3 * o.service_min_per_m3
            pos = oid
        dist += inst.dist(pos, home.id)         # H2 回归属仓
        clock += inst.travel_min(pos, home.id, v.speed_kmh)

        # ---------- H5 里程 / H6 工时 ----------
        if dist > v.max_distance_km + 1e-9:
            add("H5", f"{vid} 里程 {dist:.1f} > {v.max_distance_km}")
            info["ok"] = False
        hours = (clock - inst.day_start) / 60.0
        if hours > v.max_hours + 1e-9:
            add("H6", f"{vid} 工时 {hours:.2f}h > {v.max_hours}h")
            info["ok"] = False

        info.update({"distance_km": round(dist, 2), "hours": round(hours, 2), "volume_m3": round(vol, 2)})
        per_route.append(info)

    return {
        "instance": inst.name,
        "feasible": len(violations) == 0,
        "n_violations": len(violations),
        "n_unserved": len(unserved),
        "violations": violations,
        "routes": per_route,
    }


def print_report(rep: Dict[str, object]) -> None:
    tag = "✅ 全部硬约束满足" if rep["feasible"] else "❌ 存在违规"
    print(f"  校验 {rep['instance']}: {tag}（{rep['n_violations']} 条违规，"
          f"{rep['n_unserved']} 单压单）")
    for v in rep["violations"][:20]:
        print(f"    [{v['code']}] {v['msg']}")
