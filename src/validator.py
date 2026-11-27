"""独立校验器：输入算例 + 方案，逐条检查硬约束是否满足。

设计原则：
- 只依赖 Instance 与 solution 字典，不 import 任何求解/评估模块，
  避免"用算法自己的递推逻辑验证算法自己的输出"；
- 时间轴、载重、里程全部在这里重新推演一遍，与算法内部实现相互独立；
- 输出结构化报告，既供程序判断 feasible，也供论文附录直接引用。

检查项编号与业务硬约束对应：
    H1  订单全覆盖且不重复（允许显式标记压单，但压单不计入已服务）
    H2  车籍与货权：车辆存在；订单出货仓 = 车次装货仓；空车次违规
    H3  调拨段：若装货仓 ≠ 归属仓，去程按空驶计入距离与时间
    H4  装载体积 ≤ 额定容积 × capacity_ratio
    H5  单日累计里程 ≤ 车辆最大里程
    H6  单日在岗工时 ≤ 车辆最大工时
    H7  硬时间窗：服务开始时刻不得超过 tw_end（早到通过等待处理，不报违规）

不检查的内容（由其他模块负责）：
    - 软时间窗偏离量与罚分：由 metrics 计算；
    - 仓库营业时间（open_min/close_min）：当前版本未检查，见文末"已知缺口"；
    - 固定成本、车辆启用数：由 metrics 统计。
"""
from __future__ import annotations

from typing import Dict, List

from instance import Instance


def validate(inst: Instance, solution: dict) -> Dict[str, object]:
    """校验一个方案是否满足全部硬约束。

    Args:
        inst: 算例对象，提供订单、车辆、仓库、距离矩阵等基础数据。
        solution: 方案字典，期望结构：
            {
                "routes": [
                    {
                        "vehicle": 车辆 id,
                        "target":  装货仓库 id（第一阶段应恒等于车辆归属仓），
                        "orders":  该车次按访问顺序排列的订单 id 列表
                    },
                    ...
                ],
                "unserved": [未服务订单 id 列表，可选]
            }

    Returns:
        结构化报告字典：
            {
                "instance":     算例名称,
                "feasible":     是否全部硬约束满足（bool）,
                "n_violations": 违规条数,
                "n_unserved":   压单数量,
                "violations":   [{"code": 约束编号, "msg": 描述}, ...],
                "routes":       [每车次的统计信息，见下方 per_route]
            }

        per_route 每项包含：
            vehicle      车辆 id
            target       装货仓库 id
            orders       该车次订单数
            ok           该车次是否无违规
            distance_km  该车次累计里程（含调拨去程与回程）
            hours        该车次在岗工时（小时）
            volume_m3    该车次装载体积
    """
    violations: List[dict] = []

    def add(code: str, msg: str) -> None:
        """追加一条违规记录。code 为约束编号，msg 为人类可读描述。"""
        violations.append({"code": code, "msg": msg})

    # ---------- H1 订单全覆盖且不重复 ----------
    # 统计每个订单在 routes 中出现的次数。
    # 合法状态：恰好出现 1 次，且不在 unserved 中；
    # 或出现 0 次且在 unserved 中（显式压单）。
    seen: Dict[str, int] = {}
    for r in solution.get("routes", []):
        for oid in r.get("orders", []):
            seen[oid] = seen.get(oid, 0) + 1

    unserved = set(solution.get("unserved", []))

    for oid in inst.orders:
        n = seen.get(oid, 0)
        if n == 0 and oid not in unserved:
            # 既没被任何车次服务，也没被显式标记压单。
            add("H1", f"订单 {oid} 既未被服务也未被标记为压单")
        elif n > 1:
            # 同一订单出现在多个车次中，违反"不拆分"。
            add("H1", f"订单 {oid} 被服务 {n} 次（禁止拆分/重复）")
        elif n == 1 and oid in unserved:
            # 同时出现在车次和压单清单中，状态矛盾。
            add("H1", f"订单 {oid} 既在车次里又在压单清单里")

    # ---------- 逐车次复核 ----------
    # 每个车次独立重算时间轴、里程、载重，不依赖算法内部状态。
    per_route = []
    for r in solution.get("routes", []):
        vid, tgt, oids = r["vehicle"], r["target"], r.get("orders", [])
        info = {"vehicle": vid, "target": tgt, "orders": len(oids), "ok": True}

        # 车辆 id 必须存在于算例中，否则后续访问 v.home 会抛 KeyError。
        if vid not in inst.vehicles:
            add("H2", f"车辆 {vid} 不存在")
            info["ok"] = False
            per_route.append(info)
            continue

        v = inst.vehicles[vid]
        home = inst.depots[v.home]
        depot = inst.depots[tgt]

        # ---------- H2 车籍 + 货权 ----------
        # 空车次没有业务意义，视为违规；启用车辆应至少服务一个订单。
        if len(oids) == 0:
            add("H1", f"车辆 {vid} 存在空车次")
            info["ok"] = False

        for oid in oids:
            if oid not in inst.orders:
                add("H1", f"订单 {oid} 不存在")
                info["ok"] = False
                continue
            # 货权检查：订单的出货仓必须等于该车次的装货仓。
            # 第一阶段 target 恒等于 v.home，因此本检查等价于"只能服务本仓订单"。
            # 若 target ≠ v.home，说明该车次是调拨支援，仍要求订单出货仓 = target。
            if inst.orders[oid].depot != tgt:
                add(
                    "H2",
                    f"{vid} 在 {tgt} 装货却服务 {inst.orders[oid].depot} 的订单 {oid}",
                )
                info["ok"] = False

        # ---------- H4 80% 容积 ----------
        # 注意使用 capacity_ratio 折算后的有效容积，而不是额定容积。
        # 容差 1e-9 用于吸收浮点求和误差，避免 0.1+0.2 类问题误报。
        vol = sum(inst.orders[o].volume_m3 for o in oids if o in inst.orders)
        cap = v.capacity_m3 * inst.capacity_ratio
        if vol > cap + 1e-9:
            add("H4", f"{vid} 装载 {vol:.2f} > {cap:.2f}")
            info["ok"] = False

        # ---------- 时间轴与距离重算 ----------
        # 从 day_start 出发，依次累计：调拨去程 → 装货 → 逐客户配送 → 回归属仓。
        # 所有车辆均假设在 day_start 时刻出发；若方案中存在晚出发，
        # 这里的工时会偏大（保守），不会漏报超时。
        clock = float(inst.day_start)
        dist = 0.0
        pos = home.id

        # H3 调拨去程：若装货仓不是归属仓，车辆先空驶到装货仓。
        # 这一段空驶计入里程和工时，但不装货、不服务。
        if tgt != v.home:
            dist += inst.dist(home.id, depot.id)
            clock += inst.travel_min(home.id, depot.id, v.speed_kmh)
            pos = depot.id

        # 装货：按装载体积 × 仓库装货效率计算装货时长。
        # 装货完成后才开始向第一个客户行驶。
        clock += depot.load_min_per_m3 * vol

        # 逐客户配送：每个客户依次累计行驶时间、硬窗检查、服务时长。
        for oid in oids:
            if oid not in inst.orders:
                # 不存在的订单已在上面报过 H1，这里跳过避免 KeyError。
                continue
            o = inst.orders[oid]

            # 从当前位置行驶到客户。
            dist += inst.dist(pos, oid)
            clock += inst.travel_min(pos, oid, v.speed_kmh)

            # H7 硬窗：只检查迟到（到达时刻 > tw_end）。
            # 早到通过下方 max(clock, tw_start) 等待处理，不视为违规。
            # 软窗订单（hard=False）迟到不在此报违规，罚分由 metrics 计算。
            if clock > o.tw_end + 1e-9:
                if o.hard:
                    add("H7", f"{vid} 订单 {oid} 到达 {clock:.0f} 超硬窗 {o.tw_end}")
                    info["ok"] = False

            # 服务开始时刻 = max(到达时刻, 时间窗开始)；服务时长 = 体积 × 卸货效率。
            # clock 更新为"离开客户时刻"，供下一段行驶使用。
            clock = max(clock, float(o.tw_start)) + o.volume_m3 * o.service_min_per_m3
            pos = oid

        # H2 回程：从最后一个客户直接回归属仓。
        # 注意：调拨场景下，回程是"最后客户 → 归属仓"，不是"最后客户 → 目标仓 → 归属仓"。
        # 这与"空车去、空车回"的业务描述一致：去程空驶到目标仓，回程从最后客户直接回本仓。
        dist += inst.dist(pos, home.id)
        clock += inst.travel_min(pos, home.id, v.speed_kmh)

        # ---------- H5 里程 / H6 工时 ----------
        if dist > v.max_distance_km + 1e-9:
            add("H5", f"{vid} 里程 {dist:.1f} > {v.max_distance_km}")
            info["ok"] = False

        # 工时 = 回到归属仓时刻 − day_start，包含行驶、装货、卸货、等待。
        hours = (clock - inst.day_start) / 60.0
        if hours > v.max_hours + 1e-9:
            add("H6", f"{vid} 工时 {hours:.2f}h > {v.max_hours}h")
            info["ok"] = False

        info.update(
            {
                "distance_km": round(dist, 2),
                "hours": round(hours, 2),
                "volume_m3": round(vol, 2),
            }
        )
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
    """将校验报告打印为人类可读文本。

    Args:
        rep: validate() 的返回值。

    输出：
        第一行：算例名 + 是否全部满足 + 违规条数 + 压单数；
        后续行：前 20 条违规的编号与描述。
        超过 20 条时只显示前 20 条，避免刷屏；
        完整违规列表在 rep["violations"] 中，需要时可自行遍历。
    """
    tag = "✅ 全部硬约束满足" if rep["feasible"] else "❌ 存在违规"
    print(
        f"  校验 {rep['instance']}: {tag}（{rep['n_violations']} 条违规，"
        f"{rep['n_unserved']} 单压单）"
    )
    for v in rep["violations"][:20]:
        print(f"    [{v['code']}] {v['msg']}")