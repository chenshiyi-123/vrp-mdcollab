"""MDVRPTW 求解结果交互看板。

从项目根目录运行：
    python src/mdvrptw_visualize.py --n 8

看板分为总体规划和车辆行程两个视图，输出为内嵌 Plotly 的独立 HTML。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Mapping, Optional


PALETTE = ["#2563EB", "#0E9F8A", "#E28A2B", "#8B63D9", "#D75364",
           "#1599B3", "#6E9F3D", "#CF5BA8", "#64748B", "#A87A32"]
ACTIVITY = {
    "空驶调拨": "#77879A", "装货": "#E9A33B", "配送行驶": "#3B82F6",
    "等待": "#D8E0E8", "客户服务": "#18A98F", "返程": "#8B6CE1",
}


def _plotly():
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        from plotly.offline import get_plotlyjs
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("交互看板需要 Plotly，请运行 python -m pip install plotly") from exc
    return go, pio, get_plotlyjs


def _clock(minutes: float) -> str:
    value = max(0, int(round(minutes)))
    return f"{value // 60:02d}:{value % 60:02d}"


def _number(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}"


def visualize(
    inst,
    result,
    output: str = "results/mdvrptw_solution.html",
    open_browser: bool = True,
    soft_latest: Optional[Mapping[str, float]] = None,
) -> str:
    """为求解结果生成总体规划和车辆排程两个可交互视图。

    求解结果保存路线顺序而不保存 s_i 数值。时间线因此按同一路线约束
    重建最早可行服务时刻，并展示等待、装货、服务和驾驶时段。
    """
    go, pio, get_plotlyjs = _plotly()
    depots, orders, vehicles = inst.depots, inst.orders, inst.vehicles
    if not result.routes:
        raise ValueError("求解结果中没有已启用车辆路线")

    horizon = float(inst.day_start) + max(float(v.max_hours) * 60 for v in vehicles.values())
    events: List[dict] = []
    summaries: List[dict] = []
    route_details: List[dict] = []

    def travel(a: str, b: str, v) -> float:
        return float(inst.travel_min(a, b, v.speed_kmh))

    for index, (vehicle_id, target, order_ids) in enumerate(result.routes):
        if vehicle_id not in vehicles or target not in depots:
            raise ValueError(f"路线引用未知车辆或仓库：{vehicle_id}, {target}")
        if not order_ids:
            continue
        v = vehicles[vehicle_id]
        color = PALETTE[index % len(PALETTE)]
        load = sum(float(orders[i].volume_m3) for i in order_ids)
        if any(orders[i].depot != target for i in order_ids):
            raise ValueError(f"车辆 {vehicle_id} 服务了非目标装货仓的订单")
        now = float(inst.day_start)
        distance = 0.0
        late_total = 0.0
        stops = []
        path = [v.home, target]

        def add_event(start, end, kind, detail):
            if end > start + 1e-8:
                events.append({"vehicle": vehicle_id, "start": start, "end": end,
                               "kind": kind, "detail": detail})

        # 车辆先从原属仓空驶调拨；如装货仓尚未开放，则在仓前等待。
        leg = travel(v.home, target, v)
        add_event(now, now + leg, "空驶调拨", f"{v.home} → {target} · {leg:.1f} 分钟")
        distance += float(inst.dist(v.home, target))
        now += leg
        depot_open = max(now, float(depots[target].open_min))
        add_event(now, depot_open, "等待", f"等待 {target} 开门")
        now = depot_open
        load_minutes = load * float(depots[target].load_min_per_m3)
        add_event(now, now + load_minutes, "装货", f"{target} 装货 · {load:.2f} m³")
        now += load_minutes

        previous = target
        for sequence, order_id in enumerate(order_ids, start=1):
            o = orders[order_id]
            leg = travel(previous, order_id, v)
            arrival = now + leg
            add_event(now, arrival, "配送行驶", f"{previous} → {order_id} · {leg:.1f} 分钟")
            distance += float(inst.dist(previous, order_id))
            service_start = max(arrival, float(o.tw_start))
            add_event(arrival, service_start, "等待", f"{order_id} 等待时间窗开放")
            service_minutes = float(o.volume_m3 * o.service_min_per_m3)
            service_end = service_start + service_minutes
            lateness = max(0.0, service_start - float(o.tw_end))
            if o.hard and lateness > 1e-6:
                raise ValueError(f"订单 {order_id} 重建后违反硬时间窗")
            latest = float((soft_latest or {}).get(order_id, max(horizon, float(o.tw_end))))
            if not o.hard and service_start > latest + 1e-6:
                raise ValueError(f"订单 {order_id} 超过可接受服务时刻 {_clock(latest)}")
            late_total += lateness
            add_event(service_start, service_end, "客户服务",
                      f"第 {sequence} 站 {order_id} · 服务 {service_minutes:.1f} 分钟 · 迟到 {lateness:.1f} 分钟")
            stops.append({
                "sequence": sequence, "id": order_id, "arrival": arrival,
                "start": service_start, "end": service_end, "duration": service_minutes,
                "window_start": float(o.tw_start), "window_end": float(o.tw_end),
                "late": lateness, "volume": float(o.volume_m3), "hard": bool(o.hard),
            })
            now, previous = service_end, order_id
            path.append(order_id)

        leg = travel(previous, v.home, v)
        add_event(now, now + leg, "返程", f"{previous} → 原属仓 {v.home} · {leg:.1f} 分钟")
        distance += float(inst.dist(previous, v.home))
        now += leg
        hours = (now - float(inst.day_start)) / 60
        capacity = float(v.capacity_m3 * inst.capacity_ratio)
        if distance > float(v.max_distance_km) + 1e-6:
            raise ValueError(f"车辆 {vehicle_id} 路线超过里程上限")
        if hours > float(v.max_hours) + 1e-6:
            raise ValueError(f"车辆 {vehicle_id} 路线超过工时上限")
        if load > capacity + 1e-6:
            raise ValueError(f"车辆 {vehicle_id} 路线超过有效容积")
        path.append(v.home)

        summary = {
            "vehicle": vehicle_id, "home": v.home, "target": target,
            "count": len(order_ids), "load": load, "capacity": capacity,
            "distance": distance, "distance_limit": float(v.max_distance_km),
            "start": float(inst.day_start), "return": now, "hours": hours,
            "hours_limit": float(v.max_hours), "late": late_total, "color": color,
        }
        summaries.append(summary)
        route_details.append({"summary": summary, "stops": stops, "path": path})

    # 图层采用同一坐标数据，分视图复用车辆筛选与悬停信息。
    def make_map(selected=None, height=440):
        fig = go.Figure()
        for route in route_details:
            s = route["summary"]
            if selected is not None and s["vehicle"] != selected:
                continue
            nodes = route["path"]
            # 空驶调拨单独使用虚线，后续配送与归位使用车辆主题色。
            if nodes[0] != nodes[1]:
                a, b = depots[nodes[0]], depots[nodes[1]]
                fig.add_trace(go.Scatter(
                    x=[a.x, b.x], y=[a.y, b.y], mode="lines",
                    line={"color": s["color"], "width": 2, "dash": "dot"},
                    name=f"{s['vehicle']} 调拨", legendgroup=s["vehicle"],
                    meta={"vehicle": s["vehicle"]},
                    hovertemplate=f"{nodes[0]} → {nodes[1]}<br>调拨空驶<extra>{s['vehicle']}</extra>",
                ))
            delivery_nodes = nodes[1:]
            coords = [depots[n] if n in depots else orders[n] for n in delivery_nodes]
            custom = []
            for a, b in zip(delivery_nodes[:-1], delivery_nodes[1:]):
                custom.append([a, b, float(inst.dist(a, b)), travel(a, b, vehicles[s["vehicle"]])])
            # customdata 按点对齐，最后一个点没有后续路段。
            custom.append([delivery_nodes[-1], "路线结束", 0.0, 0.0])
            fig.add_trace(go.Scatter(
                x=[n.x for n in coords], y=[n.y for n in coords], mode="lines+markers",
                line={"color": s["color"], "width": 3},
                marker={"size": 7, "color": s["color"], "line": {"color": "#ffffff", "width": 1}},
                name=f"{s['vehicle']} 配送", legendgroup=s["vehicle"],
                meta={"vehicle": s["vehicle"]}, customdata=custom,
                hovertemplate=("%{customdata[0]} → %{customdata[1]}<br>距离 %{customdata[2]:.2f} km"
                               "<br>行驶 %{customdata[3]:.1f} 分钟<extra>%{fullData.name}</extra>"),
            ))
        fig.add_trace(go.Scatter(
            x=[d.x for d in depots.values()], y=[d.y for d in depots.values()],
            mode="markers+text", text=[d.id for d in depots.values()], textposition="bottom center",
            marker={"symbol": "diamond", "size": 14, "color": "#192B3C",
                    "line": {"color": "#ffffff", "width": 2}},
            name="配送中心", meta={"base": True},
            customdata=[[d.id, d.name, _clock(d.open_min)] for d in depots.values()],
            hovertemplate="仓库 %{customdata[0]} · %{customdata[1]}<br>开放 %{customdata[2]}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[o.x for o in orders.values()], y=[o.y for o in orders.values()],
            mode="markers", marker={"size": 6, "color": "#E28A2B", "opacity": 0.55},
            name="客户位置", meta={"base": True},
            customdata=[[o.id, o.depot, o.volume_m3, _clock(o.tw_start), _clock(o.tw_end), "硬窗" if o.hard else "软窗"]
                        for o in orders.values()],
            hovertemplate=("订单 %{customdata[0]} · 归属 %{customdata[1]}<br>需求 %{customdata[2]:.2f} m³"
                           "<br>时间窗 %{customdata[3]}–%{customdata[4]} · %{customdata[5]}<extra></extra>"),
        ))
        fig.update_layout(
            height=height, margin={"l": 12, "r": 12, "t": 12, "b": 12},
            paper_bgcolor="#ffffff", plot_bgcolor="#fbfcfd",
            font={"family": "Segoe UI, Microsoft YaHei, sans-serif", "color": "#536477", "size": 11},
            legend={"orientation": "h", "y": -0.15, "x": 0, "font": {"size": 10}},
            hoverlabel={"bgcolor": "#122333", "font": {"color": "#ffffff", "size": 12}},
            xaxis={"title": "X 坐标", "gridcolor": "#e8edf2", "zeroline": False, "showline": False},
            yaxis={"title": "Y 坐标", "gridcolor": "#e8edf2", "zeroline": False,
                   "scaleanchor": "x", "scaleratio": 1, "showline": False},
            showlegend=len(route_details) <= 8,
        )
        return fig

    def make_timeline(selected=None, height=330):
        fig = go.Figure()
        selected_events = [e for e in events if selected is None or e["vehicle"] == selected]
        selected_vehicles = [s["vehicle"] for s in summaries
                             if selected is None or s["vehicle"] == selected]
        shown = set()
        for event in selected_events:
            item = next(s for s in summaries if s["vehicle"] == event["vehicle"])
            kind = event["kind"]
            fig.add_trace(go.Bar(
                x=[event["end"] - event["start"]], base=[event["start"]],
                y=[event["vehicle"]], orientation="h", name=kind,
                legendgroup=kind, showlegend=kind not in shown,
                marker={"color": ACTIVITY[kind], "line": {"color": "#ffffff", "width": 0.5}},
                meta={"vehicle": event["vehicle"]},
                customdata=[[event["detail"], _clock(event["start"]), _clock(event["end"])]],
                hovertemplate=("%{customdata[0]}<br>%{customdata[1]}–%{customdata[2]}"
                               " · %{x:.1f} 分钟<extra>%{y}</extra>"),
            ))
            shown.add(kind)
        start = min(e["start"] for e in selected_events)
        end = max(e["end"] for e in selected_events)
        tick_start = int(start // 60 * 60)
        tick_end = int((end + 59) // 60 * 60)
        ticks = list(range(tick_start, tick_end + 1, 60)) or [tick_start]
        fig.update_layout(
            height=height, barmode="overlay", margin={"l": 75, "r": 20, "t": 20, "b": 48},
            paper_bgcolor="#ffffff", plot_bgcolor="#fbfcfd",
            font={"family": "Segoe UI, Microsoft YaHei, sans-serif", "color": "#536477", "size": 11},
            legend={"orientation": "h", "y": 1.16, "x": 0, "font": {"size": 10}},
            hoverlabel={"bgcolor": "#122333", "font": {"color": "#ffffff", "size": 12}},
            xaxis={"title": "时刻", "tickmode": "array", "tickvals": ticks,
                   "ticktext": [_clock(t) for t in ticks], "gridcolor": "#e8edf2", "zeroline": False},
            yaxis={"categoryorder": "array", "categoryarray": selected_vehicles,
                   "autorange": "reversed", "gridcolor": "#e8edf2"},
        )
        return fig

    def make_utilization():
        fig = go.Figure()
        for name, field, limit_field, color in [
            ("里程利用率", "distance", "distance_limit", "#3B82F6"),
            ("工时利用率", "hours", "hours_limit", "#18A98F"),
            ("容积利用率", "load", "capacity", "#E9A33B"),
        ]:
            values = [100 * s[field] / max(s[limit_field], 1e-9) for s in summaries]
            absolute = [f"{_number(s[field])} / {_number(s[limit_field])}" for s in summaries]
            fig.add_trace(go.Bar(
                x=[s["vehicle"] for s in summaries], y=values, name=name,
                marker={"color": color, "opacity": 0.88, "line": {"color": "#ffffff", "width": 1}},
                customdata=absolute,
                hovertemplate="%{x}<br>%{fullData.name}：%{y:.1f}%<br>使用 / 上限：%{customdata}<extra></extra>",
            ))
        fig.update_layout(
            height=330, barmode="group", margin={"l": 44, "r": 10, "t": 10, "b": 35},
            paper_bgcolor="#ffffff", plot_bgcolor="#fbfcfd",
            font={"family": "Segoe UI, Microsoft YaHei, sans-serif", "color": "#536477", "size": 10},
            legend={"orientation": "h", "y": 1.16, "x": 0, "font": {"size": 10}},
            yaxis={"title": "%", "range": [0, max(110, max(100 * s["distance"] / max(s["distance_limit"], 1e-9) for s in summaries) + 10)],
                   "gridcolor": "#e8edf2", "ticksuffix": "%"},
            xaxis={"tickangle": 0, "showgrid": False},
        )
        return fig

    all_map_html = make_map().to_html(full_html=False, include_plotlyjs=False, div_id="route-map-all",
                                      config={"displaylogo": False, "scrollZoom": True, "responsive": True})
    detail_map_html = make_map(height=400).to_html(full_html=False, include_plotlyjs=False, div_id="route-map-detail",
                                                   config={"displaylogo": False, "scrollZoom": True, "responsive": True})
    all_timeline_html = make_timeline(height=max(290, 95 + len(summaries) * 52)).to_html(
        full_html=False, include_plotlyjs=False, div_id="timeline-all",
        config={"displaylogo": False, "scrollZoom": True, "responsive": True})
    # 详情时间线要预先包含全车队活动；前端切车时再隐藏其他车辆的轨迹。
    detail_timeline_html = make_timeline(height=310).to_html(
        full_html=False, include_plotlyjs=False, div_id="timeline-detail",
        config={"displaylogo": False, "scrollZoom": True, "responsive": True})
    utilization_html = make_utilization().to_html(full_html=False, include_plotlyjs=False, div_id="utilization",
                                                   config={"displaylogo": False, "responsive": True})

    active_vehicles = len(summaries)
    total_orders = sum(s["count"] for s in summaries)
    total_distance = sum(s["distance"] for s in summaries)
    total_late = sum(s["late"] for s in summaries)
    late_stops = sum(stop["late"] > 1e-6 for route in route_details for stop in route["stops"])
    on_time_rate = 100 * (1 - late_stops / max(total_orders, 1))
    max_util = max(100 * s["distance"] / max(s["distance_limit"], 1e-9) for s in summaries)
    optimal_label = "最优已证明" if result.proven else "当前最好解"
    optimal_class = "good" if result.proven else "warn"

    rows_html = "".join(
        f'<tr data-vehicle="{s["vehicle"]}" onclick="selectVehicle(\'{s["vehicle"]}\');showView(\'vehicle\')">'
        f'<td><span class="route-dot" style="--route:{s["color"]}"></span><b>{s["vehicle"]}</b></td>'
        f'<td>{s["home"]} <span class="arrow">→</span> {s["target"]}</td><td>{s["count"]} 站</td>'
        f'<td>{s["load"]:.1f} / {s["capacity"]:.1f} m³</td>'
        f'<td>{s["distance"]:.1f} / {s["distance_limit"]:.0f} km</td>'
        f'<td>{s["hours"]:.2f} / {s["hours_limit"]:.1f} h</td>'
        f'<td>{_clock(s["start"])}–{_clock(s["return"])}</td>'
        f'<td><span class="state-pill">正常</span></td></tr>'
        for s in summaries
    )
    vehicle_buttons = "".join(
        f'<button class="vehicle-card" data-vehicle="{s["vehicle"]}" onclick="selectVehicle(\'{s["vehicle"]}\')">'
        f'<span class="vehicle-mark" style="--route:{s["color"]}"></span>'
        f'<span class="vehicle-name">{s["vehicle"]}</span><span class="vehicle-route">{s["home"]} → {s["target"]}</span>'
        f'<span class="vehicle-card-meta">{s["count"]} 个站点 · {_number(s["distance"])} km</span></button>'
        for s in summaries
    )
    route_data = [{
        "summary": s,
        "stops": next(r["stops"] for r in route_details if r["summary"]["vehicle"] == s["vehicle"]),
    } for s in summaries]
    route_json = json.dumps(route_data, ensure_ascii=False).replace("</", "<\\/")
    plotly_js = get_plotlyjs()

    html = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{inst.name} · Fleet Operations</title>
<style>
:root{{--ink:#172B3A;--ink-2:#30475A;--muted:#718396;--line:#E5EBF0;--canvas:#F2F5F7;--card:#FFFFFF;--blue:#2563EB;--mint:#18A98F;--amber:#E9A33B;--nav:#142431;--nav-muted:#9AAAB8;--shadow:0 8px 24px rgba(25,48,67,.055)}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--canvas);color:var(--ink);font-family:Inter,"Segoe UI","Microsoft YaHei",sans-serif;font-size:13px}}
button{{font:inherit}} .shell{{min-height:100vh;display:grid;grid-template-columns:236px minmax(0,1fr)}}
.sidebar{{background:var(--nav);color:#fff;padding:25px 16px 18px;display:flex;flex-direction:column;min-height:100vh;position:sticky;top:0;height:100vh}}
.brand{{display:flex;align-items:center;gap:11px;padding:0 10px 27px;border-bottom:1px solid rgba(255,255,255,.1)}}
.brand-mark{{width:34px;height:34px;border-radius:10px;background:linear-gradient(140deg,#56D5B6,#0D8F89);display:grid;place-items:center;color:#062C32;font-size:17px;font-weight:900;box-shadow:0 5px 16px rgba(24,169,143,.25)}}
.brand-name{{font-size:13px;font-weight:750;letter-spacing:.08em}} .brand-sub{{display:block;color:#8FA2B2;font-size:9px;letter-spacing:.16em;margin-top:3px}}
.nav-label{{color:#72889A;font-size:9px;font-weight:700;letter-spacing:.18em;padding:24px 11px 9px;text-transform:uppercase}}
.nav-btn{{width:100%;border:0;background:transparent;color:var(--nav-muted);border-radius:9px;padding:11px 12px;display:flex;align-items:center;gap:12px;text-align:left;cursor:pointer;margin:3px 0;transition:.18s}}
.nav-btn:hover{{color:#fff;background:rgba(255,255,255,.07)}} .nav-btn.active{{color:#fff;background:rgba(53,203,170,.15);box-shadow:inset 3px 0 #38C9A7}}
.nav-icon{{width:18px;text-align:center;font-size:15px}} .nav-label-text{{font-weight:600}} .nav-count{{margin-left:auto;background:rgba(255,255,255,.1);border-radius:12px;padding:2px 7px;font-size:10px}}
.side-spacer{{flex:1}} .solver-status{{margin:12px 5px 0;padding:14px;background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.09);border-radius:11px}}
.solver-status .eyebrow{{color:#8EA2B2;font-size:9px;letter-spacing:.12em}} .solver-name{{margin-top:8px;font-weight:700;font-size:12px}} .solver-tag{{color:#71D6BB;font-size:10px;margin-top:5px}}
.side-foot{{color:#72889A;font-size:10px;padding:18px 10px 3px;line-height:1.6}}
.main{{min-width:0;padding:26px clamp(20px,3vw,46px) 44px}} .topbar{{display:flex;align-items:center;justify-content:space-between;margin-bottom:25px}}
.crumb{{font-size:11px;color:var(--muted)}} .crumb b{{color:var(--ink-2);font-weight:650}} .top-right{{display:flex;align-items:center;gap:12px}}
.case-chip,.status-chip{{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);border-radius:20px;padding:7px 11px;background:#fff;color:var(--ink-2);font-size:10px;font-weight:650}}
.status-chip.good{{color:#087B68;background:#EAF8F4;border-color:#CBEDE4}} .status-chip.warn{{color:#98600B;background:#FFF6E8;border-color:#F2DDB9}}
.pulse{{width:6px;height:6px;border-radius:50%;background:currentColor}} .hero{{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:20px}}
.kicker{{font-size:9px;letter-spacing:.17em;text-transform:uppercase;color:#6F8294;font-weight:750;margin-bottom:8px}}
h1{{font-size:27px;line-height:1.15;letter-spacing:-.035em;margin:0;color:#152A3B}} .hero-copy{{color:#7B8C9C;margin:8px 0 0;font-size:12px}}
.hero-meta{{font-size:10px;color:#8091A0;text-align:right;line-height:1.7}} .hero-meta b{{color:#3A5063;font-weight:700}}
.kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin-bottom:17px}}
.kpi{{position:relative;overflow:hidden;background:var(--card);border:1px solid #E6EBF0;border-radius:12px;padding:16px 17px 15px;box-shadow:var(--shadow);min-height:102px}}
.kpi:after{{content:"";position:absolute;right:-17px;top:-24px;width:72px;height:72px;border-radius:50%;background:var(--tint);opacity:.65}}
.kpi-top{{display:flex;justify-content:space-between;align-items:center;position:relative;z-index:1;color:#788A9B;font-size:10px;font-weight:650}}
.kpi-icon{{color:var(--tone);background:var(--tint);border-radius:7px;width:25px;height:25px;display:grid;place-items:center;font-size:12px}}
.kpi-value{{font-size:23px;font-weight:760;letter-spacing:-.04em;margin-top:10px;position:relative;z-index:1;color:#1A3143;font-variant-numeric:tabular-nums}}
.kpi-unit{{font-size:11px;color:#7D8D9B;font-weight:550;letter-spacing:0;margin-left:4px}} .kpi-foot{{font-size:9px;color:#9AA7B2;margin-top:3px}}
.panel{{background:var(--card);border:1px solid #E4EAF0;border-radius:13px;box-shadow:var(--shadow);min-width:0;overflow:hidden}}
.panel-head{{padding:16px 18px 11px;display:flex;align-items:center;justify-content:space-between;gap:12px}}
.panel-title{{font-size:12px;font-weight:730;color:#243B4E;letter-spacing:-.01em}} .panel-sub{{font-size:10px;color:#91A0AD;margin-top:4px}}
.panel-action{{font-size:10px;color:#567086;background:#F3F6F8;border-radius:6px;padding:6px 8px;white-space:nowrap}}
.overview-grid{{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(340px,.75fr);gap:15px;margin-bottom:15px}}
.map-wrap{{padding:0 8px 7px}} .util-wrap{{padding:0 5px 8px}} .map-note{{padding:0 18px 13px;color:#91A0AD;font-size:9px;display:flex;gap:15px}}
.legend-key{{display:inline-flex;align-items:center;gap:5px}} .legend-line{{width:15px;border-top:2px solid #2563EB}} .legend-dash{{width:15px;border-top:2px dotted #77879A}}
.fleet-panel{{margin-bottom:12px}} .table-scroll{{overflow:auto}} table{{width:100%;border-collapse:collapse;white-space:nowrap}}
thead th{{text-align:left;font-size:9px;color:#8A9AA8;letter-spacing:.06em;font-weight:700;padding:10px 15px;border-top:1px solid #EDF1F4;border-bottom:1px solid #EDF1F4;background:#FAFBFC}}
tbody td{{padding:12px 15px;border-bottom:1px solid #EEF2F5;color:#4E6375;font-size:10px;font-variant-numeric:tabular-nums}} tbody tr{{cursor:pointer;transition:background .15s}} tbody tr:hover{{background:#F5FAFA}}
tbody tr:last-child td{{border-bottom:0}} tbody td b{{color:#263D50;font-size:11px}} .route-dot{{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--route);margin-right:8px}}
.arrow{{color:#A5B1BC;margin:0 4px}} .state-pill{{display:inline-block;padding:4px 8px;background:#EAF8F4;color:#16816C;border-radius:20px;font-size:9px;font-weight:700}}
.view{{display:none}} .view.active{{display:block}} .vehicle-layout{{display:grid;grid-template-columns:226px minmax(0,1fr);gap:15px;align-items:start}}
.vehicle-list{{padding:8px}} .vehicle-card{{display:grid;grid-template-columns:17px 1fr auto;align-items:center;width:100%;text-align:left;padding:11px 10px;background:transparent;border:1px solid transparent;border-radius:9px;cursor:pointer;transition:.16s;color:var(--ink)}}
.vehicle-card:hover{{background:#F5F8FA}} .vehicle-card.selected{{background:#F0F7F6;border-color:#CFE9E2}} .vehicle-mark{{width:8px;height:26px;border-radius:4px;background:var(--route);grid-row:span 3}}
.vehicle-name{{font-weight:750;font-size:11px}} .vehicle-route{{font-size:9px;color:#7D8D9B;text-align:right}} .vehicle-card-meta{{font-size:9px;color:#91A0AD;margin-top:4px;grid-column:2/4}}
.detail-main{{min-width:0}} .selected-summary{{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:14px;margin:8px 16px 13px;padding:13px 14px;background:#F7F9FA;border:1px solid #E9EEF2;border-radius:9px}}
.selected-summary>div{{min-width:0}} .selected-title{{font-size:18px;font-weight:750;letter-spacing:-.025em;line-height:1.2}}
.selected-route{{font-size:10px;color:#8192A0;margin-top:6px;line-height:1.55;overflow-wrap:anywhere}}
.selected-summary .status-chip{{white-space:nowrap;justify-self:end}}
.detail-kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:0 16px 16px}}
.detail-kpi{{background:#fff;border:1px solid var(--line);border-radius:9px;padding:11px 12px}} .detail-kpi-label{{color:#8797A5;font-size:9px}}
.detail-kpi-value{{font-size:15px;font-weight:740;margin-top:5px;color:#263D50;font-variant-numeric:tabular-nums}}
.detail-charts{{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(300px,.9fr);gap:13px;margin-bottom:13px}}
.stop-table th,.stop-table td{{padding:10px 12px}} .window-tag{{font-size:9px;padding:4px 7px;border-radius:5px;background:#F0F4F7;color:#657A8D}}
.late-tag{{color:#AF6A0C;background:#FFF4DF}} .on-time-tag{{color:#16816C;background:#EAF8F4}}
.footer-note{{font-size:9px;color:#9AA7B2;padding:14px 2px 0;line-height:1.6}}
@media(max-width:1120px){{.shell{{grid-template-columns:200px minmax(0,1fr)}}.overview-grid{{grid-template-columns:1fr}}.detail-charts{{grid-template-columns:1fr}}}}
@media(max-width:760px){{.shell{{grid-template-columns:1fr}}.sidebar{{position:relative;height:auto;min-height:0;padding:14px;flex-direction:row;align-items:center;gap:10px}}.brand{{border:0;padding:0}}.brand-sub,.nav-label,.solver-status,.side-foot,.side-spacer{{display:none}}.sidebar nav{{display:flex;margin-left:auto}}.nav-btn{{width:auto;padding:9px}}.nav-label-text{{font-size:10px}}.nav-count{{display:none}}.main{{padding:18px 12px 30px}}.topbar{{margin-bottom:17px}}.kpis{{grid-template-columns:repeat(2,1fr)}}.overview-grid,.vehicle-layout{{grid-template-columns:1fr}}.vehicle-list{{display:grid;grid-template-columns:repeat(2,1fr)}}.hero{{align-items:flex-start}}.hero-meta{{display:none}}.detail-kpis{{grid-template-columns:repeat(2,1fr)}}h1{{font-size:23px}}}}
</style></head><body>
<script>{plotly_js}</script>
<div class="shell">
 <aside class="sidebar">
  <div class="brand"><div class="brand-mark">N</div><div><span class="brand-name">NORTHSTAR</span><span class="brand-sub">FLEET OPERATIONS</span></div></div>
  <div class="nav-label">调度工作台</div>
  <nav><button class="nav-btn active" id="nav-overview" onclick="showView('overview')"><span class="nav-icon">⌖</span><span class="nav-label-text">总体规划</span></button>
   <button class="nav-btn" id="nav-vehicle" onclick="showView('vehicle')"><span class="nav-icon">▤</span><span class="nav-label-text">车辆行程</span><span class="nav-count">{active_vehicles}</span></button></nav>
  <div class="side-spacer"></div><div class="solver-status"><div class="eyebrow">OPTIMIZATION ENGINE</div><div class="solver-name">MILP · HiGHS</div><div class="solver-tag">● {optimal_label}</div></div>
  <div class="side-foot">跨仓协同配送<br>多仓 · 软硬时间窗 · 单日闭环</div>
 </aside>
 <main class="main">
  <div class="topbar"><div class="crumb">运营中心&nbsp; / &nbsp;<b>车辆调度</b></div><div class="top-right"><span class="case-chip">算例&nbsp; {inst.name}</span><span class="status-chip {optimal_class}"><i class="pulse"></i>{optimal_label}</span></div></div>
  <section id="view-overview" class="view active">
   <div class="hero"><div><div class="kicker">NETWORK CONTROL / DAILY PLAN</div><h1>多仓协同调度</h1><p class="hero-copy">全局运力、跨仓支援与路线执行概览</p></div><div class="hero-meta">模型状态&nbsp; <b>{result.status}</b><br>求解耗时&nbsp; <b>{result.runtime:.2f} 秒</b></div></div>
   <div class="kpis">
    <div class="kpi" style="--tone:#2563EB;--tint:#EAF1FF"><div class="kpi-top">优化总成本<span class="kpi-icon">¥</span></div><div class="kpi-value">{_number(result.objective, 2)}<span class="kpi-unit">元</span></div><div class="kpi-foot">固定启用 + 行驶 + 软窗迟到</div></div>
    <div class="kpi" style="--tone:#18A98F;--tint:#E7F7F2"><div class="kpi-top">启用车辆<span class="kpi-icon">▣</span></div><div class="kpi-value">{active_vehicles}<span class="kpi-unit">台</span></div><div class="kpi-foot">覆盖 {total_orders} 个订单 · {len(depots)} 个配送中心</div></div>
    <div class="kpi" style="--tone:#E28A2B;--tint:#FFF3E2"><div class="kpi-top">订单准时率<span class="kpi-icon">◷</span></div><div class="kpi-value">{max(0.0, on_time_rate):.1f}<span class="kpi-unit">%</span></div><div class="kpi-foot">累计软窗迟到 {_number(total_late)} 分钟</div></div>
    <div class="kpi" style="--tone:#8B63D9;--tint:#F1ECFC"><div class="kpi-top">总行驶里程<span class="kpi-icon">↗</span></div><div class="kpi-value">{_number(total_distance)}<span class="kpi-unit">km</span></div><div class="kpi-foot">最高单车里程利用率 {max_util:.1f}%</div></div>
   </div>
   <div class="overview-grid">
    <article class="panel"><div class="panel-head"><div><div class="panel-title">协同路线网络</div><div class="panel-sub">实线为配送与归位 · 虚线为跨仓空驶调拨</div></div><span class="panel-action">滚轮缩放 · 悬停查看路段</span></div><div class="map-wrap">{all_map_html}</div><div class="map-note"><span class="legend-key"><i class="legend-line"></i>配送路线</span><span class="legend-key"><i class="legend-dash"></i>跨仓调拨</span><span>点击图例筛选车辆</span></div></article>
    <article class="panel"><div class="panel-head"><div><div class="panel-title">车队资源利用</div><div class="panel-sub">里程、工时、有效容积使用率</div></div><span class="panel-action">利用率 %</span></div><div class="util-wrap">{utilization_html}</div></article>
   </div>
   <article class="panel fleet-panel"><div class="panel-head"><div><div class="panel-title">车辆任务清单</div><div class="panel-sub">选择一辆车，查看其路线顺序与时间安排</div></div><span class="panel-action">{active_vehicles} 条执行路线</span></div>
    <div class="table-scroll"><table><thead><tr><th>车辆</th><th>支援关系</th><th>任务</th><th>装载 / 容积</th><th>里程 / 上限</th><th>工时 / 上限</th><th>执行区间</th><th>状态</th></tr></thead><tbody>{rows_html}</tbody></table></div></article>
   <article class="panel"><div class="panel-head"><div><div class="panel-title">当日执行时间窗</div><div class="panel-sub">从出车到归位 · 可悬停查看每段活动</div></div><span class="panel-action">时间轴</span></div><div class="map-wrap">{all_timeline_html}</div></article>
  </section>
  <section id="view-vehicle" class="view">
   <div class="hero"><div><div class="kicker">VEHICLE DISPATCH / ROUTE DETAIL</div><h1>车辆行程安排</h1><p class="hero-copy">逐车查看配送顺序、时间窗、服务时长与车辆负荷</p></div><div class="hero-meta">点击车辆卡片切换<br>时间轴和路线同步更新</div></div>
   <div class="vehicle-layout"><article class="panel"><div class="panel-head"><div><div class="panel-title">执行车辆</div><div class="panel-sub">{active_vehicles} 条已启用路线</div></div></div><div class="vehicle-list">{vehicle_buttons}</div></article>
    <div class="detail-main"><article class="panel"><div class="panel-head"><div><div class="panel-title">当前路线</div><div class="panel-sub">路线地图与时间分配联动</div></div><span class="panel-action" id="selected-target">装货仓 —</span></div>
     <div class="selected-summary"><div><div class="selected-title" id="selected-title">选择车辆</div><div class="selected-route" id="selected-route">路线 —</div></div><span class="status-chip good"><i class="pulse"></i>可执行</span></div>
     <div class="detail-kpis" id="detail-kpis"></div>
    </article>
    <div class="detail-charts" style="margin-top:13px"><article class="panel"><div class="panel-head"><div><div class="panel-title">所选车辆路线</div><div class="panel-sub">点击、拖动、滚轮缩放查看空间关系</div></div></div><div class="map-wrap">{detail_map_html}</div></article>
     <article class="panel"><div class="panel-head"><div><div class="panel-title">单车作业时间线</div><div class="panel-sub">颜色区分驾驶、装货、等待与服务</div></div></div><div class="map-wrap">{detail_timeline_html}</div></article></div>
    <article class="panel"><div class="panel-head"><div><div class="panel-title">客户站点计划</div><div class="panel-sub">到达、开始服务、时间窗和迟到情况</div></div><span class="panel-action" id="stop-count">— 个站点</span></div>
     <div class="table-scroll"><table class="stop-table"><thead><tr><th>#</th><th>客户</th><th>预计到达</th><th>开始服务</th><th>服务时长</th><th>时间窗</th><th>需求</th><th>迟到</th></tr></thead><tbody id="stop-rows"></tbody></table></div></article>
    </div>
   </div>
   <div class="footer-note">时间安排按已求得的路线顺序、行驶时间、装卸时间和时间窗重建最早可行计划。每次选择车辆会同步更新路线图、甘特时间轴与站点表。</div>
  </section>
 </main>
</div>
<script>
const fleet={route_json};
let selectedVehicle=fleet[0].summary.vehicle;
function showView(name){{document.querySelectorAll('.view').forEach(e=>e.classList.remove('active'));document.getElementById('view-'+name).classList.add('active');document.querySelectorAll('.nav-btn').forEach(e=>e.classList.remove('active'));document.getElementById('nav-'+name).classList.add('active');setTimeout(()=>window.dispatchEvent(new Event('resize')),40)}}
function filterPlot(id,vehicle){{const gd=document.getElementById(id);if(!gd||!gd.data)return;gd.data.forEach((t,i)=>{{const meta=t.meta||{{}};Plotly.restyle(gd,{{visible:[meta.vehicle?meta.vehicle===vehicle:true]}},[i])}})}}
function selectVehicle(id){{selectedVehicle=id;document.querySelectorAll('.vehicle-card').forEach(e=>e.classList.toggle('selected',e.dataset.vehicle===id));const d=fleet.find(x=>x.summary.vehicle===id);if(!d)return;const s=d.summary;document.getElementById('selected-title').textContent=s.vehicle;document.getElementById('selected-route').textContent=`原属仓 ${{s.home}}  →  装货仓 ${{s.target}}  →  ${{d.stops.length}} 个客户  →  返回 ${{s.home}}`;document.getElementById('selected-target').textContent=`支援装货仓 ${{s.target}}`;document.getElementById('stop-count').textContent=`${{d.stops.length}} 个站点`;
document.getElementById('detail-kpis').innerHTML=[['装载利用率',`${{(100*s.load/Math.max(s.capacity,1e-9)).toFixed(1)}}%`,`${{s.load.toFixed(1)}} / ${{s.capacity.toFixed(1)}} m³`],['路线里程',`${{s.distance.toFixed(1)}} km`, `上限 ${{s.distance_limit.toFixed(0)}} km`],['驾驶工时',`${{s.hours.toFixed(2)}} h`, `上限 ${{s.hours_limit.toFixed(1)}} h`],['归位时间',`${{clock(s.return)}}`, `出车 ${{clock(s.start)}}`]].map(x=>`<div class="detail-kpi"><div class="detail-kpi-label">${{x[0]}}</div><div class="detail-kpi-value">${{x[1]}}</div><div class="detail-kpi-label" style="margin-top:4px">${{x[2]}}</div></div>`).join('');
document.getElementById('stop-rows').innerHTML=d.stops.map(p=>`<tr><td>${{String(p.sequence).padStart(2,'0')}}</td><td><b>${{p.id}}</b></td><td>${{clock(p.arrival)}}</td><td>${{clock(p.start)}}</td><td>${{p.duration.toFixed(1)}} min</td><td><span class="window-tag">${{clock(p.window_start)}}–${{clock(p.window_end)}} · ${{p.hard?'硬窗':'软窗'}}</span></td><td>${{p.volume.toFixed(2)}} m³</td><td><span class="window-tag ${{p.late>0?'late-tag':'on-time-tag'}}">${{p.late>0?p.late.toFixed(1)+' min':'准时'}}</span></td></tr>`).join('');filterPlot('route-map-detail',id);filterPlot('timeline-detail',id)}}
function clock(v){{v=Math.max(0,Math.round(v));return String(Math.floor(v/60)).padStart(2,'0')+':'+String(v%60).padStart(2,'0')}}
selectVehicle(selectedVehicle);
</script>
</body></html>'''
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        f.write(html)
    return os.path.abspath(output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="求解 Cordeau MDVRPTW 算例并生成交互式车辆调度看板")
    parser.add_argument("--file", default="data/mdvrptw/C-mdvrptw/pr01", help="Cordeau 算例路径")
    parser.add_argument("--n", type=int, default=8, help="选取客户数；精确求解建议设为 5–15")
    parser.add_argument("--seed", type=int, default=0, help="客户子集及软窗划分随机种子")
    parser.add_argument("--time-limit", type=float, default=120.0, help="MILP 求解时限（秒）")
    parser.add_argument("--output", default="results/mdvrptw_solution.html", help="输出 HTML 文件路径")
    parser.add_argument("--soft-ratio", type=float, default=0.5, help="软窗客户比例")
    parser.add_argument("--no-open", action="store_true", help="生成后不自动打开浏览器")
    args = parser.parse_args(argv)

    src_dir = os.path.dirname(os.path.abspath(__file__))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from cordeau import build_instance, load_cordeau
    from mdvrptw_milp import solve

    data = load_cordeau(args.file)
    inst = build_instance(data, n_customers=args.n, seed=args.seed, soft_ratio=args.soft_ratio)
    result = solve(inst, time_limit=args.time_limit)
    output = visualize(inst, result, args.output, open_browser=not args.no_open)
    print(f"求解：{result.status}；目标值：{result.objective:.2f}；最优已证明：{result.proven}")
    print(f"看板已生成：{output}")
    if not args.no_open:
        import webbrowser
        webbrowser.open("file:///" + output.replace(os.sep, "/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
