from cordeau import load_cordeau, build_instance
from mdvrptw_milp import solve
data = load_cordeau('../data/mdvrptw/C-mdvrptw/pr01')
inst = build_instance(data, n_customers=30, vehicles_per_depot=2, soft_ratio=0.5, max_hours=12, max_distance_km=1000)
r = solve(inst, time_limit=60, log=True)
print(r.status, r.objective, r.proven, r.routes)