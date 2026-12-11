# Benchmark report (simulated providers)

Workload: 2000 requests — {'fresh': 1299, 'repeat': 694, 'near_miss': 7}. Router threshold chosen on calibration split: **0.35**.

Router on test (fresh prompts): accuracy 1.0, hard→small 0.0, easy→frontier 0.0.

| config | quality | cost / 1k req | vs frontier-only | p50 ms | p95 ms | frontier share | cache hit | false cache hits |
|---|---|---|---|---|---|---|---|---|
| frontier_only | 0.915 | $2.3545 | +0.0% | 904.25 | 1311.88 | 1.00 | 0.00 | 0 |
| small_only | 0.798 | $0.2022 | +91.4% | 121.17 | 169.42 | 0.00 | 0.00 | 0 |
| routed | 0.912 | $1.4109 | +40.1% | 143.48 | 1165.2 | 0.35 | 0.00 | 0 |
| routed_cache | 0.904 | $0.9694 | +58.8% | 109.71 | 1095.72 | 0.35 | 0.35 | 0 |

## Threshold sweep

| threshold | quality | cost / 1k | frontier share |
|---|---|---|---|
| 0.9 | 0.859 | $0.9052 | 0.21 |
| 0.7 | 0.881 | $1.1111 | 0.26 |
| 0.5 | 0.912 | $1.4109 | 0.35 |
| 0.3 | 0.912 | $1.4109 | 0.35 |
| 0.2 | 0.912 | $1.4109 | 0.35 |
| 0.1 | 0.911 | $1.4127 | 0.35 |
| 0.05 | 0.911 | $1.4127 | 0.35 |

## Chaos test — primary providers down for requests 500–1000

| config | availability | quality | p95 ms |
|---|---|---|---|
| no_failover | 0.8005 | 0.724 | 1111.81 |
| with_failover | 1.0000 | 0.898 | 1138.38 |
