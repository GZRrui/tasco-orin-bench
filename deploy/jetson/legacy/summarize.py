"""Summarise a legacy run_bench.sh output dir: latency (mean / p50 / p99 GPU compute), mean VDD_IN power during the timed
run and at idle, energy per frame = (P_run - P_idle) * latency.  usage: python3 summarize.py results_agx_<stamp>"""
import json, re, sys, pathlib, statistics as st
d = pathlib.Path(sys.argv[1]); rows = []
def power(f):
    v = [int(m.group(1)) for l in open(f) for m in [re.search(r"VDD_IN (\d+)mW", l)] if m]
    return st.mean(v) if v else float("nan")
for t in sorted(d.glob("*_times.json")):
    tag = t.name[:-11]; ts = sorted(x["computeMs"] for x in json.load(open(t)))
    lat = st.mean(ts); p_run, p_idle = power(d / f"{tag}_tegrastats.log"), power(d / f"{tag}_idle.log")
    rows.append(dict(tag=tag, lat_ms_mean=lat, lat_ms_p50=ts[len(ts) // 2], lat_ms_p99=ts[int(.99 * len(ts))],
                     fps=1000 / lat, P_run_W=p_run / 1e3, P_idle_W=p_idle / 1e3, E_mJ_per_frame=(p_run - p_idle) * lat / 1e3))
json.dump(rows, open(d / "summary.json", "w"), indent=1)
for r in rows: print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
