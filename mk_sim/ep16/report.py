from .details import details, ROADMAP


def report(m):
    c = m["calibration"]
    o = c["observations"]
    clean = o["clean"]["mean"]
    result = ["# GLM-5.3-Flash 10T E112 · BS1 DSpark-7 EP16",
              "", "仅本地 CPU 静态认证与预测。没有上板、应用计划或验证 token parity。", "",
              f"基准采集的 Rep 2 稳态 ITL 为 {clean:.4f} ms，p50 为 {o['clean']['p50']:.4f} ms。"
              f"按图外改善 2.4–2.7 ms，图内仍需节省超过 {clean-32.7:.4f}–{clean-32.4:.4f} ms。",
              "", "## 计划", ""]
    for key,p in m["plans"].items():
        result.extend([f"- [{key}]({p['path']}) · {p['label']} · {p['pk_ms']:.4f} ms，"
                       f"节省 {p['gain_us']:.2f} µs，{p['changed_positions']} 个队列位置变化，"
                       f"配对扰动最小收益 {p['worst_gain_us']:.2f} µs。",f"  SHA256 `{p['sha256']}`"])
    result.append("\n"+details(m))
    result.extend(["","## 联合回放", "",
                   "表中增量按 stock 或 full 计算。A–D 均相对 full，累计值相对输入图 stock。"
                   "ITL 以原始 clean 为起点，减去累计收益和图外改善。","",
                   "| 场景 | 主图 ms | 增量 µs | 累计 µs | ITL ms |",
                   "|---|---:|---:|---:|---:|"])
    for row in m["counterfactuals"]:
        lo,hi = row["clean_itl_ms"]
        result.append(f"| {row['scenario']} | {row['pk_ms']:.4f} | {row['incremental_gain_us']:+.2f} | "
                      f"{row['gain_us']:+.2f} | {lo:.3f}–{hi:.3f} |")
    result.append(ROADMAP)
    return "\n".join(result)+"\n"

