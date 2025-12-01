import numpy as np

def partial_corr(x, y, z) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if z.size != x.size or np.std(z) < 1e-12:
        return float(np.corrcoef(x, y)[0, 1])
    r_xy = np.corrcoef(x, y)[0, 1]
    r_xz = np.corrcoef(x, z)[0, 1]
    r_yz = np.corrcoef(y, z)[0, 1]
    num = r_xy - r_xz * r_yz
    den = np.sqrt(max(1e-9, (1 - r_xz**2) * (1 - r_yz**2)))
    return float(num / den)

def causal_score(x, y) -> float:
    if len(x) < 3:
        return 0.0
    return float(np.corrcoef(x[:-1], y[1:])[0, 1])

def rank_edges(data: dict[str, np.ndarray]) -> list[tuple[str, str, float]]:
    keys = list(data.keys())
    edges = []
    for a in keys:
        for b in keys:
            if a == b:
                continue
            rest = [data[k] for k in keys if k not in (a, b)]
            if rest:
                others = np.mean(rest, axis=0)
            else:
                others = np.zeros_like(data[a])
            pc = partial_corr(data[a], data[b], others)
            edges.append((a, b, abs(pc) + abs(causal_score(data[a], data[b]))))
    edges.sort(key=lambda t: -t[2])
    return edges
