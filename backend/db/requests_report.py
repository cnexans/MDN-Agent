"""Resumen del registro de pedidos (tabla requests de tickets.db), para la sección de costos y latencia del informe.
Desde la raíz del repo:

    python -m backend.db.requests_report                          # todos los pedidos, por versión
    python -m backend.db.requests_report --version v3d_sanitize_luna --client evaluar --since 2026-12-29

Por versión: pedidos por ruta y con error, latencia p50/p95 total y por etapa, y costo y tokens por pedido. La
latencia, el costo y los tokens son de los pedidos sin error.
"""
import argparse
import os
from collections import Counter

from dotenv import load_dotenv

from backend.db.request_log import load_requests


def percentile(values: list[float], q: float) -> float | None:
    """Percentil q (0 a 100) con interpolación lineal entre los dos valores más cercanos; None sin valores."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def summarize(rows: list[dict]) -> dict:
    """Las métricas de un conjunto de pedidos (de una misma versión).

    Returns:
        {'requests', 'errors', 'routes': {ruta: n}, 'latency_ms': {'total' o etapa: {'n', 'p50', 'p95'}},
         'cost_usd': {'n', 'unpriced', 'mean', 'p50', 'p95', 'total'}, 'tokens': {'input', 'output'} (medias)}
    """
    ok = [r for r in rows if r['status'] == 'ok']
    stages = {'total': [r['latency_ms'] for r in ok]}
    for r in ok:
        for stage, ms in r['stage_ms'].items():
            stages.setdefault(stage, []).append(ms)
    costs = [r['cost_usd'] for r in ok if r['cost_usd'] is not None]
    mean = lambda values: sum(values) / len(values) if values else None
    return {
        'requests': len(rows), 'errors': len(rows) - len(ok),
        'routes': dict(Counter(r['route'] or '-' for r in rows).most_common()),
        'latency_ms': {stage: {'n': len(v), 'p50': percentile(v, 50), 'p95': percentile(v, 95)}
                       for stage, v in stages.items()},
        'cost_usd': {'n': len(costs), 'unpriced': len(ok) - len(costs), 'mean': mean(costs),
                     'p50': percentile(costs, 50), 'p95': percentile(costs, 95), 'total': sum(costs)},
        'tokens': {'input': mean([r['input_tokens'] for r in ok]), 'output': mean([r['output_tokens'] for r in ok])},
    }


def fmt(value: float | None, digits: int) -> str:
    return '-' if value is None else f'{value:.{digits}f}'


def report(rows: list[dict]) -> str:
    """El resumen en texto, una sección por versión."""
    if not rows:
        return 'No hay pedidos registrados.'
    lines = []
    for version in dict.fromkeys(r['version'] for r in rows):
        s = summarize([r for r in rows if r['version'] == version])
        lines += [f'{version}: {s["requests"]} pedidos ({s["errors"]} con error)',
                  '  rutas: ' + ', '.join(f'{route} {n}' for route, n in s['routes'].items()),
                  f'  {"latencia (ms)":<16}{"n":>6}{"p50":>10}{"p95":>10}']
        lines += [f'  {stage:<16}{v["n"]:>6}{fmt(v["p50"], 1):>10}{fmt(v["p95"], 1):>10}'
                  for stage, v in s['latency_ms'].items()]
        c, t = s['cost_usd'], s['tokens']
        lines += [f'  costo por pedido (USD): media {fmt(c["mean"], 6)}, p50 {fmt(c["p50"], 6)}, '
                  f'p95 {fmt(c["p95"], 6)}; total {fmt(c["total"], 4)} en {c["n"]} pedidos'
                  + (f' ({c["unpriced"]} sin tarifa)' if c['unpriced'] else ''),
                  f'  tokens por pedido (media): entrada {fmt(t["input"], 0)}, salida {fmt(t["output"], 0)}', '']
    return '\n'.join(lines).rstrip()


def main():
    load_dotenv()     # TICKETS_DB del .env, como la API
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--db', default=os.environ.get('TICKETS_DB', 'data/tickets.db'),
                        help='ruta de tickets.db (por defecto TICKETS_DB o data/tickets.db)')
    parser.add_argument('--version', help='solo los pedidos de esa versión del RAG')
    parser.add_argument('--client', help='solo los de ese cliente (por ejemplo evaluar o frontend)')
    parser.add_argument('--since', help="solo los desde esa fecha UTC ('YYYY-MM-DD' o 'YYYY-MM-DD HH:MM:SS')")
    args = parser.parse_args()
    print(report(load_requests(args.db, args.version, args.client, args.since)))


if __name__ == '__main__':
    main()
