"""Gráficos del barrido de top-k y de la comparación en prueba. Desde la raíz:

    python -m evaluacion.plots                       # naive, últimos resultados sobre el dataset actual
    python -m evaluacion.plots --system naive --out evaluacion/figures
    python -m evaluacion.plots --sweeps evaluacion/resultados/<a> evaluacion/resultados/<b> \\
                               --compare evaluacion/resultados/<k5> evaluacion/resultados/<k15>

Lee los resultados que ya están en evaluacion/resultados/ (no llama a ningún modelo) y escribe PNG:

    recall_at_k.png         recall@k por tipo, a nivel chunk y a nivel documento (barrido)
    correctness_at_k.png    corrección por tipo y tokens de generación por k (barrido)
    recall_by_origin.png    recall de multi_chunk según cómo se generó la pregunta (prueba)
    paired_difference.png   diferencia pareada de corrección entre dos k, con IC bootstrap al 95% (prueba)

Por defecto usa los barridos del sistema hechos sobre el evaluacion/dataset.json actual (mismo
sha256), y para la comparación las dos corridas de evaluar.py más recientes del sistema en
prueba con k distintos.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.log import setup_logging  # noqa: E402
from evaluacion.generation.files import read_jsonl  # noqa: E402
from evaluacion.metrics import SCORES  # noqa: E402
from evaluacion.topk_sweep import pick_k  # noqa: E402

logger = logging.getLogger(__name__)

# Paleta categórica validada (slots 1-3, en orden fijo) y tintas de texto, fondo claro.
COLORS = {'single_chunk': '#257de0', 'multi_chunk': '#f47230', 'fuera_de_dominio': '#00b894'}
TEXT, TEXT_2, GRID, NEUTRAL = '#191919', '#666666', '#e5e5e5', '#9c9c9c'
LABELS = {'single_chunk': 'single_chunk', 'multi_chunk': 'multi_chunk', 'fuera_de_dominio': 'fuera de dominio'}

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_2, 'axes.titlecolor': TEXT,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'xtick.color': TEXT_2, 'ytick.color': TEXT_2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'legend.labelcolor': TEXT, 'figure.dpi': 150, 'savefig.bbox': 'tight',
})


def read_config(run_dir: Path) -> dict:
    """config.json de una corrida."""
    return json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))


def find_sweeps(results: Path, system: str, dataset_sha: str) -> list[Path]:
    """Barridos del sistema sobre el dataset dado (carpetas con report.md)."""
    return sorted(d for d in results.iterdir() if (d / 'report.md').exists()
                  and read_config(d).get('system') == system and read_config(d).get('dataset_sha256') == dataset_sha)


def find_compare(results: Path, system: str, dataset_sha: str) -> list[Path]:
    """Las dos corridas más recientes de evaluar.py del sistema en prueba con k distintos, ordenadas por k."""
    runs = {}
    for d in sorted(results.iterdir(), reverse=True):
        if not (d / 'answers.jsonl').exists():
            continue
        c = read_config(d)
        if c.get('system') == system and c.get('dataset_sha256') == dataset_sha and c.get('partition') == 'prueba':
            runs.setdefault(c['k'], d)
        if len(runs) == 2:
            break
    return [runs[k] for k in sorted(runs)]


def load_sweeps(dirs: list[Path]):
    """Junta los barridos: recuperación (de cualquiera, es la misma), respuestas por k, tokens y k elegido."""
    retrieval = pd.read_csv(dirs[0] / 'retrieval.csv')
    answers, tokens, scores, tolerance = [], {}, {}, 0.01
    for d in dirs:
        c = read_config(d)
        tolerance = c['tolerance']
        tokens.update({int(k): v['generation'] for k, v in c['tokens']['by_k'].items()})
        if c['criterion'] == 'correctness':
            scores.update({int(k): v for k, v in c['scores'].items()})
        for f in d.glob('answers_k*.jsonl'):
            k = int(f.stem.removeprefix('answers_k'))
            answers.append(pd.DataFrame(read_jsonl(f)).assign(k=k))
    answers = pd.concat(answers) if answers else pd.DataFrame()
    best_k = pick_k(pd.Series(scores), tolerance) if scores else None
    return retrieval, answers, pd.Series(tokens).sort_index(), best_k


def mark_best_k(ax, best_k):
    """Línea vertical en el k elegido."""
    if best_k:
        ax.axvline(best_k, color=NEUTRAL, linestyle=(0, (3, 3)), linewidth=1, zorder=1)
        ax.annotate(f'k elegido = {best_k}', (best_k, 0.02), xycoords=('data', 'axes fraction'),
                    xytext=(4, 0), textcoords='offset points', color=TEXT_2, fontsize=9)


def end_label(ax, x, y, text, color=TEXT, dy=0):
    """Etiqueta directa al final de una línea."""
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords='offset points', va='center', color=color, fontsize=9)


def plot_recall(retrieval: pd.DataFrame, best_k, partition: str, out: Path):
    """Recall@k por tipo, nivel chunk (línea llena) y nivel documento (punteada)."""
    means = retrieval.groupby(['tipo', 'k'])[['recall', 'doc_recall']].mean()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for tipo in ['single_chunk', 'multi_chunk']:
        if tipo not in means.index.get_level_values(0):
            continue
        m = means.loc[tipo]
        ax.plot(m.index, m['recall'], color=COLORS[tipo], linewidth=2, marker='o', markersize=5)
        ax.plot(m.index, m['doc_recall'], color=COLORS[tipo], linewidth=1.5, linestyle=(0, (4, 2)), alpha=0.8)
        end_label(ax, m.index[-1], m['recall'].iloc[-1], LABELS[tipo], dy=7 if tipo == 'single_chunk' else -7)
    mark_best_k(ax, best_k)
    ax.plot([], [], color=TEXT_2, linewidth=2, label='nivel chunk')
    ax.plot([], [], color=TEXT_2, linewidth=1.5, linestyle=(0, (4, 2)), label='nivel documento')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.set(xlabel='k (chunks recuperados)', ylabel='recall@k', ylim=(0, 1.05), xticks=sorted(retrieval['k'].unique()))
    ax.set_title(f'Recall@k del naive RAG (partición {partition})')
    fig.savefig(out / 'recall_at_k.png')
    plt.close(fig)


def plot_correctness(answers: pd.DataFrame, tokens: pd.Series, best_k, partition: str, out: Path):
    """Corrección por tipo según k, y al lado los tokens de generación por k (dos gráficos, un eje cada uno)."""
    scored = answers.assign(score=answers['verdict'].map(SCORES))
    means = scored.groupby(['tipo', 'k'])['score'].mean()
    overall = scored.groupby('k')['score'].mean()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={'width_ratios': [3, 2], 'wspace': 0.35})
    for tipo in ['single_chunk', 'multi_chunk', 'fuera_de_dominio']:
        if tipo in means.index.get_level_values(0):
            m = means.loc[tipo]
            ax.plot(m.index, m.values, color=COLORS[tipo], linewidth=2, marker='o', markersize=5, label=LABELS[tipo])
    ax.plot(overall.index, overall.values, color=TEXT, linewidth=1.5, linestyle=(0, (1, 2)), label='todas')
    mark_best_k(ax, best_k)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=4, columnspacing=1.2)
    ax.set(xlabel='k', ylabel='corrección media (correct=1, partial=0,5)', ylim=(0.7, 1.01),
           xticks=sorted(answers['k'].unique()))
    ax.set_title(f'Corrección según k (partición {partition})')

    positions = np.arange(len(tokens))
    ax2.bar(positions, tokens.values / 1e6, color=NEUTRAL, width=0.6)
    ax2.set_xticks(positions, [str(k) for k in tokens.index])
    for x, v in zip(positions, tokens.values):
        ax2.annotate(f'{v / 1e6:.2f}M', (x, v / 1e6), xytext=(0, 3), textcoords='offset points', ha='center',
                     color=TEXT_2, fontsize=8)
    ax2.set(xlabel='k', ylabel='millones de tokens')
    ax2.grid(axis='x', visible=False)
    ax2.set_title('Tokens de generación')
    fig.savefig(out / 'correctness_at_k.png')
    plt.close(fig)


def load_run(run_dir: Path) -> pd.DataFrame:
    """answers.jsonl de una corrida de evaluar.py, indexado por id."""
    return pd.DataFrame(read_jsonl(run_dir / 'answers.jsonl')).set_index('id')


def plot_recall_by_origin(runs: list[Path], out: Path):
    """Recall de multi_chunk según el origen de la pregunta, para cada k comparado."""
    rows = []
    for run in runs:
        k = read_config(run)['k']
        df = load_run(run)
        df = df[df['tipo'] == 'multi_chunk']
        for origen, g in df.groupby(df['origen'].fillna('chunk')):
            rows.append({'k': k, 'origen': origen, 'recall': g['recall'].mean(), 'n': len(g)})
    data = pd.DataFrame(rows)
    origins = [o for o in ['chunk', 'titulo'] if o in set(data['origen'])]
    names = {'chunk': 'viendo los chunks', 'titulo': 'desde el título'}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    shades = {0: '#a9cbf2', 1: COLORS['single_chunk']}   # mismo tono, claro = k chico, oscuro = k grande
    width = 0.36
    for i, k in enumerate(sorted(data['k'].unique())):
        d = data[data['k'] == k].set_index('origen').loc[origins]
        y = np.arange(len(origins)) + (i - 0.5) * (width + 0.02)
        ax.barh(y, d['recall'], height=width, color=shades[min(i, 1)], label=f'k={k}')
        for yy, v in zip(y, d['recall']):
            ax.annotate(f'{v:.2f}', (v, yy), xytext=(4, 0), textcoords='offset points', va='center', color=TEXT, fontsize=9)
    n = data.drop_duplicates('origen').set_index('origen')['n']
    ax.set_yticks(np.arange(len(origins)), [f'{names[o]}\n(n={n[o]})' for o in origins])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.08), xlabel='recall@k')
    ax.grid(axis='y', visible=False)
    ax.legend(loc='lower right')
    ax.set_title('multi_chunk: recall según cómo se generó la pregunta (prueba)')
    fig.savefig(out / 'recall_by_origin.png')
    plt.close(fig)


def bootstrap_ci(d: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Intervalo percentil al 95% de la media, remuestreando preguntas con reposición."""
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n, len(d))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def plot_paired_difference(runs: list[Path], out: Path):
    """Diferencia pareada de corrección (k grande − k chico) por tipo, con IC bootstrap al 95%."""
    (a_dir, b_dir), (ka, kb) = runs, [read_config(r)['k'] for r in runs]
    a, b = load_run(a_dir), load_run(b_dir)
    diff = (b['verdict'].map(SCORES) - a['verdict'].map(SCORES)).dropna()
    groups = [('todas', diff)] + [(LABELS[t], diff[a.loc[diff.index, 'tipo'] == t])
                                  for t in ['single_chunk', 'multi_chunk', 'fuera_de_dominio']]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, (name, d) in enumerate(groups):
        lo, hi = bootstrap_ci(d.values)
        color = TEXT if name == 'todas' else COLORS[next(t for t, label in LABELS.items() if label == name)]
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle='round')
        ax.plot(d.mean(), i, 'o', color=color, markersize=8, markeredgecolor='white', markeredgewidth=2)
        ax.annotate(f'{d.mean():+.3f}  [{lo:+.3f}; {hi:+.3f}]', (max(hi, 0), i), xytext=(8, 0),
                    textcoords='offset points', va='center', color=TEXT, fontsize=9)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_yticks(range(len(groups)), [f'{name} (n={len(d)})' for name, d in groups])
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlim(-0.09, 0.16)
    ax.set_xlabel(f'corrección k={kb} − corrección k={ka} (misma pregunta)')
    ax.set_title(f'k={kb} contra k={ka} en prueba: diferencia pareada e IC 95%')
    fig.savefig(out / 'paired_difference.png')
    plt.close(fig)


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', default='naive', help='sistema cuyos resultados se grafican')
    p.add_argument('--dataset', default='evaluacion/dataset.json', help='solo resultados sobre este dataset')
    p.add_argument('--results', default='evaluacion/resultados')
    p.add_argument('--sweeps', nargs='*', type=Path, default=None, help='carpetas de barridos (por defecto, todas)')
    p.add_argument('--compare', nargs=2, type=Path, default=None, metavar=('RUN_A', 'RUN_B'),
                   help='dos corridas de evaluar.py en prueba (por defecto, las dos más recientes con k distintos)')
    p.add_argument('--out', default='evaluacion/figures', type=Path, help='carpeta de los PNG')
    return p.parse_args(argv)


def main(argv=None):
    """Genera los gráficos y devuelve las rutas escritas."""
    args = parse_args(argv)
    sha = hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    results = Path(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    written = []

    sweeps = args.sweeps if args.sweeps is not None else find_sweeps(results, args.system, sha)
    if sweeps:
        retrieval, answers, tokens, best_k = load_sweeps(sweeps)
        partition = read_config(sweeps[0])['partition']
        plot_recall(retrieval, best_k, partition, args.out)
        written.append(args.out / 'recall_at_k.png')
        if not answers.empty:
            plot_correctness(answers, tokens, best_k, partition, args.out)
            written.append(args.out / 'correctness_at_k.png')
    else:
        logger.warning('no hay barridos de %s sobre %s', args.system, args.dataset)

    runs = args.compare or find_compare(results, args.system, sha)
    if len(runs) == 2:
        plot_recall_by_origin(runs, args.out)
        plot_paired_difference(runs, args.out)
        written += [args.out / 'recall_by_origin.png', args.out / 'paired_difference.png']
    else:
        logger.warning('no hay dos corridas de %s en prueba con k distintos para comparar', args.system)

    for path in written:
        logger.info('gráfico escrito en %s', path)
    return written


if __name__ == '__main__':
    setup_logging()
    main()
