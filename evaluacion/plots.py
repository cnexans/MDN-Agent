"""Gráficos del barrido de top-k y de la comparación en prueba. Desde la raíz:

    python -m evaluacion.plots                       # v0_naive, últimos resultados sobre el dataset actual
    python -m evaluacion.plots --system v0_naive --out evaluacion/figures
    python -m evaluacion.plots --sweeps evaluacion/resultados/<a> evaluacion/resultados/<b> \\
                               --compare evaluacion/resultados/<k5> evaluacion/resultados/<k15>

Lee los resultados que ya están en evaluacion/resultados/ (no llama a ningún modelo) y escribe PNG:

    recall_at_k.png         recall@k por tipo, a nivel chunk y a nivel documento (barrido)
    correctness_at_k.png    correctness por tipo y tokens de generación por k (barrido)
    recall_by_origin.png    recall de multi_chunk según cómo se generó la pregunta (prueba)
    paired_difference.png   diferencia pareada de correctness entre dos k, con IC bootstrap al 95% (prueba)
    judges.png              correctness según cada juez y acuerdo entre jueces, por tipo (prueba, con 2+ jueces)
    results.png             veredictos por tipo y correctness por variante en la última corrida en prueba
    threshold.png           similitud del primer chunk y correctness según el umbral de relevancia (barrido del umbral)

Por defecto usa los barridos del sistema hechos sobre el evaluacion/dataset.json actual (mismo
sha256) con el mismo panel de jueces que el barrido más reciente, y para la comparación las dos
corridas de evaluar.py más recientes del sistema en prueba con k distintos y el mismo panel de
jueces que la más reciente. Así no se mezclan corridas juzgadas por paneles distintos.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.log import setup_logging  # noqa: E402
from backend.rag.versions import DEFAULT_VERSION  # noqa: E402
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


def judges_of(config: dict) -> tuple:
    """Panel de jueces de una corrida; las anteriores al panel guardaban un solo 'judge_model'."""
    judges = config.get('judges') or [config.get('judge_model')]
    return tuple(j if not j or ':' in j else f'openai:{j}' for j in judges)


def find_sweeps(results: Path, system: str, dataset_sha: str) -> list[Path]:
    """Barridos del sistema sobre el dataset dado, con el panel de jueces del más reciente."""
    sweeps = sorted(d for d in results.iterdir() if (d / 'retrieval.csv').exists()          # barridos de top-k
                    and read_config(d).get('system') == system and read_config(d).get('dataset_sha256') == dataset_sha)
    if not sweeps:
        return []
    panel = judges_of(read_config(sweeps[-1]))
    return [d for d in sweeps if judges_of(read_config(d)) == panel]


def find_compare(results: Path, system: str, dataset_sha: str) -> list[Path]:
    """Las dos corridas más recientes de evaluar.py del sistema en prueba con k distintos y el mismo panel
    de jueces que la más reciente, ordenadas por k."""
    runs, panel = {}, None
    for d in sorted(results.iterdir(), reverse=True):
        if not (d / 'answers.jsonl').exists():
            continue
        c = read_config(d)
        if c.get('system') != system or c.get('dataset_sha256') != dataset_sha or c.get('partition') != 'prueba':
            continue
        panel = panel or judges_of(c)
        if judges_of(c) == panel:
            runs.setdefault(c['k'], d)
        if len(runs) == 2:
            break
    return [runs[k] for k in sorted(runs)]


def load_sweeps(dirs: list[Path]):
    """Junta los barridos: recuperación (de cualquiera, es la misma), respuestas por k, tokens y k elegido."""
    widest = max(dirs, key=lambda d: max(read_config(d)['ks']))       # el que llega al k más grande
    retrieval = pd.read_csv(widest / 'retrieval.csv')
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


def plot_recall(retrieval: pd.DataFrame, best_k, partition: str, system: str, out: Path):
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
    ax.set_title(f'Recall@k de {system} (partición {partition})')
    fig.savefig(out / 'recall_at_k.png')
    plt.close(fig)


def plot_correctness(answers: pd.DataFrame, tokens: pd.Series, best_k, partition: str, out: Path):
    """correctness por tipo según k, y al lado los tokens de generación por k (dos gráficos, un eje cada uno)."""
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
    ax.set(xlabel='k', ylabel='correctness (correct=1, partial=0,5)', ylim=(min(0.7, means.min() - 0.03), 1.01),
           xticks=sorted(answers['k'].unique()))
    ax.set_title(f'correctness según k (partición {partition})')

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


def find_latest_run(results: Path, system: str, dataset_sha: str) -> Path | None:
    """La corrida de evaluar.py más reciente del sistema en prueba sobre el dataset."""
    runs = [d for d in sorted(results.iterdir()) if (d / 'answers.jsonl').exists()
            and read_config(d).get('system') == system and read_config(d).get('dataset_sha256') == dataset_sha
            and read_config(d).get('partition') == 'prueba']
    return runs[-1] if runs else None


# Veredictos: rampa ordinal de un solo tono (validada), oscuro = mejor.
VERDICT_COLORS = {'correct': '#0f4a96', 'partial': '#338ced', 'incorrect': '#84b9f3'}


def plot_results(run: Path, out: Path):
    """Resultado de una corrida en prueba: reparto de veredictos por tipo y correctness por variante."""
    config = read_config(run)
    df = load_run(run)
    df = df[df['verdict'].notna()]
    types = ['single_chunk', 'multi_chunk', 'fuera_de_dominio']
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [3, 2], 'wspace': 0.4})

    rows = [('todas', df)] + [(LABELS[t], df[df['tipo'] == t]) for t in types]
    for y, (name, part) in enumerate(rows):
        left = 0
        for verdict, color in VERDICT_COLORS.items():
            share = part['verdict'].eq(verdict).mean()
            ax.barh(y, share, left=left, color=color, height=0.6, edgecolor='white', linewidth=2,
                    label=verdict if y == 0 else None)
            if share >= 0.06:
                ax.annotate(f'{share:.0%}', (left + share / 2, y), ha='center', va='center', fontsize=8,
                            color='white' if verdict != 'incorrect' else TEXT)
            left += share
        ax.annotate(f"{part['verdict'].map(SCORES).mean():.3f}", (1, y), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows)), [f'{name} (n={len(part)})' for name, part in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='preguntas (a la derecha, correctness)')
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.set_title(f"Veredictos por tipo ({config['system']}, prueba)")

    variants = [v for v in ['original', 'typo', 'informal'] if v in set(df['variant'])]
    width = 0.8 / len(types)
    for i, t in enumerate(types):
        means = [df.loc[(df['tipo'] == t) & (df['variant'] == v), 'verdict'].map(SCORES).mean() for v in variants]
        x = np.arange(len(variants)) + (i - (len(types) - 1) / 2) * width
        ax2.bar(x, means, width=width * 0.9, color=COLORS[t], label=LABELS[t])
    ax2.set_xticks(range(len(variants)), variants)
    ax2.set(ylim=(0, 1.05), ylabel='correctness')
    ax2.grid(axis='x', visible=False)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=3, columnspacing=1)
    ax2.set_title('correctness por variante de la pregunta')
    fig.savefig(out / 'results.png')
    plt.close(fig)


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


def plot_judges(run: Path, out: Path) -> bool:
    """correctness según cada juez y según el panel, y % de acuerdo, por tipo. False si hay un solo juez."""
    config = read_config(run)
    judges = config.get('judges') or []
    if len(judges) < 2:
        return False
    df = load_run(run)
    df = df[df['verdict'].notna()]
    types = ['single_chunk', 'multi_chunk', 'fuera_de_dominio']
    series = {j: df['verdicts'].map(lambda v, j=j: SCORES.get((v or {}).get(j))) for j in judges}
    series['panel'] = df['verdict'].map(SCORES)
    shades = ['#a9cbf2', '#5a9be8', COLORS['single_chunk']][-len(judges):] + [TEXT]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [3, 2], 'wspace': 0.45})
    height = 0.8 / len(series)
    for i, (name, s) in enumerate(series.items()):
        means = [s[df['tipo'] == t].mean() for t in types]
        y = np.arange(len(types)) + (i - (len(series) - 1) / 2) * height
        ax.barh(y, means, height=height * 0.9, color=shades[i], label=name.removeprefix('openai:'))
        for yy, v in zip(y, means):
            ax.annotate(f'{v:.3f}', (v, yy), xytext=(3, 0), textcoords='offset points', va='center', fontsize=8,
                        color=TEXT)
    ax.set_yticks(range(len(types)), [LABELS[t] for t in types])
    ax.invert_yaxis()
    ax.set(xlim=(0.5, 1.06), xlabel='correctness (correct=1, partial=0,5)')
    ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=len(series))
    ax.set_title(f"correctness según cada juez (prueba, k={config['k']})")

    agreement = [df.loc[df['tipo'] == t, 'judge_agreement'].mean() for t in types]
    ax2.barh(range(len(types)), agreement, color=[COLORS[t] for t in types], height=0.55)
    for yy, v in enumerate(agreement):
        ax2.annotate(f'{v:.0%}', (v, yy), xytext=(3, 0), textcoords='offset points', va='center', fontsize=9, color=TEXT)
    ax2.set_yticks(range(len(types)), [LABELS[t] for t in types])
    ax2.invert_yaxis()
    ax2.set(xlim=(0, 1.12), xlabel='preguntas con el mismo veredicto')
    ax2.grid(axis='y', visible=False)
    ax2.set_title('Acuerdo entre jueces')
    fig.savefig(out / 'judges.png')
    plt.close(fig)
    return True


def find_threshold_sweep(results: Path, system: str, dataset_sha: str) -> Path | None:
    """El barrido del umbral más reciente del sistema sobre el dataset (carpeta con gating.csv)."""
    runs = sorted(d for d in results.iterdir() if (d / 'gating.csv').exists()
                  and read_config(d).get('system') == system and read_config(d).get('dataset_sha256') == dataset_sha)
    return runs[-1] if runs else None


def plot_threshold(run: Path, out: Path):
    """Similitud del primer chunk (dominio contra fuera de dominio) y correctness por tipo según el umbral."""
    config = read_config(run)
    scores = pd.read_csv(run / 'scores.csv')
    best = config['best_threshold']
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'wspace': 0.3})
    bins = np.arange(0, 0.85, 0.025)
    for in_domain, name, color in [(True, 'preguntas del dominio', COLORS['single_chunk']),
                                   (False, 'fuera de dominio', COLORS['fuera_de_dominio'])]:
        values = scores.loc[scores['in_domain'] == in_domain, 'top1']
        ax.hist(values, bins=bins, color=color, alpha=0.75, label=f'{name} (n={len(values)})',
                edgecolor='white', linewidth=1)
    ax.axvline(best, color=TEXT_2, linestyle=(0, (3, 3)), linewidth=1)
    ax.annotate(f'umbral elegido = {best:g}', (best, 0.97), xycoords=('data', 'axes fraction'), xytext=(4, 0),
                textcoords='offset points', color=TEXT_2, fontsize=9, va='top')
    ax.set(xlabel='similitud coseno del primer chunk recuperado', ylabel='preguntas')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title(f"Similitud del primer chunk ({config['partition']})")

    answers = []
    for f in run.glob('answers_t*.jsonl'):
        answers.append(pd.DataFrame(read_jsonl(f)).assign(threshold=float(f.stem.removeprefix('answers_t'))))
    if answers:
        df = pd.concat(answers).assign(score=lambda d: d['verdict'].map(SCORES))
        means = df.groupby(['tipo', 'threshold'])['score'].mean()
        for tipo in ['single_chunk', 'multi_chunk', 'fuera_de_dominio']:
            m = means.loc[tipo]
            ax2.plot(m.index, m.values, color=COLORS[tipo], linewidth=2, marker='o', markersize=5, label=LABELS[tipo])
        overall = df.groupby('threshold')['score'].mean()
        ax2.plot(overall.index, overall.values, color=TEXT, linewidth=1.5, linestyle=(0, (1, 2)), label='todas')
        ax2.axvline(best, color=TEXT_2, linestyle=(0, (3, 3)), linewidth=1)
        ax2.set(xlabel='umbral de relevancia (0 = sin umbral)', ylabel='correctness media',
                xticks=sorted(overall.index))
        ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, columnspacing=1)
        ax2.set_title(f"correctness según el umbral (k={config['k']})")
    else:
        ax2.set_visible(False)
    fig.savefig(out / 'threshold.png')
    plt.close(fig)


def bootstrap_ci(d: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Intervalo percentil al 95% de la media, remuestreando preguntas con reposición."""
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n, len(d))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def plot_paired_difference(runs: list[Path], out: Path):
    """Diferencia pareada de correctness (k grande − k chico) por tipo, con IC bootstrap al 95%."""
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
    ax.set_xlabel(f'correctness k={kb} − correctness k={ka} (misma pregunta)')
    ax.set_title(f'k={kb} contra k={ka} en prueba: diferencia pareada e IC 95%')
    fig.savefig(out / 'paired_difference.png')
    plt.close(fig)


def parse_args(argv=None):
    """Lee las opciones de la línea de comandos."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', default=DEFAULT_VERSION, help='versión del RAG cuyos resultados se grafican')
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
        plot_recall(retrieval, best_k, partition, args.system, args.out)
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

    latest = find_latest_run(results, args.system, sha)
    if latest:
        plot_results(latest, args.out)
        written.append(args.out / 'results.png')
    judged = runs[-1] if len(runs) == 2 else latest
    if judged and plot_judges(judged, args.out):
        written.append(args.out / 'judges.png')

    threshold_run = find_threshold_sweep(results, args.system, sha)
    if threshold_run:
        plot_threshold(threshold_run, args.out)
        written.append(args.out / 'threshold.png')

    for path in written:
        logger.info('gráfico escrito en %s', path)
    return written


if __name__ == '__main__':
    setup_logging()
    main()
