"""Lectura y escritura de preguntas: JSONL intermedios y el dataset.json final."""
import json
from collections import Counter
from pathlib import Path


def write_jsonl(path, rows) -> int:
    """Escribe una pregunta por línea, a medida que llegan: si se corta, queda lo ya generado.

    Args:
        path: archivo de salida. Se reemplaza si existe.
        rows: iterable de dicts.

    Returns:
        La cantidad de líneas escritas.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            n += 1
    return n


def read_jsonl(path) -> list[dict]:
    """Lee un archivo JSONL.

    Args:
        path: archivo con un JSON por línea.

    Returns:
        Lista de dicts, salteando líneas vacías.
    """
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def merge(generated_dir, fixed_path, dataset_path) -> dict:
    """Arma dataset.json con las preguntas generadas (*.jsonl) y las fijas.

    Args:
        generated_dir: carpeta con los JSONL generados.
        fixed_path: JSON con una lista de preguntas escritas a mano. Si no existe, se ignora.
        dataset_path: archivo de salida.

    Returns:
        Cantidad de preguntas por tipo.

    Raises:
        ValueError: si hay ids repetidos.
    """
    rows = []
    for path in sorted(Path(generated_dir).glob('*.jsonl')):
        rows += read_jsonl(path)
    if Path(fixed_path).exists():
        rows += json.loads(Path(fixed_path).read_text(encoding='utf-8'))

    repeated = [qid for qid, n in Counter(r['id'] for r in rows).items() if n > 1]
    if repeated:
        raise ValueError(f'ids repetidos en el dataset: {repeated[:5]}')

    Path(dataset_path).parent.mkdir(parents=True, exist_ok=True)
    Path(dataset_path).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return dict(Counter(r['tipo'] for r in rows))
