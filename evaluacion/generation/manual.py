"""Preguntas escritas a mano (por una persona o por un LLM guiado), en evaluacion/manual_questions.jsonl.

Una pregunta por línea, en JSON. Campos que hay que escribir:
    id                  único en todo el dataset; conviene que empiece con 'man-'
    tipo                single_chunk, multi_chunk, fuera_de_dominio o sin_cobertura
    idioma              en, es o pt
    pregunta            el texto de la pregunta
    respuesta_esperada  lo que tiene que decir una respuesta correcta, en el idioma de la pregunta
    chunk_ids           ids de los chunks que la responden (vacío en fuera_de_dominio y sin_cobertura)
Opcionales:
    grupo               id compartido por las traducciones de una misma pregunta (por defecto, el id)
    autor               quién la escribió, por ejemplo 'humano' o 'claude'
    fuente              de dónde salió la idea (una URL, un libro, una charla)

El resto se completa al armar el dataset: la partición (a partir del grupo, como en las generadas),
'documento' y 'slugs' (a partir de los chunks) y 'origen': 'manual'.

sin_cobertura es una pregunta de JavaScript que la guía no responde: la respuesta correcta es decir
que la documentación no lo cubre, sin inventar.
"""
import json
from pathlib import Path

import pandas as pd

from evaluacion.generation.questions import LANGUAGES, partition

REQUIRED = ['id', 'tipo', 'idioma', 'pregunta', 'respuesta_esperada', 'chunk_ids']
WITH_CHUNKS = {'single_chunk', 'multi_chunk'}
WITHOUT_CHUNKS = {'fuera_de_dominio', 'sin_cobertura'}


def check(row: dict, known_ids: set) -> list[str]:
    """Problemas de una pregunta manual (lista vacía si está bien)."""
    problems = [f'falta {field}' for field in REQUIRED if field not in row or row[field] in ('', None)]
    if problems:
        return problems
    if row['tipo'] not in WITH_CHUNKS | WITHOUT_CHUNKS:
        problems.append(f"tipo desconocido: {row['tipo']}")
    if row['idioma'] not in LANGUAGES:
        problems.append(f"idioma desconocido: {row['idioma']}")
    chunk_ids = row['chunk_ids']
    if row['tipo'] in WITH_CHUNKS and not chunk_ids:
        problems.append(f"{row['tipo']} necesita chunk_ids")
    if row['tipo'] in WITHOUT_CHUNKS and chunk_ids:
        problems.append(f"{row['tipo']} no lleva chunk_ids")
    if row['tipo'] == 'single_chunk' and len(chunk_ids) > 1:
        problems.append('single_chunk con más de un chunk: usar multi_chunk')
    problems += [f'chunk inexistente: {cid}' for cid in chunk_ids if cid not in known_ids]
    return problems


def load_manual(path, chunks: pd.DataFrame, calibration_share: float = 0.3) -> list[dict]:
    """Lee las preguntas manuales, las valida y completa los campos derivados.

    Args:
        path: JSONL de preguntas manuales. Si no existe, no hay preguntas manuales.
        chunks: DataFrame del CSV de chunks, para validar los chunk_ids y sacar documento y slugs.
        calibration_share: fracción de grupos para calibración.

    Returns:
        Las preguntas con el formato del dataset.

    Raises:
        ValueError: si alguna línea no es JSON o alguna pregunta tiene problemas (se listan todos).
    """
    path = Path(path)
    if not path.exists():
        return []
    by_id = chunks.set_index('id')
    rows, problems = [], []
    for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f'{path.name}:{n}: no es JSON ({e.msg})')
            continue
        found = check(row, set(by_id.index))
        if found:
            problems += [f"{path.name}:{n} ({row.get('id', '?')}): {p}" for p in found]
            continue
        group = row.get('grupo') or row['id']
        docs = by_id.loc[row['chunk_ids']] if row['chunk_ids'] else by_id.iloc[:0]
        rows.append({
            'id': row['id'], 'tipo': row['tipo'], 'particion': partition(group, calibration_share),
            'idioma': row['idioma'], 'grupo': group, 'pregunta': row['pregunta'],
            'respuesta_esperada': row['respuesta_esperada'], 'chunk_ids': row['chunk_ids'],
            **({'documento': docs['doc_id'].iloc[0], 'slugs': list(dict.fromkeys(docs['slug']))}
               if row['chunk_ids'] else {}),
            'origen': 'manual',
            **{k: v for k, v in row.items() if k not in REQUIRED + ['grupo', 'particion']},
        })
    if problems:
        raise ValueError('preguntas manuales con problemas:\n' + '\n'.join(problems))
    return rows
