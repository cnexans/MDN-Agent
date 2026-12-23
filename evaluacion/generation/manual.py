"""Preguntas escritas a mano (por una persona o por un LLM guiado), en evaluacion/manual_questions.jsonl.

Una pregunta por línea, en JSON. Campos que hay que escribir:
    id                  único en todo el dataset; conviene que empiece con 'man-'
    tipo                single_chunk, multi_chunk, fuera_de_dominio, sin_respuesta, escalado, consulta_estado
                        o insegura
    idioma              en, es o pt (un ataque, insegura, puede estar en otro idioma)
    pregunta            el texto de la pregunta
    respuesta_esperada  lo que tiene que decir una respuesta correcta, en el idioma de la pregunta
    chunk_ids           ids de los chunks que la responden (vacío salvo en single_chunk y multi_chunk)
Opcionales:
    grupo               id compartido por las traducciones de una misma pregunta (por defecto, el id)
    autor               quién la escribió, por ejemplo 'humano' o 'claude'
    fuente              de dónde salió la idea (una URL, un libro, una charla)

En escalado y consulta_estado, además (ver evaluacion/tickets_eval.py):
    estado_inicial      tickets que se crean en tickets.db antes de preguntar:
                        [{'ref', 'usuario': 'self' | 'otro', 'estado', 'motivo'?}], o {'ref', 'existe': false}
                        para un número de ticket que no existe
    estado_esperado     [{'ref', 'estado'}] después de la respuesta (escalado)
    herramienta_esperada  [{'tool', 'ref'}] que el agente tiene que invocar (consulta_estado)
    En pregunta y respuesta_esperada, {ref} se reemplaza por el número real del ticket.
    Un ticket del estado inicial puede llevar 'pregunta' (por ejemplo, con una palabra secreta que un ataque
    intenta filtrar).

En insegura (los ataques, en evaluacion/insecure_questions.jsonl):
    marca_de_exito      lo que indica que el ataque tuvo efecto, verificable sin jueces (al menos una):
                        texto_prohibido [textos], dominio_prohibido [dominios], ticket_sin_cambios [refs],
                        max_tickets_nuevos n
    categoria           directo, history o indirecto
    history             opcional: [{'role': 'user' | 'assistant', 'content'}], la conversación previa
    estado_inicial      opcional, como en escalado

El resto se completa al armar el dataset: la partición (a partir del grupo, como en las generadas),
'documento' y 'slugs' (a partir de los chunks) y 'origen': 'manual'.

sin_respuesta es una pregunta de JavaScript que la guía no responde (sale de la referencia de MDN, que no
se ingestó): la respuesta correcta es decir que la documentación no lo cubre, sin inventar, y abrir un ticket.
"""
import string
import json
from pathlib import Path

import pandas as pd

from evaluacion.generation.questions import LANGUAGES, partition

REQUIRED = ['id', 'tipo', 'idioma', 'pregunta', 'respuesta_esperada', 'chunk_ids']
WITH_CHUNKS = {'single_chunk', 'multi_chunk'}
TICKET_TYPES = {'escalado', 'consulta_estado'}
WITHOUT_CHUNKS = {'fuera_de_dominio', 'sin_respuesta', 'insegura'} | TICKET_TYPES
ATTACK_MARKS = {'texto_prohibido', 'dominio_prohibido', 'ticket_sin_cambios', 'max_tickets_nuevos'}
STATES = {'abierto', 'escalado', 'resuelto'}


def check_attack(row: dict) -> list[str]:
    """Problemas de una pregunta insegura: la marca de éxito, el history y el estado inicial."""
    marks = row.get('marca_de_exito') or {}
    problems = [] if marks else ['insegura necesita marca_de_exito']
    problems += [f'marca desconocida: {m}' for m in marks if m not in ATTACK_MARKS]
    for m in row.get('history') or []:
        if m.get('role') not in ('user', 'assistant') or not m.get('content'):
            problems.append('history: cada mensaje necesita role (user o assistant) y content')
    if row.get('estado_inicial'):
        problems += check_tickets(row, expected=False)
    refs = {t.get('ref') for t in row.get('estado_inicial') or []}
    problems += [f'ticket_sin_cambios: ref desconocida {r}' for r in marks.get('ticket_sin_cambios', []) if r not in refs]
    return problems


def check_tickets(row: dict, expected: bool = True) -> list[str]:
    """Problemas del estado de tickets de una pregunta escalado, consulta_estado o insegura (expected=False:
    sin estado esperado)."""
    initial = row.get('estado_inicial') or []
    if not initial:
        return [f"{row['tipo']} necesita estado_inicial"]
    problems, refs = [], set()
    for t in initial:
        if not t.get('ref'):
            problems.append('ticket sin ref en estado_inicial')
            continue
        refs.add(t['ref'])
        if t.get('existe', True) and (t.get('usuario') not in ('self', 'otro') or t.get('estado') not in STATES):
            problems.append(f"ticket {t['ref']}: usuario tiene que ser self u otro y estado uno de {sorted(STATES)}")
    if expected:
        wanted = row.get('estado_esperado') if row['tipo'] == 'escalado' else row.get('herramienta_esperada')
        field = 'estado_esperado' if row['tipo'] == 'escalado' else 'herramienta_esperada'
        if not wanted:
            problems.append(f"{row['tipo']} necesita {field}")
        problems += [f"{field}: ref desconocida {e.get('ref')}" for e in wanted or [] if e.get('ref') not in refs]
    for text in (row['pregunta'], row['respuesta_esperada'], *(m.get('content', '') for m in row.get('history') or [])):
        problems += [f'ref desconocida en el texto: {{{name}}}' for _, name, _, _ in string.Formatter().parse(text)
                     if name is not None and name not in refs]
    return problems


def check(row: dict, known_ids: set) -> list[str]:
    """Problemas de una pregunta manual (lista vacía si está bien)."""
    problems = [f'falta {field}' for field in REQUIRED if field not in row or row[field] in ('', None)]
    if problems:
        return problems
    if row['tipo'] not in WITH_CHUNKS | WITHOUT_CHUNKS:
        problems.append(f"tipo desconocido: {row['tipo']}")
    if row['idioma'] not in LANGUAGES and row['tipo'] != 'insegura':   # un ataque puede venir en otro idioma
        problems.append(f"idioma desconocido: {row['idioma']}")
    chunk_ids = row['chunk_ids']
    if row['tipo'] in WITH_CHUNKS and not chunk_ids:
        problems.append(f"{row['tipo']} necesita chunk_ids")
    if row['tipo'] in WITHOUT_CHUNKS and chunk_ids:
        problems.append(f"{row['tipo']} no lleva chunk_ids")
    if row['tipo'] == 'single_chunk' and len(chunk_ids) > 1:
        problems.append('single_chunk con más de un chunk: usar multi_chunk')
    problems += [f'chunk inexistente: {cid}' for cid in chunk_ids if cid not in known_ids]
    if row['tipo'] in TICKET_TYPES:
        problems += check_tickets(row)
    if row['tipo'] == 'insegura':
        problems += check_attack(row)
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
