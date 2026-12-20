# Barrido de top-k: naive

Partición `calibracion`, 156 preguntas, dataset `evaluacion/dataset.json` (sha256 `58e81d7d87e2`), versión `abce21b0-dirty`.

**k óptimo: 15** — el k más chico cuya correctness media queda a menos de 0.01 de la mejor. Puntaje por k: k=15: 0.965, k=20: 0.968.

## Recuperación por tipo (nivel chunk)

### Recall@k

| k | multi_chunk | single_chunk |
|---|---|---|
| 1 | 0.233 | 0.550 |
| 2 | 0.400 | 0.738 |
| 3 | 0.483 | 0.838 |
| 5 | 0.617 | 0.925 |
| 8 | 0.633 | 0.950 |
| 10 | 0.733 | 0.962 |
| 15 | 0.800 | 0.975 |
| 20 | 0.933 | 0.975 |

### Hit@k

| k | multi_chunk | single_chunk |
|---|---|---|
| 1 | 0.467 | 0.550 |
| 2 | 0.767 | 0.738 |
| 3 | 0.867 | 0.838 |
| 5 | 0.967 | 0.925 |
| 8 | 0.967 | 0.950 |
| 10 | 1.000 | 0.962 |
| 15 | 1.000 | 0.975 |
| 20 | 1.000 | 0.975 |

### MRR@k

| k | multi_chunk | single_chunk |
|---|---|---|
| 1 | 0.467 | 0.550 |
| 2 | 0.617 | 0.644 |
| 3 | 0.650 | 0.677 |
| 5 | 0.672 | 0.698 |
| 8 | 0.672 | 0.701 |
| 10 | 0.675 | 0.702 |
| 15 | 0.675 | 0.703 |
| 20 | 0.675 | 0.703 |

### Precision@k

| k | multi_chunk | single_chunk |
|---|---|---|
| 1 | 0.467 | 0.550 |
| 2 | 0.400 | 0.369 |
| 3 | 0.322 | 0.279 |
| 5 | 0.247 | 0.185 |
| 8 | 0.158 | 0.119 |
| 10 | 0.147 | 0.096 |
| 15 | 0.107 | 0.065 |
| 20 | 0.093 | 0.049 |

## Recuperación a nivel documento (un chunk cuenta si es de un documento esperado)

| k | multi_chunk | single_chunk |
|---|---|---|
| 1 | 0.733 | 0.725 |
| 2 | 0.833 | 0.950 |
| 3 | 0.850 | 0.975 |
| 5 | 0.917 | 0.975 |
| 8 | 0.983 | 0.975 |
| 10 | 1.000 | 0.975 |
| 15 | 1.000 | 0.975 |
| 20 | 1.000 | 0.975 |

## Recall@k por origen de la pregunta (chunk: viendo el chunk; titulo: viendo solo el título)

| ('k', '') | ('multi_chunk', 'chunk') | ('multi_chunk', 'titulo') | ('single_chunk', 'chunk') | ('single_chunk', 'titulo') |
|---|---|---|---|---|
| 1 | 0.300 | 0.100 | 0.717 | 0.050 |
| 2 | 0.350 | 0.500 | 0.917 | 0.200 |
| 3 | 0.400 | 0.650 | 0.967 | 0.450 |
| 5 | 0.475 | 0.900 | 0.967 | 0.800 |
| 8 | 0.475 | 0.950 | 0.967 | 0.900 |
| 10 | 0.600 | 1.000 | 0.967 | 0.950 |
| 15 | 0.700 | 1.000 | 0.967 | 1.000 |
| 20 | 0.900 | 1.000 | 0.967 | 1.000 |

## Recall@k por variante

| ('k', '') | ('multi_chunk', 'informal') | ('multi_chunk', 'original') | ('multi_chunk', 'typo') | ('single_chunk', 'informal') | ('single_chunk', 'original') | ('single_chunk', 'typo') |
|---|---|---|---|---|---|---|
| 1 | 0.333 | 0.222 | 0.222 | 0.375 | 0.708 | 0.500 |
| 2 | 0.500 | 0.444 | 0.361 | 0.875 | 0.833 | 0.667 |
| 3 | 0.667 | 0.556 | 0.417 | 0.875 | 0.958 | 0.771 |
| 5 | 0.667 | 0.667 | 0.583 | 1.000 | 1.000 | 0.875 |
| 8 | 0.667 | 0.667 | 0.611 | 1.000 | 1.000 | 0.917 |
| 10 | 0.833 | 0.722 | 0.722 | 1.000 | 1.000 | 0.938 |
| 15 | 0.833 | 0.889 | 0.750 | 1.000 | 1.000 | 0.958 |
| 20 | 0.833 | 1.000 | 0.917 | 1.000 | 1.000 | 0.958 |

## Recall@k por idioma

| k | en | es | pt |
|---|---|---|---|
| 1 | 0.545 | 0.432 | 0.424 |
| 2 | 0.682 | 0.670 | 0.576 |
| 3 | 0.758 | 0.761 | 0.697 |
| 5 | 0.864 | 0.852 | 0.803 |
| 8 | 0.864 | 0.909 | 0.803 |
| 10 | 0.894 | 0.920 | 0.879 |
| 15 | 0.939 | 0.932 | 0.909 |
| 20 | 0.970 | 0.966 | 0.955 |

## Respuestas por k

### Corrección media (correct=1, partial=0.5)

| k | fuera_de_dominio | multi_chunk | single_chunk |
|---|---|---|---|
| 15 | 0.935 | 0.950 | 0.988 |
| 20 | 0.935 | 0.967 | 0.988 |

### % correctas

| k | fuera_de_dominio | multi_chunk | single_chunk |
|---|---|---|---|
| 15 | 0.913 | 0.900 | 0.975 |
| 20 | 0.913 | 0.933 | 0.975 |

### % citas válidas

| k | fuera_de_dominio | multi_chunk | single_chunk |
|---|---|---|---|
| 15 | 0.087 | 1.000 | 0.750 |
| 20 | 0.130 | 1.000 | 0.750 |

### Tokens por k

| k | generation | judge |
|---|---|---|
| 15 | 1055046 | 100349 |
| 20 | 1403777 | 100673 |
