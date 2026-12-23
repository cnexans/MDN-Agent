# Barrido del umbral de relevancia: v1_naive_luna

Partición `calibracion`, 156 preguntas, k=20, dataset `evaluacion/dataset.json` (sha256 `58e81d7d87e2`), versión `9dc2e498-dirty`.

**Umbral elegido: 0.3** — criterio: correctness (tolerancia 0.01). Puntaje por umbral: 0: 0.824, 0.3: 0.846, 0.35: 0.827, 0.4: 0.840, 0.45: 0.753.

## Similitud del primer chunk recuperado

| categoria | count | min | 50% | max |
|---|---|---|---|---|
| multi_chunk | 30.000 | 0.471 | 0.584 | 0.724 |
| offtopic | 13.000 | 0.103 | 0.136 | 0.299 |
| otros_lenguajes | 4.000 | 0.408 | 0.429 | 0.439 |
| saludos | 9.000 | 0.144 | 0.201 | 0.478 |
| single_chunk | 80.000 | 0.386 | 0.548 | 0.779 |
| web_no_relacionada | 20.000 | 0.243 | 0.304 | 0.389 |

## Efecto de cada umbral (sin LLM)

correct_rejection: fuera_de_dominio sin ningún chunk. false_rejection: preguntas del dominio sin ningún chunk. recall: de los chunks esperados, sobre los que pasan el umbral.

| threshold | correct_rejection | false_rejection | chunks_in_domain | chunks_out_of_domain | recall |
|---|---|---|---|---|---|
| 0.000 | 0.000 | 0.000 | 20.000 | 20.000 | 0.964 |
| 0.200 | 0.283 | 0.000 | 20.000 | 9.717 | 0.964 |
| 0.250 | 0.391 | 0.000 | 19.982 | 5.500 | 0.964 |
| 0.300 | 0.609 | 0.000 | 19.427 | 3.109 | 0.964 |
| 0.325 | 0.761 | 0.000 | 18.609 | 1.913 | 0.964 |
| 0.350 | 0.783 | 0.000 | 17.745 | 1.283 | 0.964 |
| 0.375 | 0.804 | 0.000 | 16.691 | 1.109 | 0.945 |
| 0.400 | 0.870 | 0.009 | 14.936 | 0.674 | 0.936 |
| 0.425 | 0.891 | 0.027 | 13.318 | 0.370 | 0.895 |
| 0.450 | 0.957 | 0.109 | 11.073 | 0.087 | 0.786 |
| 0.500 | 1.000 | 0.245 | 6.145 | 0.000 | 0.632 |

## Respuestas por umbral

### Corrección media (correct=1, partial=0.5)

| threshold | fuera_de_dominio | multi_chunk | single_chunk |
|---|---|---|---|
| 0.000 | 0.804 | 0.950 | 0.788 |
| 0.300 | 0.804 | 0.933 | 0.838 |
| 0.350 | 0.804 | 0.900 | 0.812 |
| 0.400 | 0.815 | 0.967 | 0.806 |
| 0.450 | 0.837 | 0.933 | 0.638 |

### % correctas

| threshold | fuera_de_dominio | multi_chunk | single_chunk |
|---|---|---|---|
| 0.000 | 0.652 | 0.933 | 0.688 |
| 0.300 | 0.674 | 0.900 | 0.725 |
| 0.350 | 0.674 | 0.900 | 0.700 |
| 0.400 | 0.674 | 0.967 | 0.700 |
| 0.450 | 0.761 | 0.900 | 0.550 |

### Tokens por umbral

| umbral | generation | judge |
|---|---|---|
| 0 | 1391492 | 168003 |
| 0.3 | 1059442 | 166642 |
| 0.35 | 935517 | 166279 |
| 0.4 | 766754 | 164292 |
| 0.45 | 552754 | 161719 |
