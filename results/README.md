# Resultados iniciales

`reference_seed42.json` es salida real de la ejecución local de referencia con seed 42, 64 dimensiones y 256 filas. Siete tests pasaron. El entorno está incluido en el JSON. No se ejecutó PMTP ni SEMQ: no estaban instalados y el entorno no podía acceder a GitHub para instalarlos.

| Condición | Recall@1 de identidad | Filas con código cambiado |
|---|---:|---:|
| Identidad | 1.0 | 0 |
| Ruido diminuto | 1.0 | 0 |
| Fila incorrecta | 0.0 | 256 |
| Aleatorio | 0.00390625 | 256 |
| Rotado sin alinear | 0.0 | 256 |
| Alineado en datos separados | 1.0 | 0 |
| Cuantización uniforme de referencia | 1.0 | 0 |

La última condición re-encodea el vector reconstruido; igualdad de códigos no prueba recuperación exacta. La tarea de recuperar un vector artificial entre distractores es sencilla; no representa conocimiento de un LLM. La similitud después de la primera cuantización se estabilizó en ~0.9561 durante veinte ciclos; no se observó degradación acumulativa en esta configuración.

Defecto de ortogonalidad: original 7.73e-16, cuantizado 0.6139, retraído 3.55e-15. Coseno medio de columnas tras retracción: 0.9624. No es un resultado de POLYDIM ni de SEMQ.

# Resultados v0.2

Todos los archivos son salida real de ejecuciones locales con vectores sintéticos (Python 3.13, NumPy/SciPy y SEMQ 1.1.0 desde PyPI; el entorno queda registrado en cada JSON cuando corresponde). No se ejecutó PMTP. 17 tests pasaron con SEMQ instalado; sin SEMQ pasan 14 y los 3 de SEMQ se saltan.

| Archivo | Comando | Contenido |
|---|---|---|
| `semq_seed42.json` | `latentbridge --seed 42 --semq` | Experimento de referencia + controles SEMQ con `Floor` + compresión SEMQ |
| `multiseed_10.json` | `latentbridge --seeds 1 … 10 --semq` | Media, desvío, mínimo y máximo de las métricas en 10 semillas |
| `crossmodel_synthetic.json` | `latentbridge-crossmodel --seeds 0 1 2 3 4` | E07: Stiefel vs lineal vs relativa por nivel de distorsión |
| `crossmodel_glove_wiki_vs_twitter.json` | `scripts/glove_pairs.py` + `latentbridge-crossmodel --emb-a … --emb-b …` | E07 con embeddings reales: GloVe Wikipedia vs GloVe Twitter, 20.000 palabras |
| `repro_glove_wiki_vs_twitter.json` | mismo comando, otra máquina (Windows 11, NumPy 2.5.5) | Reproducción independiente; coincide exactamente (ver `docs/reproductions.md`) |

## SEMQ: controles con `Floor` (10 semillas)

| Caso | Filas cambiadas SEMQ | Dentro del floor | Filas cambiadas, referencia uniforme |
|---|---:|---:|---:|
| Idéntico | 0 | 10/10 | 0 |
| Ruido 1e-6 | 0.4 ± 0.7 | 10/10 | 0.1 ± 0.3 |
| Reconstrucción nula no usada al calibrar (1e-5) | 4.4 ± 1.7 | 9/10 | 1.1 ± 1.4 |
| Ruido 1e-3 | 203.4 ± 9.0 | 0/10 | 82.4 ± 8.0 |
| Ruido 1e-2 | 256 | 0/10 | 252.3 ± 1.3 |
| Una fila reemplazada | 1 | 0/10 | 1 |
| Filas desplazadas | 256 | 0/10 | 256 |
| Aleatorio | 256 | 0/10 | 256 |

El floor se calibró con 5 reconstrucciones nulas **simuladas** (ruido gaussiano 1e-5 sobre el mismo corpus), no con reconstrucciones reales en otro hardware. La falsa alarma en 1 de 10 semillas es coherente con lo que documenta SEMQ (hasta 1/(nulos+1) por chequeo cuando los nulos varían); más reconstrucciones nulas la reducirían.

## Compresión

| Método | Bytes por vector (64 dim) | Coseno medio |
|---|---:|---:|
| FP32 | 256 | 1 |
| SEMQ quant bins=16 | 40 | 0.9943 |
| SEMQ quant bins=8 | 32 | 0.9912 |
| SEMQ quant bins=4 | 24 | 0.9806 |
| Uniforme 8 bits (empaquetado ideal) | 64 | 0.9998 |
| Uniforme 4 bits (empaquetado ideal) | 32 | 0.9562 |
| Uniforme 2 bits (empaquetado ideal) | 16 | 0.8012 |

Desvíos ≤ 0.003 en todas las filas. Recall@1 de identidades sintéticas = 1.0 en todos los métodos: esta tarea no discrimina entre ellos.

## E07: alineación entre espacios

Ver las tablas en el README principal y el detalle en `crossmodel_synthetic.json` y `crossmodel_glove_wiki_vs_twitter.json`. Los vectores GloVe se descargaron de las releases de gensim-data en GitHub y se leyeron como texto numérico, sin ejecutar código descargado; `data/` no se sube al repositorio. El control con pares mezclados queda en el nivel de azar en todos los niveles, lo que confirma que la recuperación medida proviene de los pares correctos.

## E07 con ajuste de hiperparámetros (comparación justa)

`crossmodel_glove_tuned.json`: `latentbridge-crossmodel --emb-a data/glove/a.npy --emb-b data/glove/b.npy --seeds 0 1 2 3 4 --tune`.
Ridge (1e-5 … 1e-1) y cantidad de anclas (64 … 2048) se eligen por recall@1 en un 20% de validación **dentro de los pares de entrenamiento**; los pares de evaluación no se usan para elegir (hay un test que reemplaza las filas de evaluación por ruido y verifica que la elección no cambia). Luego se reajusta con todo el entrenamiento. Stiefel no tiene hiperparámetros.

| Método | Recall@1 | Recall@10 |
|---|---:|---:|
| Stiefel (ortonormal) | **0.559 ± 0.002** | **0.786 ± 0.002** |
| Lineal ridge 1e-3 (v0.2) | 0.464 ± 0.002 | 0.721 ± 0.002 |
| Lineal ridge ajustado (1e-5 en 5/5 semillas) | 0.491 ± 0.001 | 0.742 ± 0.002 |
| Relativa, 256 anclas (v0.2) | 0.171 ± 0.009 | 0.372 ± 0.016 |
| Relativa ajustada (2048 anclas en 4/5, 1024 en 1/5) | 0.232 ± 0.006 | 0.447 ± 0.007 |
| Control mezclado | 0.0001 | 0.002 |

El ajuste mejora al lineal en ~3 puntos y a la relativa en ~6, pero Stiefel sigue ~7 puntos arriba. Ambos valores elegidos quedaron en el borde de la grilla; una prueba exploratoria solo sobre validación (semillas 0–2) con ridge 1e-8 y 1e-6 y con 4096/8000 anclas mostró meseta (lineal 0.625–0.645 sin cambios; relativa +0.01 como máximo, frente a 0.68–0.69 de Stiefel en la misma validación), así que extender la grilla no cambia la conclusión. El recall de validación es más alto que el de evaluación porque hay 2.000 candidatos en lugar de 10.000.

## E07 con modelos de oraciones (SciFact)

Textos: los primeros 5.000 documentos del corpus SciFact de BEIR (título + abstract; Wadden et al. 2020, CC BY-NC 2.0; `scripts/scifact_texts.py`). Embeddings con `scripts/make_embeddings.py`; modelos, commits de Hugging Face y versiones (torch 2.15.0+cpu, transformers 5.26.0, sentence-transformers 6.3.0) quedan en `embedding_meta` de cada JSON. 2.500 pares para ajustar y 2.500 para evaluar (azar = 0.0004), 5 semillas, `--tune`.

| Método | MiniLM-L6 (384) → bge-small-v1.5 (384) | MiniLM-L6 (384) → mpnet-base-v2 (768) |
|---|---:|---:|
| Stiefel | **0.997 ± 0.001** | **0.998 ± 0.000** |
| Lineal ridge 1e-3 | 0.962 ± 0.004 | 0.984 ± 0.002 |
| Lineal ajustado (ridge 1e-5) | 0.992 ± 0.002 | 0.995 ± 0.002 |
| Relativa 256 anclas | 0.143 ± 0.018 | 0.767 ± 0.015 |
| Relativa ajustada (512–2000 anclas) | 0.171 ± 0.016 | 0.820 ± 0.013 |
| Sin alinear | 0.572 ± 0.010 | n/a (dimensiones distintas) |
| Control mezclado | 0.001 | 0.001 |

Recall@1. Recall@10 de Stiefel y lineal = 1.000 en ambos pares.

Lectura: Stiefel queda primero también con modelos de oraciones, pero la tarea está **saturada**: identificar cuál de 2.500 abstracts es cuál es fácil porque los abstracts son muy distintos entre sí, así que la diferencia con el lineal ajustado (0.3–0.5 puntos) es chica y poco informativa. La tarea de recuperación con consultas (E09) es la prueba más exigente.

Hallazgo inesperado: MiniLM y bge-small **sin alinear** recuperan 57%. Las coordenadas se corresponden: la correlación media entre la misma dimensión de ambos modelos es 0.25 (0.003 con dimensiones permutadas). Es compatible con una inicialización común de ambos modelos, pero no lo verificamos. Ese par es más fácil que dos modelos independientes; el par con mpnet (otra arquitectura, otra dimensión) no tiene ese atajo. La representación relativa rinde mal con bge (0.17) y bien con mpnet (0.82); una hipótesis no probada es la anisotropía de bge (cosenos altos entre cualquier par de textos), que aplana los cosenos a las anclas.

## E09: recuperación real entre modelos (BEIR SciFact)

`scripts/beir_retrieval.py`: las 300 consultas de test de SciFact se embeben con el modelo A (all-MiniLM-L6-v2), se mapean al espacio de B y se buscan en el corpus completo (5.183 abstracts) embebido con B. Relevancia de `qrels/test.tsv`. El mapa nunca ve consultas ni etiquetas de relevancia; se ajusta con pares de documentos de dos fuentes:

- **corpus SciFact** (transductivo: el mismo corpus donde se busca, sin consultas);
- **externo**: NFCorpus de BEIR (3.633 documentos médicos, disjunto de SciFact).

Cada semilla ajusta con un 80% aleatorio de esos pares (5 semillas). Ridge y anclas se eligen con validación interna sobre los pares de ajuste. En la tabla principal, las consultas se embeben sin prefijo de instrucción.

**Con el prefijo de consulta de bge** (`--query-prefix-b "Represent this sentence for searching relevant passages: "`, el que indica su model card; documentos sin prefijo; `retrieval_scifact_minilm_to_bge_prefixed.json`), el techo de bge **baja** de 0.721 a 0.706 de nDCG@10 (Recall@10 de 0.840 a 0.830). Esperábamos que subiera, y no subió. La model card de la v1.5 aclara que sin instrucción la pérdida es leve en general; en SciFact las consultas son afirmaciones científicas, no preguntas, lo que podría explicarlo (no lo probamos). Los métodos mapeados no cambian porque usan consultas de A y corpus de B, que no llevan prefijo. Con el techo con prefijo, el mejor mapeo llega al 90% del techo en lugar del 88%; las conclusiones no cambian.

nDCG@10 (Recall@10 entre paréntesis):

| | MiniLM → bge-small | MiniLM → mpnet |
|---|---:|---:|
| Techo: consultas embebidas con B | 0.721 (0.840) | 0.653 (0.790) |
| Solo A (consultas y corpus con A) | 0.648 (0.788) | 0.648 (0.788) |
| Piso: A sin alinear contra corpus B | 0.216 (0.323) | n/a (384 vs 768) |
| Stiefel, ajuste en corpus SciFact | 0.612 (0.780) | **0.577 (0.745)** |
| Lineal ajustado, corpus SciFact | **0.634 (0.790)** | 0.549 (0.708) |
| Relativa ajustada, corpus SciFact | 0.115 (0.205) | 0.288 (0.420) |
| Stiefel, ajuste externo (NFCorpus) | 0.536 (0.695) | **0.482 (0.654)** |
| Lineal ajustado, externo | 0.544 (0.695) | 0.415 (0.570) |
| Relativa ajustada, externo | 0.130 (0.228) | 0.212 (0.320) |
| Control mezclado | ≤ 0.003 | ≤ 0.002 |

Desvíos ≤ 0.01 salvo relativa en bge con ajuste SciFact (± 0.036).

Lectura:
- Mapear consultas recupera buena parte del techo: con el mejor método, 88% del nDCG@10 del techo en ambos pares con ajuste transductivo, y 74–75% con ajuste externo.
- **Ningún mapeo supera a usar el modelo A solo** (0.648). En esta tarea, traducir consultas tiene sentido solo si hay que buscar en un índice ya construido con B y no se puede re-embeber el corpus.
- Stiefel vs lineal depende del par: con mpnet (dimensión y arquitectura distintas) Stiefel gana por 3 puntos (transductivo) y por 7 (externo); con bge el lineal gana por 2 puntos (transductivo) y empatan con ajuste externo (0.536 vs 0.544, dentro de ~1.5 desvíos).
- Ajustar con un corpus de otro dominio cuesta 8–10 puntos: el mapa aprendido no es universal.
- La representación relativa queda muy por debajo en todos los casos.

## E09 en un segundo dataset: NFCorpus (BEIR)

Mismo protocolo que en SciFact, con NFCorpus como dataset de búsqueda (3.633 documentos médicos y de nutrición, 323 consultas de test escritas por público general, relevancia graduada 1–2) y el corpus de SciFact (5.183 documentos) como corpus externo para ajustar. Archivos: `retrieval_nfcorpus_minilm_to_{bge,bge_prefixed,mpnet}.json`. Los nombres de caché de `scripts/beir_retrieval.py` ahora dependen del dataset (antes decían "scifact" fijo, lo que habría reutilizado embeddings equivocados); el ajuste transductivo se llama `target_corpus` (en los JSON de SciFact, `scifact_corpus`).

nDCG@10 (desvíos ≤ 0.004 salvo relativa externa en bge, ± 0.014):

| | MiniLM → bge-small | MiniLM → mpnet |
|---|---:|---:|
| Techo: consultas con B (bge con prefijo: 0.344) | 0.341 | 0.333 |
| Solo A | 0.319 | 0.319 |
| Piso: A sin alinear | 0.125 | n/a |
| Stiefel, ajuste en NFCorpus | **0.283** | **0.288** |
| Lineal ajustado, NFCorpus | 0.260 | 0.263 |
| Relativa ajustada, NFCorpus | 0.111 | 0.145 |
| Stiefel, ajuste externo (SciFact) | **0.249** | **0.255** |
| Lineal ajustado, externo | 0.228 | 0.215 |
| Relativa ajustada, externo | 0.078 | 0.118 |
| Control mezclado | ≤ 0.012 | ≤ 0.013 |

Los techos coinciden en orden de magnitud con lo publicado para estos modelos en NFCorpus (~0.31–0.34), lo que sirve de verificación del pipeline. Recall@10 es bajo en todos los métodos (≤ 0.17) porque cada consulta tiene muchos documentos relevantes; por eso el control mezclado queda en ~0.01 y no en 0.

Lectura, junto con SciFact:
- **Se repite el resultado negativo:** ningún mapeo supera a usar el modelo A solo.
- El mejor mapeo alcanza 83–86% del techo con ajuste transductivo y 73–77% con ajuste externo; en SciFact, 88% y 74–75%.
- **Stiefel le gana al lineal en las 4 condiciones de NFCorpus** (2–4 puntos). En total, Stiefel gana en 6 de 8 condiciones; las dos excepciones son MiniLM→bge en SciFact (el lineal gana por 2 puntos con ajuste transductivo; con ajuste externo es casi un empate).
- El prefijo de consulta de bge sube el techo 0.003 en NFCorpus y lo baja 0.015 en SciFact: efecto chico y de signo variable.
- Límites: dos datasets, un solo modelo emisor (MiniLM) y diferencias de pocos puntos sin intervalos por consulta.

## Par de modelos independiente: MiniLM vs multilingual-e5-small

**Chequeo de independencia** (descartable, no versionado; 1.000 abstracts de SciFact, 384 dimensiones; correlación media entre la misma coordenada de MiniLM y del candidato, y recall@1 sin alinear):

| Candidato | Correlación misma coordenada | Con coordenadas permutadas | Recall@1 sin alinear |
|---|---:|---:|---:|
| BAAI/bge-small-en-v1.5 | 0.249 | 0.006 | 0.667 |
| thenlper/gte-small | 0.264 | −0.003 | 0.703 |
| intfloat/e5-small-v2 | 0.299 | −0.001 | 0.846 |
| intfloat/multilingual-e5-small | **0.002** | 0.005 | **0.000** |

Los tres modelos ingleses de 384 dimensiones comparten coordenadas con all-MiniLM-L6-v2; es compatible con que todos partan de checkpoints de la familia MiniLM (no verificado en sus model cards). Por eso los pares "MiniLM vs bge" anteriores no son modelos independientes. multilingual-e5-small (tokenizer XLM-R) no comparte coordenadas: es el par independiente que usamos acá. Siguiendo su model card, los documentos llevan `passage: ` y las consultas `query: ` (`--prefix-b`, `--doc-prefix-b`, `--query-prefix-b`).

**E07** (`crossmodel_scifact_minilm_vs_me5.json`, 5.000 abstracts, 5 semillas, recall@1): Stiefel **0.970 ± 0.003**, lineal ajustado 0.945 ± 0.004, lineal ridge 1e-3 0.854, relativa ajustada 0.113, sin alinear 0.000, control 0.001.

**E09** (`retrieval_{scifact,nfcorpus}_minilm_to_me5.json`, nDCG@10):

| | SciFact | NFCorpus |
|---|---:|---:|
| Techo: e5 directo | 0.681 | 0.311 |
| Solo MiniLM | 0.648 | 0.319 |
| Piso: sin alinear | 0.002 | 0.008 |
| Stiefel, ajuste en el corpus | **0.510** | **0.231** |
| Lineal ajustado, ajuste en el corpus | 0.499 | 0.207 |
| Stiefel, ajuste externo | **0.353** | **0.161** |
| Lineal ajustado, ajuste externo | 0.327 | 0.140 |
| Relativa ajustada (corpus / externo) | 0.086 / 0.082 | 0.078 / 0.055 |
| Control mezclado | ≤ 0.001 | ≤ 0.012 |

Desvíos ≤ 0.007.

Lectura:
- Con modelos realmente independientes, el piso sin alinear es cero, como debe ser, y traducir **cuesta mucho más**: el mejor mapeo llega a ~75% del techo con ajuste en el corpus (antes 83–88%) y a ~52% con ajuste externo (antes 73–77%). Parte del buen rendimiento anterior venía de las coordenadas compartidas.
- **Stiefel le gana al lineal ajustado en las 4 condiciones** (1–3 puntos) y en E07. Sumando todo E09, Stiefel gana en 10 de 12 condiciones; las 2 excepciones son MiniLM→bge en SciFact.
- Sigue sin haber ningún mapeo que supere a usar el modelo A solo.
- Límites: un solo par independiente, un solo emisor (MiniLM), sin intervalos por consulta. Las diferencias Stiefel−lineal son chicas en valor absoluto, aunque consistentes.

## E09: intervalos de confianza por consulta (bootstrap pareado)

`scripts/bootstrap_e09.py` → `bootstrap_e09.json`. Reconstruye las 12 condiciones de E09 desde la caché de embeddings (mismos mapas y semillas; los promedios coinciden exactamente con los JSON publicados), promedia el nDCG@10 de cada consulta sobre las 5 semillas y hace bootstrap pareado sobre consultas (10.000 remuestreos, intervalo percentil 95%). Los p-valores se corrigen por Holm dentro de cada comparación (12 condiciones).

**Stiefel − lineal ajustado** (nDCG@10):

| Dataset | Par | Ajuste | Diferencia [IC 95%] | p Holm |
|---|---|---|---:|---:|
| SciFact | MiniLM→bge | corpus | −0.022 [−0.042, −0.001] | 0.16 |
| SciFact | MiniLM→bge | externo | −0.008 [−0.035, +0.017] | 0.77 |
| SciFact | MiniLM→mpnet | corpus | +0.028 [+0.011, +0.045] | 0.005 |
| SciFact | MiniLM→mpnet | externo | +0.068 [+0.046, +0.090] | < 0.001 |
| SciFact | MiniLM→me5 | corpus | +0.011 [−0.014, +0.037] | 0.77 |
| SciFact | MiniLM→me5 | externo | +0.026 [−0.002, +0.054] | 0.20 |
| NFCorpus | MiniLM→bge | corpus | +0.023 [+0.008, +0.038] | 0.018 |
| NFCorpus | MiniLM→bge | externo | +0.021 [+0.006, +0.036] | 0.022 |
| NFCorpus | MiniLM→mpnet | corpus | +0.025 [+0.013, +0.038] | < 0.001 |
| NFCorpus | MiniLM→mpnet | externo | +0.040 [+0.029, +0.051] | < 0.001 |
| NFCorpus | MiniLM→me5 | corpus | +0.024 [+0.009, +0.039] | 0.008 |
| NFCorpus | MiniLM→me5 | externo | +0.020 [+0.007, +0.034] | 0.018 |

Lectura:
- **Stiefel supera al lineal ajustado con significancia (Holm < 0.05) en 8 de 12 condiciones**: las 6 de NFCorpus y las 2 de MiniLM→mpnet en SciFact. En las otras 4 no hay diferencia significativa; el lineal **no** gana significativamente en ninguna. La ventaja de 10/12 que contábamos antes, en crudo, era en parte ruido: queda en 8/12.
- En el par independiente (me5), Stiefel gana con significancia en NFCorpus pero no en SciFact (intervalos que tocan el cero).
- **Traducir contra usar el modelo A solo:** Stiefel queda significativamente por debajo de A en las 12 condiciones (Holm < 0.005), y el lineal en 11 de 12 (la excepción, MiniLM→bge en SciFact con ajuste en el corpus, no es significativa: −0.015 [−0.046, +0.015]). El resultado negativo se sostiene.
- Límites: el bootstrap toma las consultas como la fuente de variación; la variación por semilla del mapa se promedia, no se modela. Son 300–323 consultas por dataset y un solo emisor (MiniLM).

## Fase 1: robustez de E09 (más pares, dirección inversa, ArguAna, mapas centrados)

`scripts/bootstrap_e09.py --config configs/e09_phase1.json` → `bootstrap_e09_phase1.json`. 4 pares independientes en ambas direcciones (MiniLM ↔ multilingual-e5-small, mpnet ↔ multilingual-e5-small) × 3 datasets (SciFact, NFCorpus, **ArguAna**) × 2 ajustes = 24 condiciones; bootstrap pareado sobre consultas, Holm sobre las 24. La configuración por defecto sigue reproduciendo `bootstrap_e09.json` exactamente.

**ArguAna:** 8.674 documentos y 1.406 consultas. 1.298 consultas también están en el corpus con el mismo id; como hace BEIR (`ignore_identical_ids`), ese documento se excluye del ranking (`--ignore-identical-ids`), y los documentos que son consultas se excluyen siempre del ajuste transductivo (en SciFact y NFCorpus no hay solapamiento: resultados idénticos). Corpus externo: SciFact. Controles mezclados ≤ 0.001 (`retrieval_arguana_*.json`). Techo de MiniLM 0.499, en línea con lo publicado.

**Hallazgo: la rotación pura colapsa cuando el emisor es anisotrópico.** multilingual-e5-small tiene coseno medio 0.82 entre documentos cualesquiera (MiniLM: 0.145). Rotar conserva esa componente común, que en el espacio receptor se vuelve un sesgo por documento: con Stiefel puro, me5 → MiniLM en SciFact, un mismo documento aparece en el top-10 de 189 de 300 consultas (nDCG 0.108; con ajuste externo, 0.013). Agregamos `stiefel_centered` (restar la media del emisor calculada con los pares de ajuste, luego rotar: traslación + rotación) y, para comparar en igualdad, `linear_centered` (ridge con intercepto).

nDCG@10 (promedio por consulta sobre 5 semillas). S = Stiefel, L = lineal ajustado, Sc/Lc = centrados.

| Dataset | Par | Ajuste | Techo | Emisor solo | S | L | Sc | Lc |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SciFact | MiniLM→me5 | corpus | 0.681 | 0.648 | 0.510 | 0.499 | 0.471 | 0.413 |
| SciFact | MiniLM→me5 | externo | 0.681 | 0.648 | 0.353 | 0.327 | 0.296 | 0.243 |
| SciFact | me5→MiniLM | corpus | 0.648 | 0.681 | 0.108 | 0.493 | 0.522 | 0.443 |
| SciFact | me5→MiniLM | externo | 0.648 | 0.681 | 0.013 | 0.337 | 0.326 | 0.294 |
| SciFact | mpnet→me5 | corpus | 0.681 | 0.653 | 0.562 | 0.548 | 0.535 | 0.486 |
| SciFact | mpnet→me5 | externo | 0.681 | 0.653 | 0.402 | 0.368 | 0.345 | 0.288 |
| SciFact | me5→mpnet | corpus | 0.653 | 0.681 | 0.112 | 0.486 | 0.542 | 0.437 |
| SciFact | me5→mpnet | externo | 0.653 | 0.681 | 0.012 | 0.263 | 0.357 | 0.293 |
| NFCorpus | MiniLM→me5 | corpus | 0.311 | 0.319 | 0.231 | 0.207 | 0.190 | 0.172 |
| NFCorpus | MiniLM→me5 | externo | 0.311 | 0.319 | 0.161 | 0.140 | 0.141 | 0.110 |
| NFCorpus | me5→MiniLM | corpus | 0.319 | 0.311 | 0.074 | 0.210 | 0.191 | 0.176 |
| NFCorpus | me5→MiniLM | externo | 0.319 | 0.311 | 0.031 | 0.160 | 0.150 | 0.146 |
| NFCorpus | mpnet→me5 | corpus | 0.311 | 0.333 | 0.253 | 0.212 | 0.207 | 0.178 |
| NFCorpus | mpnet→me5 | externo | 0.311 | 0.333 | 0.193 | 0.148 | 0.176 | 0.126 |
| NFCorpus | me5→mpnet | corpus | 0.333 | 0.311 | 0.061 | 0.226 | 0.213 | 0.190 |
| NFCorpus | me5→mpnet | externo | 0.333 | 0.311 | 0.036 | 0.177 | 0.185 | 0.171 |
| ArguAna | MiniLM→me5 | corpus | 0.414 | 0.499 | 0.440 | 0.359 | 0.423 | 0.406 |
| ArguAna | MiniLM→me5 | externo | 0.414 | 0.499 | 0.237 | 0.188 | 0.230 | 0.199 |
| ArguAna | me5→MiniLM | corpus | 0.499 | 0.414 | 0.041 | 0.410 | 0.429 | 0.424 |
| ArguAna | me5→MiniLM | externo | 0.499 | 0.414 | 0.002 | 0.154 | 0.181 | 0.177 |
| ArguAna | mpnet→me5 | corpus | 0.414 | 0.466 | 0.444 | 0.400 | 0.426 | 0.433 |
| ArguAna | mpnet→me5 | externo | 0.414 | 0.466 | 0.242 | 0.149 | 0.230 | 0.165 |
| ArguAna | me5→mpnet | corpus | 0.466 | 0.414 | 0.069 | 0.400 | 0.423 | 0.410 |
| ArguAna | me5→mpnet | externo | 0.466 | 0.414 | 0.005 | 0.108 | 0.156 | 0.140 |

Comparaciones con significancia (Holm < 0.05 sobre 24 condiciones):

| Comparación | Emisor isotrópico (MiniLM, mpnet; 12) | Emisor anisotrópico (me5; 12) |
|---|---|---|
| Stiefel puro − lineal | + en 8, − en 0 (SciFact no significativo) | **− en 12** (colapso) |
| Stiefel centrado − Stiefel puro | + en 0, − en 12 (−0.007 a −0.057) | **+ en 12** (+0.117 a +0.430) |
| Stiefel centrado − lineal centrado | + en 11, − en 0 | + en 6, − en 0 |
| Mejor mapa ortonormal − emisor solo | − en 12 | − en 10; 2 no significativas a favor del mapa (ArguAna, ajuste en el corpus: +0.015 y +0.010) |

Lectura:
- **"Stiefel iguala o mejora al lineal" (v0.3) vale solo para emisores isotrópicos.** Con un emisor anisotrópico, la rotación pura es el peor método por lejos. La restricción ortonormal necesita un paso previo de centrado (traslación); con él, el mapa ortonormal vuelve a ser el mejor en su familia: Stiefel centrado supera al lineal centrado en 17 de 24 condiciones y nunca pierde con significancia.
- **No hay una receta única:** centrar ayuda mucho con el emisor anisotrópico y perjudica un poco con los isotrópicos. Elegir entre las dos variantes con validación interna es el paso obvio siguiente (no hecho).
- **Traducir sigue sin superar al emisor solo con significancia en ninguna condición.** Las únicas dos excepciones numéricas aparecen en ArguAna cuando el receptor (MiniLM, mpnet) es mejor que el emisor (me5) en esa tarea.
- En ArguAna, MiniLM → me5 con Stiefel (0.440) supera al propio techo de me5 (0.414): el receptor no es necesariamente un techo cuando el emisor es mejor en la tarea.
- Límites: me5 usa `query: ` / `passage: ` también en ArguAna; su model card sugiere `query: ` en ambos lados para tareas simétricas, así que su techo allí podría estar subestimado (no probado). Solo 3 modelos; un único emisor anisotrópico.

## Elección automática del centrado (sin consultas ni etiquetas)

`bootstrap_e09_auto.json` (misma configuración que la fase 1; las métricas anteriores no cambian, y la configuración por defecto sigue reproduciendo v0.3). `tune_centering` decide, para cada mapa y cada semilla, si centrar o no comparando las dos variantes en una validación interna sobre los **pares de documentos de ajuste** (recall@1 del documento emparejado, 20% de validación). No usa consultas ni relevancia. `stiefel_auto` y `linear_auto` aplican esa elección.

**¿Elige bien?** Se compara con el "oráculo": la variante que realmente rinde más en las consultas de test.
- **Stiefel: coincide en 98% de las elecciones** (118 de 120: 24 condiciones × 5 semillas). Centra siempre con el emisor anisotrópico (me5) y casi nunca con MiniLM o mpnet. Pérdida frente al oráculo: 0.0008 de nDCG@10 en promedio, 0.011 como máximo.
- **Lineal: coincide en 44%**, es decir, el criterio no sirve para el lineal. Las dos variantes lineales rinden parecido y la validación de identidad no anticipa cuál busca mejor.

**Resultados** (Holm sobre 24 condiciones):

| Comparación | + significativo | − significativo | No significativo |
|---|---:|---:|---:|
| Stiefel auto − lineal auto | 17 | 0 | 7 |
| Stiefel auto − emisor solo | 0 | 21 | 3 |

Como el criterio elige mal para el lineal, también comparamos Stiefel auto contra **el mejor lineal en test** (oráculo, ventaja injusta para el lineal): Stiefel auto queda arriba en 20 de 24 condiciones. Las 4 excepciones (−0.010 a −0.019) son todas con me5 como emisor, en SciFact y NFCorpus.

Las 3 condiciones no significativas contra el emisor solo son de ArguAna con ajuste en el corpus: me5→MiniLM (+0.015), me5→mpnet (+0.010) y mpnet→me5 (−0.022).

Lectura:
- **Un mapa ortonormal con la decisión de centrado tomada solo con documentos funciona en todas las condiciones probadas.** Recupera el colapso del emisor anisotrópico y conserva la ventaja con emisores isotrópicos, sin ver consultas ni etiquetas.
- Esto convierte el hallazgo de la fase 1 en una receta: "traslación si hace falta + rotación", decidida automáticamente.
- El resultado negativo se mantiene: en ninguna condición traducir supera al emisor solo con significancia.
- Límites: la regla se validó con 3 modelos y un único emisor anisotrópico; la ventaja frente al lineal depende en parte de que la elección automática del lineal es mala (contra el lineal oráculo, 20/24).

## Fase 2, punto 0: auditoría previa (fugas, reproducción y procedencia)

**Revisión independiente de fugas** (`src/latentbridge/retrieval.py`, `scripts/bootstrap_e09.py` y lo que llaman), hecha por un revisor separado con mediciones sobre los datos:
- **Sin fuga de test hacia el ajuste.** Las consultas y la relevancia solo se usan para proyectar y puntuar; `tune_ridge`, `tune_anchors` y `tune_centering` ven únicamente los pares de ajuste; el submuestreo por semilla no depende de las consultas. El campo `oracle` de `bootstrap_e09.py` se informa, pero ninguna decisión lo lee.
- **`fit_mask`:** en SciFact y NFCorpus ningún id de documento coincide con un id de consulta (no hace nada). En ArguAna quita los 1.298 documentos que son las propias consultas; las otras 108 consultas tienen un duplicado exacto con otro id, que también es consulta y también queda fuera. 0 textos de consulta llegan al ajuste.
- **Duplicados entre corpus (riesgo menor):** 2 documentos de NFCorpus (MED-4144, MED-4612) aparecen textualmente en el corpus externo SciFact y son relevantes para consultas de test de NFCorpus. Es texto de documento, sin etiquetas, y 2 de 5.183 pares de ajuste; no cambia ningún resultado publicado. En SciFact los 2 duplicados no son relevantes.
- **Caché de embeddings (riesgo, corregido):** la clave era modelo + dataset + prefijo, sin contenido; un archivo viejo se habría usado sin aviso. Ahora `embed()` rechaza un archivo cuya cantidad de filas no coincide con los textos y registra su SHA-256.
- **Estadística:** `holm` es correcto. `paired_bootstrap` informa p = 0.0 cuando ningún remuestreo cruza el cero; debe leerse como p < 1/10.000 (aparece en 296 entradas de los tres `bootstrap_e09*.json`; no cambia ninguna decisión a α = 0.05). Los intervalos cubren la variación entre consultas, no la del ajuste del mapa (se promedia sobre semillas).
- **Centrado:** la validación de `tune_centering` y la búsqueda usan el mismo criterio (consulta centrada contra corpus receptor sin centrar); es consistente.

**Reproducción desde caché vacía** de `retrieval_scifact_minilm_to_me5.json`: se recalcularon los 6 archivos de embeddings (MiniLM y multilingual-e5-small; corpus, consultas y corpus externo NFCorpus) en una carpeta vacía, con las mismas revisiones de los modelos. **Los 6 salen idénticos byte a byte** a los de la caché, y el JSON reproduce **cada valor** publicado (0 diferencias; el script actual agrega además las variantes centradas y automáticas). Resultado: `repro_retrieval_scifact_minilm_to_me5.json`.

**SHA-256 de los embeddings.** `beir_retrieval.py`, `bootstrap_e09.py` y los experimentos nuevos escriben `embedding_files`: por archivo, SHA-256, filas, dimensión y un digest de los textos de entrada. A los 13 JSON de E09 ya publicados se les agregó ese bloque con `scripts/attach_embedding_hashes.py`, que **solo escribe si una re-ejecución desde esos archivos reproduce cada número del JSON**. Se reprodujeron los 13; las únicas diferencias fueron de nombres en los archivos más viejos (el ajuste `scifact_corpus` hoy se llama `target_corpus`; textos descriptivos como `task` o `query_prefix`), que se compararon con renombre o se excluyeron explícitamente.

## Fase 2, punto 1: E08 con recuperación real (compresión del corpus)

`scripts/e08_retrieval.py` → `e08_retrieval.json` (requiere SEMQ, opcional y no comercial). Receptor: multilingual-e5-small. Se comprime **solo el corpus** guardado; las consultas quedan en FP32. Tres modos de consulta contra el mismo corpus comprimido: `direct` (consultas del receptor), `mapped_target` y `mapped_external` (consultas de MiniLM traducidas con `stiefel_auto`, ajustado con pares FP32 del corpus o del corpus externo; 5 semillas, promedio por consulta). Bootstrap pareado sobre consultas (10.000), Holm dentro de cada familia (vs FP32 / SEMQ vs uniforme) × métrica.

**Bytes reales.** Cada método escribe un contenedor real y se mide su largo: encabezado, ids, códigos y metadatos por vector. SEMQ: `Encoding.save`. Uniforme de referencia (**no es SEMQ**): un float32 de escala por fila + `bits` bits por coordenada; para cada nivel de SEMQ se usa la mayor cantidad de bits cuyo contenedor **no supere** al de SEMQ (queda 2 bytes por vector más chico). FP32: 1.546 bytes por vector.

**Corrección previa:** `Codec.decode` devuelve las filas en el orden de `encoding.ids`, que SEMQ ordena (`'10'` antes que `'2'`). Con los ids reales de BEIR hay que reordenar; sin hacerlo, la "reconstrucción" mide coseno 0.82 (filas desalineadas) en vez de 0.996. `compression.semq_roundtrip` reordena y lo cubre un test. El E08 sintético (v0.2) usaba ids con ceros a la izquierda y no está afectado.

nDCG@10, SciFact / NFCorpus, consultas directas (los otros modos en el JSON):

| Método | Bytes/vector | Coseno | SciFact | NFCorpus |
|---|---:|---:|---:|---:|
| FP32 | 1546 | 1.000 | 0.681 | 0.311 |
| SEMQ bins=2 | 112 | 0.956 | 0.594 | 0.274 |
| Uniforme 2 bits | 110 | 0.943 | 0.568 | 0.253 |
| SEMQ bins=4 | 160 | 0.988 | 0.651 | 0.303 |
| Uniforme 3 bits | 158 | 0.985 | 0.649 | 0.299 |
| SEMQ bins=8 | 208 | 0.996 | 0.671 | 0.311 |
| Uniforme 4 bits | 206 | 0.996 | 0.672 | 0.310 |
| SEMQ bins=16 | 256 | 0.999 | 0.680 | 0.311 |
| Uniforme 5 bits | 254 | 0.999 | 0.681 | 0.311 |
| Control: FP32 con filas mezcladas | 1546 | 0.82 | 0.000 | 0.010 |

Pérdidas significativas frente a FP32 (nDCG@10, Holm < 0.05; 6 condiciones = 2 datasets × 3 modos):

| Nivel | SEMQ | Uniforme |
|---|---:|---:|
| ~110 B (2 bits) | 6/6 (−0.02 a −0.09) | 6/6 (−0.02 a −0.11) |
| ~158 B (3 bits) | 3/6 (−0.008 a −0.030) | 6/6 (−0.008 a −0.043) |
| ~206 B (4 bits) | 1/6 (−0.011) | 0/6 |
| ~254 B (5 bits) | 0/6 | 0/6 |

**SEMQ − uniforme a igual tamaño:** significativo en 1 de 24 comparaciones (NFCorpus directo, 2 bits: +0.021 nDCG, +0.016 Recall@10). Sin corregir, el intervalo excluye el cero en 7 de 24 casos, siempre a favor de SEMQ y siempre a 2–3 bits (+0.009 a +0.031); a 4–5 bits las diferencias son de ±0.003.

Lectura:
- **Con ~4 bits por coordenada (7,4 veces menos que FP32) la búsqueda casi no cambia**, con consultas directas o traducidas: la uniforme no pierde con significancia en ninguna de las 6 condiciones y SEMQ en 1 (SciFact, consultas traducidas con ajuste en el corpus: −0.011). A 5 bits, ninguno pierde.
- **La ventaja de SEMQ sobre una cuantización uniforme bien hecha es chica y solo aparece en compresión agresiva.** En v0.2 (sintético) SEMQ parecía mucho mejor (coseno 0.991 contra 0.956), pero esa comparación usaba una uniforme con rango fijo [−1, 1], que desperdicia niveles en alta dimensión. Con escala por vector la brecha casi desaparece. Resultado negativo para la hipótesis "SEMQ comprime mejor".
- Traducir las consultas no vuelve más frágil a la compresión: las pérdidas en los modos mapeados son del mismo orden.
- El control con filas mezcladas cae a cero: la métrica depende de que cada vector corresponda a su documento.
- El tensor original no cambia (SHA-256 antes y después en el JSON; test dedicado).
- Límites: un solo receptor (me5, 384 dim), una sola familia de codec SEMQ (`quant`), una sola uniforme (escala por vector, sin rotación aleatoria ni cuantización de producto); el mapa se ajusta en FP32 aunque el corpus esté comprimido; ~300 consultas por dataset.

## Fase 2, punto 2: auditoría contra impacto (pregunta 1)

`scripts/audit_impact.py` → `audit_impact.json` (requiere SEMQ). Corpus de multilingual-e5-small en SciFact (5.183 documentos) y NFCorpus (3.633), consultas de test directas. Para cada perturbación del corpus se cruza, **por documento**:
- **Detectado por SEMQ:** `Codec.quant(bins=8)` y `Floor.measure(per_row=True)` con 5 reconstrucciones nulas simuladas (ruido 1e-5), como en E06; marcado = filas de `Verdict.rows` (hamming por encima de `floor.max_hamming`).
- **Detectado por la auditoría de referencia:** códigos uniformes de 4 bits en [−1, 1] (`audit.codes`; **no es SEMQ**).
- **Afecta el ranking:** si se reemplaza **solo ese documento** por su versión perturbada, cambia el conjunto top-10 de al menos una consulta. Es un efecto aislado, atribuible a un documento; el efecto conjunto de toda la perturbación se mide aparte con nDCG@10 por consulta (bootstrap pareado, Holm).

Conteos de documentos (definición por conjunto top-10). D = detectado, A = afecta.

| Dataset | Perturbación | Afectan | SEMQ: D y A / D y no A / no D y A | Referencia: D y A / D y no A / no D y A | Δ nDCG@10 conjunto [IC 95%] |
|---|---|---:|---|---|---|
| SciFact | identidad (control) | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| SciFact | SEMQ bins=4 | 1240 | 1240 / 3943 / 0 | 167 / 564 / **1073** | **−0.030** [−0.048, −0.013] |
| SciFact | uniforme 3 bits | 1487 | 1487 / 3696 / 0 | 209 / 506 / **1278** | **−0.032** [−0.052, −0.013] |
| SciFact | SEMQ bins=8 | 664 | 0 / 0 / **664** | 85 / 646 / 579 | −0.010 [−0.021, +0.000] |
| SciFact | uniforme 4 bits | 811 | 810 / 4369 / 1 | 93 / 466 / 718 | −0.009 [−0.021, +0.003] |
| SciFact | ruido 1e-3 | 189 | 189 / 4994 / 0 | 144 / 3696 / 45 | −0.002 [−0.007, +0.001] |
| SciFact | ruido 1e-2 | 1600 | 1600 / 3583 / 0 | 1600 / 3583 / 0 | −0.015 [−0.034, +0.003] |
| SciFact | ruido 3e-2 | 1887 | 1887 / 3296 / 0 | 1887 / 3296 / 0 | **−0.284** [−0.327, −0.241] |
| NFCorpus | identidad (control) | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| NFCorpus | SEMQ bins=4 | 1252 | 1252 / 2381 / 0 | 185 / 427 / **1067** | −0.008 [−0.015, −0.002] |
| NFCorpus | uniforme 3 bits | 1494 | 1494 / 2139 / 0 | 236 / 365 / **1258** | **−0.012** [−0.019, −0.004] |
| NFCorpus | SEMQ bins=8 | 717 | 0 / 0 / **717** | 129 / 483 / 588 | 0.000 [−0.004, +0.005] |
| NFCorpus | uniforme 4 bits | 859 | 859 / 2774 / 0 | 111 / 349 / 748 | −0.001 [−0.006, +0.003] |
| NFCorpus | ruido 1e-3 | 171 | 171 / 3462 / 0 | 134 / 2585 / 37 | +0.001 [−0.002, +0.003] |
| NFCorpus | ruido 1e-2 | 1602 | 1602 / 2031 / 0 | 1602 / 2031 / 0 | **−0.022** [−0.032, −0.013] |
| NFCorpus | ruido 3e-2 | 1803 | 1803 / 1830 / 0 | 1803 / 1830 / 0 | **−0.129** [−0.149, −0.109] |

En negrita, Δ con Holm < 0.05 (16 perturbaciones por métrica). La definición por orden del top-10 (más estricta: cuenta también reordenamientos dentro del top-10) y el Δ de Recall@10 están en el JSON; con la definición por orden, el punto ciego de SEMQ bins=8 sube a 1.364 / 1.384 documentos.

Lectura:
- **SEMQ con Floor es muy sensible: marca casi todo.** Con ruido de 1e-3 o más, o con compresión por otro codec, marca todos o casi todos los documentos (5.179 a 5.183 de 5.183; 3.633 de 3.633), y entre el 50% y el 96% de lo marcado no cambia ningún top-10. Detecta cambios en el vector, no cambios en la búsqueda.
- **Punto ciego de SEMQ (resultado negativo):** si el corpus fue comprimido con el **mismo codec** que se usa para auditar (bins=8), SEMQ no marca **ningún** documento (dentro del Floor), aunque 664 (SciFact) y 717 (NFCorpus) cambian un top-10 por sí solos. Recodificar la salida de `decode` da los mismos códigos: la auditoría no puede ver la pérdida que su propio codec introduce. Con otro codec (bins=4) sí la ve.
- **La auditoría de referencia (4 bits, rango fijo) es demasiado gruesa:** con compresión deja sin detectar entre el 82% y el 89% de los documentos que afectan el ranking. Con ruido de 1e-2 o más marca todo, igual que SEMQ.
- **"Afecta un top-10" no equivale a "empeora la métrica".** A 4 bits, 811–859 documentos cambian algún top-10 por sí solos, pero el nDCG@10 conjunto no baja de forma significativa: casi siempre son intercambios entre documentos no relevantes. Con ruido de 1e-2, más de 1.600 documentos cambian algún top-10 en cada dataset, y el nDCG baja con significancia solo en NFCorpus.
- **Respuesta a la pregunta 1:** la auditoría simbólica sirve para localizar por documento que algo cambió (la identidad da 0 marcados y 0 afectados, como debe ser), pero no dice qué cambios importan para la recuperación: marca de más con perturbaciones chicas y no ve la pérdida de su propio codec. La auditoría de referencia marca de menos. Para saber el impacto hay que medir sobre la tarea.
- Límites: el impacto es aislado por documento (el efecto conjunto puede diferir); solo consultas directas del receptor; un codec SEMQ (`quant`, bins=8) para auditar; Floor calibrado con nulos **simulados** (ruido 1e-5, no re-embeddings reales en otro hardware); un modelo y dos datasets.

# Primera ejecución real de PMTP (`--upstream`)

`pmtp_upstream_seed42.json` es salida real de `latentbridge --upstream --seed 42 --output results/pmtp_upstream_seed42.json`, ejecutado en un entorno virtual aislado con `PYTHONPATH` apuntando al clon de POLYDIM_EinSof en el commit `0892934f0e36936d3f9ef4af8cd00c210604abb0` (licencia MIT, árbol limpio, sin binarios nativos en `pmtp/`). La procedencia completa (commit, versiones, hash del resultado) está en `pmtp_upstream_seed42.provenance.json`. Antes de ejecutar se revisó el código (ver `docs/pmtp_review.md`) y el adaptador detiene el hilo de vigilancia del bus al terminar.

| Medida | Valor |
|---|---:|
| Huella SHA-256 idéntica tras publicar y leer | sí |
| Error absoluto máximo | 0.0 |
| Coseno | 1.0 |
| Filas SEMQ cambiadas (vector transportado) | 0 de 1 |
| Controles SEMQ (idéntico / ruido 1e-6 / fila incorrecta / aleatorio) | 0 / 0 / 256 / 256 de 256 |

Alcance: un vector unitario de 64 dimensiones publicado y leído con `PmtpShmBus` **dentro de un mismo proceso**. Prueba que el contenedor de PMTP devuelve los datos sin alterarlos. No mide comunicación entre procesos, transporte sin copia, latencia ni alineación entre modelos.
