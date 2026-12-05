# Protocolo de investigación

## Hipótesis
H1: una codificación discreta tolera parte de las pequeñas variaciones numéricas, pero puede ocultar cambios. H2: una transformación ortogonal ajustada sobre pares conocidos puede recuperar una rotación en muestras no usadas durante el ajuste. H3: cuantizar puede romper la ortonormalidad; una proyección polar la restaura sin garantizar la representación original.

## Experimentos incluidos
E01: transporte local con SharedMemory, comparación exacta y un tiempo de ida y vuelta que incluye asignación y limpieza. No representa un benchmark IPC entre agentes separados ni mide inferencia.
E02: auditoría con identidad, ruido pequeño, fila incorrecta y vector aleatorio. Comparar hash, error absoluto, coseno y cambio de códigos. El código uniforme no reproduce SEMQ.
E03: Procrustes sobre rotación artificial, ajuste en matrices independientes de las filas de evaluación. Medir Recall@1/5 y defecto geométrico.
E04: cuantizar un marco a cuatro bits y retraerlo por SVD. Medir defecto y coseno. Los códigos se almacenan en uint8, el tamaño de 4 bits empaquetado es solo teórico.
E05: veinte ciclos de rotación, cuantización y retorno. Un operador repetido puede alcanzar un punto fijo; no presumir degradación creciente.
E06 (opcional): ejecutar PMTP en el tensor original y SEMQ en copias normalizadas. Comparar con controles. No se ejecutó en este entorno.

## Próximas pruebas
- Repetir varias semillas, diferentes dimensiones, perturbaciones, magnitudes y fronteras de cuantización. Calibrar un floor SEMQ con rebuilds sin cambios y separar conjunto de evaluación.
- Usar embeddings reales y un dataset con relevancia etiquetada (SciFact/BEIR); comparar recall y nDCG con FP32 y cuantización de referencia. Mantener consultas y corpus alineados y evitar ajustar sobre test.
- Medir latencia con repeticiones, warmup, p50/p95, hardware y costos por etapa; comparar bytes reales incluyendo metadatos. No extrapolar a inferencia completa.
- Evaluar modelos reales solo después: controles de ningún mensaje, mensaje correcto, mensaje equivocado, aleatorio y texto con el mismo conocimiento. Receptor sin acceso a la información original. Registrar modelo, capas y revisiones. No afirmar causalidad sin controles.

## Reproducibilidad
Registrar seed, entorno, revisiones de dependencias y configuración; comparar resultados por tolerancia, no exigir idénticos tiempos. Publicar resultados negativos. No considerar el experimento sintético una prueba de equivalencia semántica, una validación de POLYDIM ni una mejora frente a SEMQ.
