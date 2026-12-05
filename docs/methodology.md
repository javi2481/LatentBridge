# Protocolo de investigación

## Hipótesis
H1: una codificación discreta tolera parte de las pequeñas variaciones numéricas, pero puede ocultar cambios. H2: una transformación ortogonal ajustada sobre pares conocidos puede recuperar una rotación en muestras no usadas durante el ajuste. H3: cuantizar puede romper la ortonormalidad; una proyección polar la restaura sin garantizar la representación original.

## Experimentos incluidos
E01: transporte local con SharedMemory, comparación exacta y un tiempo de ida y vuelta que incluye asignación y limpieza. No representa un benchmark IPC entre agentes separados ni mide inferencia.
E02: auditoría con identidad, ruido pequeño, fila incorrecta y vector aleatorio. Comparar hash, error absoluto, coseno y cambio de códigos. El código uniforme no reproduce SEMQ.
E03: Procrustes sobre rotación artificial, ajuste en matrices independientes de las filas de evaluación. Medir Recall@1/5 y defecto geométrico.
E04: cuantizar un marco a cuatro bits y retraerlo por SVD. Medir defecto y coseno. Los códigos se almacenan en uint8, el tamaño de 4 bits empaquetado es solo teórico.
E05: veinte ciclos de rotación, cuantización y retorno. Un operador repetido puede alcanzar un punto fijo; no presumir degradación creciente.
E06 (opcional, SEMQ ejecutado): calibrar un `Floor` de SEMQ con reconstrucciones nulas simuladas y evaluar identidad, ruido de varias escalas, fila reemplazada, filas desplazadas y vectores aleatorios. Se ejecutó con el SDK real (1.1.0). La parte PMTP (transporte real del tensor original) sigue sin ejecutarse.
E07: alinear dos espacios de dimensiones distintas con un mapa semi-ortogonal (Stiefel/Procrustes), con regresión lineal ridge sin restricción y con Relative Representations; control con pares mezclados. Ajuste y evaluación en mitades disjuntas. Generador sintético con un parámetro de distorsión (0 = rotación exacta, 1 = transformación no ortogonal, no lineal y con información propia de cada espacio); también acepta embeddings reales emparejados.
E09: recuperación entre modelos en BEIR SciFact. Consultas de test embebidas con A, mapeadas a B y buscadas en el corpus embebido con B; comparación con techo (B directo), piso (A sin alinear) y A solo. Mapas ajustados con documentos del corpus o de un corpus externo, nunca con consultas ni relevancia.
E08: reconstrucción aproximada con `Codec.decode` de SEMQ frente a cuantización uniforme, a igualdad de bytes por vector.

## Hipótesis nuevas (v0.2)
H4: si dos espacios difieren por algo más que una rotación, un mapa ortonormal pierde recuperación frente a uno lineal libre; la restricción conserva la geometría del emisor, no el contenido del receptor. H5: a igualdad de bytes, la reconstrucción de SEMQ conserva más similitud angular que una cuantización uniforme por coordenada.

## Estado de las hipótesis (v0.3)
H4 se cumplió en el generador sintético, pero **no** con embeddings reales: con GloVe y con modelos de oraciones el mapa ortonormal iguala o supera al lineal libre ajustado (E09: mejor con significancia en 8 de 12 condiciones, nunca peor con significancia). H6 (nueva): un mapa ajustado solo con documentos permite buscar con consultas de otro modelo, pero no supera al emisor trabajando en su propio espacio. Se cumplió en 12 de 12 condiciones para Stiefel. H7 (nueva): modelos de la misma familia pueden compartir coordenadas, lo que infla la alineación aparente. Se cumplió: bge-small, gte-small y e5-small-v2 comparten coordenadas con MiniLM; multilingual-e5-small no. H8 (fase 1): una rotación pura falla cuando el emisor es anisotrópico, porque su componente común se vuelve un sesgo por documento en el receptor; centrar antes de rotar lo corrige. Se cumplió: con multilingual-e5-small como emisor, Stiefel puro cae a 0.002–0.11 de nDCG@10 y el centrado recupera 0.15–0.54.

## Próximas pruebas
- Hecho en v0.2: 10 semillas y floor SEMQ calibrado con una reconstrucción nula separada para evaluar. Pendiente: reconstrucciones nulas reales (otro hardware, otro batch size), más dimensiones y más nulos.
- Hecho en v0.3: embeddings reales y BEIR (SciFact, NFCorpus) para alineación entre modelos (E09), con ajuste sin tocar test e intervalos por consulta. Pendiente: más pares independientes y la dirección inversa, un tercer dataset, y E08 (compresión SEMQ vs FP32 y cuantización de referencia) medido con nDCG en BEIR.
- Medir latencia con repeticiones, warmup, p50/p95, hardware y costos por etapa; comparar bytes reales incluyendo metadatos. No extrapolar a inferencia completa.
- Evaluar modelos reales solo después: controles de ningún mensaje, mensaje correcto, mensaje equivocado, aleatorio y texto con el mismo conocimiento. Receptor sin acceso a la información original. Registrar modelo, capas y revisiones. No afirmar causalidad sin controles.

## Reproducibilidad
Registrar seed, entorno, revisiones de dependencias y configuración; comparar resultados por tolerancia, no exigir idénticos tiempos. Publicar resultados negativos. No considerar el experimento sintético una prueba de equivalencia semántica, una validación de POLYDIM ni una mejora frente a SEMQ.
