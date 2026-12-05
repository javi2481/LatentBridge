# LatentBridge Lab

**Laboratorio independiente de auditoría, geometría y comunicación latente.**

Proyecto de investigación aplicada inspirado en [POLYDIM / EinsofOS](https://github.com/AGT1973/POLYDIM_EinSof) (Ariel H. García Traba) y [SEMQ](https://github.com/The-SEMQ-Group/semq). No es un proyecto oficial de ninguno de los dos equipos ni implica su aval.

## Pregunta de investigación

1. ¿Una auditoría simbólica complementa la verificación geométrica y numérica de tensores transportados por PMTP? ¿Qué cambios detecta, cuáles ignora y cuáles afectan una tarea de recuperación?
2. (Desde v0.2) ¿Un mapeo ortonormal (restricción de Stiefel, la que usa POLYDIM) alcanza para traducir entre los espacios de dos modelos distintos, comparado con un mapeo lineal sin restricción y con Relative Representations?
3. (Desde v0.3) ¿Esa traducción sirve en una tarea de recuperación real con relevancia etiquetada (BEIR), frente a usar el modelo receptor directamente (techo) o el emisor solo?

```mermaid
flowchart TD
 A[Tensor original] --> B[Transporte: referencia SHM o PMTP]
 B --> C[Tensor recibido]
 A --> D[Copia normalizada FP32]
 C --> E[Copia normalizada FP32]
 D --> F[Auditoría simbólica: referencia o SEMQ]
 E --> F
 A --> G[Comparación numérica y geométrica]
 C --> G
 F --> H[Informe experimental]
 G --> H
```

El tensor original nunca se modifica para auditarlo. La compresión (reconstrucción aproximada con `Codec.decode` de SEMQ) es un experimento separado.

## Estado del proyecto

| Componente | Estado |
|---|---|
| Transporte de referencia por memoria compartida (mismo proceso, dos handles) | Ejecutado |
| Auditoría SHA-256, coseno, diferencia y códigos uniformes | Ejecutado |
| Procrustes sobre datos sintéticos, evaluación fuera del conjunto de ajuste | Ejecutado |
| Cuantización uniforme y retracción polar de un marco | Ejecutado |
| Adaptador SEMQ (`semq_audit`) contra el SDK real 1.1.0 | **Ejecutado** |
| Controles SEMQ con `Floor` calibrado desde reconstrucciones nulas simuladas (E06) | **Ejecutado** |
| Compresión con `Codec.decode` de SEMQ frente a cuantización uniforme (E08) | **Ejecutado** |
| Repetición con 10 semillas, media y desvío | **Ejecutado** |
| Alineación entre dos espacios: Stiefel vs lineal vs relativa, datos sintéticos (E07) | **Ejecutado** |
| Adaptador PMTP | Implementado según documentación pública; **no ejecutado** |
| E07 con embeddings reales: GloVe Wikipedia vs GloVe Twitter (vectores de palabras) | **Ejecutado** |
| Reproducción independiente de E07 GloVe (otra máquina) | **Ejecutado**, coincide exactamente |
| Ajuste de hiperparámetros de los baselines solo con validación interna (`--tune`) | **Ejecutado** |
| E07 con embeddings de oraciones sobre SciFact: MiniLM vs bge-small, mpnet y multilingual-e5-small | **Ejecutado** |
| Chequeo de independencia entre modelos (coordenadas compartidas) | **Ejecutado** |
| E09: recuperación entre modelos en BEIR SciFact y NFCorpus (nDCG@10, Recall@10) | **Ejecutado** |
| E09: intervalos de confianza por consulta (bootstrap pareado, Holm) | **Ejecutado** |
| E09 fase 1: dirección inversa, segundo emisor, ArguAna (24 condiciones) | **Ejecutado** (v0.4) |
| Mapas centrados y elección automática del centrado sin consultas ni etiquetas | **Ejecutado** (v0.4) |
| E08 con recuperación real: SEMQ vs uniforme a igual cantidad de bytes reales, SciFact y NFCorpus | **Ejecutado** (fase 2) |
| Auditoría contra impacto en recuperación (pregunta 1): SEMQ Floor y referencia vs cambios del top-10 | **Ejecutado** (fase 2) |
| Estados ocultos de LLM / comunicación multiagente | Pendiente |

### Mapa de lo hecho

Cada pregunta, los experimentos que la abordan y lo que se encontró. En verde, lo ejecutado; en amarillo con borde punteado, lo pendiente; en azul, los hallazgos principales.

```mermaid
flowchart LR
 Q1["Pregunta 1<br/>¿La auditoría detecta<br/>lo que importa?"]
 Q2["Pregunta 2<br/>¿Se puede traducir<br/>entre modelos?"]
 Q3["Pregunta 3<br/>¿La traducción sirve<br/>para buscar?"]

 Q1 --> E06["E06: SEMQ Floor<br/>(sintético, v0.2)"]:::done
 Q1 --> AI["Auditoría vs impacto<br/>(BEIR, v0.5)"]:::done
 Q1 --> PM["Transporte PMTP real"]:::pending
 Q2 --> E07a["E07 sintético (v0.2)"]:::done
 Q2 --> E07b["E07 GloVe y oraciones<br/>(v0.2–v0.3)"]:::done
 Q3 --> E09a["E09: SciFact y NFCorpus<br/>(v0.3)"]:::done
 Q3 --> E09b["E09 robustez: ArguAna,<br/>dirección inversa, centrado (v0.4)"]:::done
 C["Compresión"] --> E08a["E08 sintético (v0.2)"]:::done
 C --> E08b["E08 en BEIR (v0.5)"]:::done

 AI --> R1["Marca de más y no ve<br/>la pérdida de su propio codec"]:::finding
 E07b --> R2["Ortonormal ≥ lineal<br/>si se centra antes"]:::finding
 E09b --> R2
 E09b --> R3["Traducir nunca supera<br/>al emisor solo"]:::finding
 E08b --> R4["A 4 bits la búsqueda casi no cambia;<br/>SEMQ ≈ uniforme"]:::finding

 classDef done fill:#d4edda,stroke:#2e7d32,color:#1b1b1b
 classDef pending fill:#fff3cd,stroke:#b26a00,stroke-dasharray:5 5,color:#1b1b1b
 classDef finding fill:#e3f2fd,stroke:#1565c0,color:#1b1b1b
```

### Versiones

```mermaid
flowchart LR
 v01["v0.1<br/>Transporte de referencia,<br/>auditoría SHA-256 y coseno"]:::done
 v02["v0.2<br/>SEMQ Floor, compresión,<br/>E07 sintético y GloVe"]:::done
 v03["v0.3<br/>Embeddings de oraciones,<br/>E09 en BEIR, bootstrap"]:::done
 v04["v0.4<br/>Robustez de E09,<br/>centrado automático"]:::done
 v05["v0.5<br/>E08 en BEIR,<br/>auditoría vs impacto"]:::done
 nx["Próximo<br/>PMTP real"]:::pending
 v01 --> v02 --> v03 --> v04 --> v05 --> nx

 classDef done fill:#d4edda,stroke:#2e7d32,color:#1b1b1b
 classDef pending fill:#fff3cd,stroke:#b26a00,stroke-dasharray:5 5,color:#1b1b1b
```

**La cuantización de referencia no es SEMQ, y la memoria compartida de referencia no es PMTP.** No se simula una integración exitosa. El modo `--upstream` falla explícitamente si las dependencias no están disponibles.

## Instalación y ejecución (CPU, sin API ni GPU)

Python 3.11 o superior. Desde el directorio raíz:

```bash
python -m venv .venv
source .venv/bin/activate # Linux/macOS; Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
python -m pytest -q
latentbridge --seed 42 --dim 64 --rows 256 --output results/local.json
latentbridge --seeds 1 2 3 4 5 --output results/local_multiseed.json
latentbridge-crossmodel --seeds 0 1 2 --output results/local_crossmodel.json
```

Los comandos ejecutan experimentos con vectores artificiales, no modelos de lenguaje. Los datos se generan localmente y no se utilizan credenciales. Los resultados obtenidos están en `results/` (ver [results/README.md](results/README.md)).

## SEMQ (opcional, investigación no comercial)

```bash
python -m pip install -e '.[test,semq]'
python -m pytest -q                      # incluye tests/test_semq_optional.py
latentbridge --semq --output results/local_semq.json
latentbridge --seeds 1 2 3 4 5 --semq --output results/local_multiseed_semq.json
```

## Embeddings reales para E07 y recuperación (E09)

`latentbridge-crossmodel --emb-a a.npy --emb-b b.npy [--tune]` acepta embeddings de dos modelos con las filas emparejadas (mismo texto en la misma fila). Ver [docs/real_embeddings.md](docs/real_embeddings.md): GloVe (`scripts/glove_pairs.py`) y modelos de oraciones (`scripts/scifact_texts.py`, `scripts/make_embeddings.py`).

E09 requiere `sentence-transformers` y los datasets públicos de BEIR (SciFact, NFCorpus; descargados a `downloads/`, no versionados):

```bash
python -m pip install -e '.[test]' sentence-transformers
python scripts/beir_retrieval.py downloads/scifact/scifact --external downloads/nfcorpus/nfcorpus/corpus.jsonl \
  --model-a sentence-transformers/all-MiniLM-L6-v2 --model-b intfloat/multilingual-e5-small \
  --query-prefix-b "query: " --doc-prefix-b "passage: " --cache data/retrieval \
  --output results/retrieval_scifact_minilm_to_me5.json
python scripts/bootstrap_e09.py --output results/bootstrap_e09.json   # después de correr las 12 condiciones
```

## Integración PMTP (opcional, pendiente de validación)

Para investigación no comercial y respetando las licencias de terceros:

```bash
python -m pip install -e '.[test,semq]'
git clone https://github.com/AGT1973/POLYDIM_EinSof.git ../POLYDIM_EinSof
# Revisar primero su README, dependencias, código y licencia; no ejecutar scripts desconocidos.
# Instalar las dependencias que indique la revisión del upstream (incluido torch si corresponde).
PYTHONPATH=../POLYDIM_EinSof latentbridge --upstream --output results/upstream.json
```

Registrar los commits upstream y versiones de dependencias antes de comparar. En Windows configurar `PYTHONPATH` mediante PowerShell. El adaptador llama a `PmtpShmBus.publish_tensor/read_tensor/cleanup` y a `Codec.quant/encode` + `diff().as_dict()`. La parte SEMQ ya se ejecutó contra el SDK real; la parte PMTP todavía requiere pruebas. No se incluye código de terceros ni se redistribuye SEMQ.

## Primer resultado

Con seed 42, 256 vectores y 64 dimensiones, el marco ortonormal original tiene defecto Frobenius ~7.73e-16; cuantizado uniformemente a 4 bits, ~0.614; tras retracción polar, ~3.55e-15. El coseno medio de las columnas reconstruidas respecto del original es ~0.9624. Esto ilustra que corregir la geometría no implica recuperar el contenido original. El experimento es sintético y no evalúa la implementación de Stiefel de Ariel.

El control con filas permutadas recuperó 0% de las identidades correctas a top-1; el alineamiento de una rotación artificial conocida recuperó 100%. La tarea es deliberadamente sencilla: no demuestra conservación semántica de lenguaje.

## Resultados v0.2 (sintéticos, medidos)

**SEMQ con `Floor` (E06, 10 semillas, 256 × 64, `quant` bins=8, 5 reconstrucciones nulas simuladas con ruido 1e-5):** el estado idéntico y el ruido de 1e-6 quedaron dentro del floor en 10/10 semillas. Una fila reemplazada, filas desplazadas, ruido de 1e-3 o mayor y vectores aleatorios quedaron fuera en 10/10. Una reconstrucción nula adicional, no usada para calibrar, quedó dentro en 9/10: con pocas reconstrucciones nulas puede haber falsas alarmas, como advierte la documentación de SEMQ. Ante ruido de 1e-3, SEMQ marcó 203 ± 9 filas y la cuantización uniforme de referencia 82 ± 8: SEMQ es más sensible a cambios chicos.

**Compresión (E08):** con 32 bytes por vector (FP32 ocupa 256), `Codec.decode` de SEMQ reconstruyó con coseno medio 0.9912 ± 0.0003, contra 0.9562 ± 0.0004 de la cuantización uniforme de 4 bits del mismo tamaño. Con 24 bytes, SEMQ obtuvo 0.9806. La recuperación top-1 de identidades sintéticas fue 1.0 en todos los casos, así que esta tarea no discrimina. *Corrección en v0.5:* la uniforme de esta comparación usaba un rango fijo [−1, 1]. Con escala por vector y recuperación real (BEIR), la ventaja de SEMQ casi desaparece (ver "Resultados v0.5").

**Alineación entre espacios (E07, 5 semillas, 2000 pares, 64 → 48 dimensiones, mitad para ajustar y mitad para evaluar):**

| Distorsión de B | Stiefel | Lineal libre | Relativa | Control mezclado |
|---|---:|---:|---:|---:|
| 0.0 (rotación) | 1.000 | 1.000 | 1.000 | 0.000 |
| 0.5 | 0.999 | 0.999 | 0.949 | 0.001 |
| 0.75 | 0.919 | 0.928 | 0.670 | 0.001 |
| 1.0 | 0.709 ± 0.016 | 0.746 ± 0.022 | 0.455 ± 0.031 | 0.001 |

Recall@1 sobre 1000 pares de evaluación (azar = 0.001). El mapa de Stiefel conserva la ortonormalidad a precisión de máquina (defecto ~1e-14) en todos los niveles, pero eso no impide que su recuperación baje cuando los espacios dejan de diferir por una rotación: **conservar la geometría no equivale a conservar el contenido**. En este generador, la restricción ortonormal cuesta poco frente al mapeo libre. El generador es artificial; con modelos reales el resultado puede ser otro, y para eso existe el modo `--emb-a/--emb-b`.

**E07 con embeddings reales (5 semillas):** dos modelos de vectores de palabras entrenados por separado sobre corpus distintos, GloVe Wikipedia+Gigaword (100 dim) y GloVe Twitter (100 dim), con las 20.000 palabras más frecuentes compartidas. Ajuste con 10.000 pares y evaluación con los otros 10.000 (azar = 0.0001).

| Método | Recall@1 | Recall@10 |
|---|---:|---:|
| Stiefel (ortonormal) | **0.559 ± 0.002** | **0.787 ± 0.002** |
| Lineal libre (ridge) | 0.464 ± 0.002 | 0.721 ± 0.002 |
| Relative Representations (256 anclas) | 0.171 ± 0.009 | 0.372 ± 0.016 |
| Sin alinear | 0.000 | 0.001 |
| Control mezclado | 0.0001 | 0.002 |

Con datos reales, el mapa ortonormal supera al lineal libre en unos 10 puntos, al revés que en el generador sintético. Es coherente con la literatura de alineación de embeddings de palabras (Xing et al., 2015; Smith et al., 2017), donde la restricción ortogonal actúa como regularización. Límites: son vectores de palabras estáticos, no estados ocultos de LLM; ambos modelos usan el mismo algoritmo (GloVe); la tabla usa ridge fijo en 1e-3 y 256 anclas. Con ajuste de hiperparámetros sobre validación interna (`--tune`, sin tocar los pares de evaluación), el lineal sube a 0.491 y la relativa a 0.232; Stiefel sigue primero (ver [results/README.md](results/README.md)).

## Resultados v0.3 (embeddings reales, medidos)

Detalle completo, comandos y archivos en [results/README.md](results/README.md). Emisor: all-MiniLM-L6-v2 en todos los casos; 5 semillas.

**1. Muchos modelos "distintos" no son independientes.** bge-small-en-v1.5, gte-small y e5-small-v2 comparten coordenadas con MiniLM (correlación media de la misma coordenada 0.25–0.30; sin ningún mapeo recuperan 67–85% de los textos). multilingual-e5-small no (correlación 0.002, recuperación sin alinear 0.000): es el par independiente de referencia. Los resultados con pares que comparten coordenadas son optimistas.

**2. Identificar el mismo texto (E07) está saturado** con abstracts de SciFact: Stiefel 0.97–0.998 de recall@1, lineal ajustado 0.945–0.995. No discrimina.

**3. Recuperación real (E09), par independiente MiniLM → multilingual-e5-small, nDCG@10:**

| | SciFact | NFCorpus |
|---|---:|---:|
| Techo: consultas con el receptor | 0.681 | 0.311 |
| Solo el emisor (MiniLM) | 0.648 | 0.319 |
| Sin alinear | 0.002 | 0.008 |
| Stiefel (ajuste en el corpus / externo) | **0.510 / 0.353** | **0.231 / 0.161** |
| Lineal ajustado (ajuste en el corpus / externo) | 0.499 / 0.327 | 0.207 / 0.140 |

Los mapas se ajustan con documentos (del corpus buscado o de otro corpus), nunca con consultas ni relevancia.

**4. Con intervalos de confianza** (bootstrap pareado sobre consultas, 12 condiciones = 2 datasets × 3 pares × 2 ajustes, Holm):
- Stiefel supera al lineal ajustado con significancia en **8 de 12** condiciones (+2 a +7 puntos); el lineal no lo supera con significancia en ninguna.
- Traducir queda significativamente **por debajo de usar el emisor solo** en 12 de 12 (Stiefel) y 11 de 12 (lineal).
- Con el par independiente, el mejor mapeo recupera ~75% del techo con ajuste en el corpus y ~52% con un corpus externo.

**Qué significa para la hipótesis de POLYDIM.** La restricción ortonormal es un buen sesgo para traducir entre espacios de modelos distintos: iguala o mejora al mapeo libre, siempre que los espacios se centren antes (una rotación pura no alcanza con emisores anisotrópicos). Pero traducir pierde calidad de forma clara, más aún entre modelos realmente independientes o con un mapa ajustado en otro dominio, y nunca superó a que el emisor trabaje en su propio espacio. Límites: embeddings de oraciones (no estados ocultos de LLM), un solo emisor, un solo par independiente, dos datasets de ~300 consultas. No es una validación de POLYDIM ni de PMTP, que sigue sin ejecutarse.

## Resultados v0.4 (robustez de E09, medidos)

Detalle en [results/README.md](results/README.md) (secciones "Fase 1" y "Elección automática del centrado"). 24 condiciones: MiniLM ↔ multilingual-e5-small y mpnet ↔ multilingual-e5-small, en SciFact, NFCorpus y ArguAna, con ajuste en el corpus o externo; bootstrap pareado y Holm.

Con 4 pares en ambas direcciones y un tercer dataset (ArguAna), la rotación pura **colapsa cuando el emisor es anisotrópico** (multilingual-e5-small, coseno medio 0.82): Stiefel queda por debajo del lineal en 12 de 12 condiciones con ese emisor. Centrar antes de rotar (traslación + rotación) lo corrige, y el mapa ortonormal centrado supera al lineal centrado en 17 de 24 condiciones sin perder en ninguna. Traducir sigue sin superar al emisor solo con significancia en ninguna condición. La decisión de centrar se puede tomar sin consultas ni etiquetas (validación interna con documentos): para Stiefel coincide con la mejor opción en 98% de los casos, y el mapa ortonormal resultante supera al lineal en 17 de 24 condiciones sin perder en ninguna.

**Qué significa (v0.4).** La restricción ortonormal funciona como receta si se le agrega una traslación cuando el emisor es anisotrópico, y esa decisión puede tomarse automáticamente sin consultas ni etiquetas. Lo que no cambia: traducir no supera al emisor trabajando en su propio espacio. Límites: 3 modelos, un único emisor anisotrópico, embeddings de oraciones (no estados ocultos de LLM).

## Resultados v0.5 (fase 2, medidos)

Detalle, tablas y comandos en [results/README.md](results/README.md) (secciones "Fase 2"). Receptor multilingual-e5-small, BEIR SciFact y NFCorpus, bootstrap pareado sobre consultas y Holm.

**0. Auditoría previa de E09.** Una revisión independiente no encontró fugas de consultas ni de etiquetas hacia el ajuste. Recalcular los embeddings desde una caché vacía dio archivos idénticos byte a byte y reprodujo cada valor publicado. Los JSON de E09 registran ahora el SHA-256 de cada archivo de embeddings que leen.

**1. Compresión del corpus con recuperación real (E08).** Cada método se compara a igual cantidad de bytes reales escritos en disco:
- Con ~4 bits por coordenada (~206 bytes por vector, 7,4 veces menos que FP32), la búsqueda casi no cambia. La cuantización uniforme no pierde con significancia en ninguna de 6 condiciones. SEMQ pierde en una (−0.011 nDCG@10). A 5 bits, ninguno de los dos pierde.
- SEMQ supera a la uniforme a igual tamaño en solo 1 de 24 comparaciones, y solo con compresión agresiva (2 bits).
- La ventaja grande de SEMQ que se vio en v0.2 venía de una uniforme con rango fijo [−1, 1]. Con una escala por vector, la brecha casi desaparece. Es un resultado negativo para la hipótesis "SEMQ comprime mejor".

**2. Auditoría contra impacto en la búsqueda (pregunta 1).** Para cada documento se cruza si la auditoría lo marca con si su cambio altera algún top-10:
- SEMQ con `Floor` marca casi todo. Con ruido de 1e-3 o más, o con otro codec, entre el 50% y el 96% de lo que marca no cambia ningún top-10.
- **Punto ciego:** si el corpus se comprimió con el mismo codec que audita (bins=8), SEMQ no marca ningún documento, aunque 664 (SciFact) y 717 (NFCorpus) cambian un top-10 por sí solos.
- La auditoría de referencia (4 bits, rango fijo; no es SEMQ) deja sin detectar entre el 82% y el 89% de los documentos que afectan el ranking cuando hay compresión.
- Que un documento cambie un top-10 no implica que empeore la métrica. A 4 bits, unos 800 documentos cambian algún top-10, pero el nDCG@10 conjunto no baja con significancia.

**Qué significa (v0.5).** La auditoría simbólica sirve para saber, documento por documento, que algo cambió. No sirve para saber qué cambios importan para la búsqueda: marca de más ante cambios chicos y no ve la pérdida de su propio codec. Para conocer el impacto hay que medir sobre la tarea. En compresión, una cuantización uniforme bien escalada rinde casi igual que SEMQ. Límites: un receptor, dos datasets de ~300 consultas, un codec SEMQ (`quant`), `Floor` calibrado con nulos simulados. Todo el transporte sigue siendo el de referencia por memoria compartida: **PMTP sigue sin ejecutarse**.

## Documentación

- [Arquitectura](docs/architecture.md)
- [Fundamentos matemáticos en lenguaje sencillo](docs/mathematics.md)
- [Protocolo experimental y limitaciones](docs/methodology.md)
- [Resultados de referencia](results/README.md)
- [Fuentes y licencias](docs/references.md)
- [Embeddings reales para E07](docs/real_embeddings.md)
- [Reproducciones independientes](docs/reproductions.md)
- [Cambios por versión](CHANGELOG.md)
- [Hoja de ruta](docs/roadmap.md)
- [Revisión del upstream PMTP antes de ejecutar](docs/pmtp_review.md)
- [Reglas para agentes colaboradores](AGENTS.md)

## Licencia

MIT para el código original de este laboratorio; SEMQ tiene su propia licencia PolyForm Noncommercial 1.0.0. La integración opcional no concede ningún permiso adicional sobre SEMQ. Antes de uso comercial, revisar las condiciones y obtener las autorizaciones correspondientes.
