# Roadmap

1. Validar el entorno del usuario, fijar revisiones de upstream y ejecutar `--upstream` realmente.
2. ~~Calibrar detección de cambios SEMQ~~ Hecho en v0.2 con nulos simulados. Pendiente: nulos reales y tasa de falsas alarmas con más reconstrucciones.
3. ~~Repetir E07 con embeddings reales y medir recall/nDCG en BEIR~~ Hecho en v0.3 (E07 con oraciones, E09 en SciFact y NFCorpus, par independiente, bootstrap). En v0.4: dirección inversa, segundo emisor, ArguAna, mapas centrados y elección automática del centrado. Pendiente: E08 con recuperación real y más emisores anisotrópicos.
4. ~~Comparar compresión/reconstrucción~~ Hecho en v0.2 (`Codec.decode`). Pendiente: impacto en recuperación real y defecto geométrico de marcos reconstruidos con SEMQ.
5. Medir IPC multiproceso y posteriormente latencia end-to-end.
6. Con autorización y asesoría de Ariel, evaluar inyección de estados ocultos de LLM pequeños, con controles causales.
7. Preparar un informe reproducible y solicitar revisión de Ariel. No modificar sus repositorios sin su permiso.
