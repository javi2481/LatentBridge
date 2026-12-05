# Roadmap

1. Validar el entorno del usuario, fijar revisiones de upstream y ejecutar `--upstream` realmente.
2. ~~Calibrar detección de cambios SEMQ~~ Hecho en v0.2 con nulos simulados. Pendiente: nulos reales y tasa de falsas alarmas con más reconstrucciones.
3. ~~Repetir E07 con embeddings reales y medir recall/nDCG en BEIR~~ Hecho en v0.3 (E07 con oraciones, E09 en SciFact y NFCorpus, par independiente, bootstrap). En v0.4: dirección inversa, segundo emisor, ArguAna, mapas centrados y elección automática del centrado. En v0.5: E08 con recuperación real. Pendiente: más emisores anisotrópicos.
4. ~~Comparar compresión/reconstrucción~~ Hecho en v0.2 (`Codec.decode`). ~~Impacto en recuperación real~~ Hecho en v0.5 (E08 en BEIR a igual cantidad de bytes reales; auditoría contra impacto en el top-10). Pendiente: defecto geométrico de marcos reconstruidos con SEMQ; auditar con un codec distinto del que comprimió (punto ciego medido en v0.5); calibrar `Floor` con nulos reales.
5. Medir IPC multiproceso y posteriormente latencia end-to-end.
6. Con autorización y asesoría de Ariel, evaluar inyección de estados ocultos de LLM pequeños, con controles causales.
7. Preparar un informe reproducible y solicitar revisión de Ariel. No modificar sus repositorios sin su permiso.
