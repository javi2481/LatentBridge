# Roadmap

1. Validar el entorno del usuario, fijar revisiones de upstream y ejecutar `--upstream` realmente.
2. Calibrar detección de cambios SEMQ y medir falsos positivos/negativos contra etiquetas experimentales.
3. Repetir con embeddings reales; documentar métricas y baselines, con resultados negativos incluidos.
4. Comparar compresión/reconstrucción (si la API de SEMQ lo permite), empaquetado real y defecto geométrico; no equiparar un código de auditoría con un tensor recuperable.
5. Medir IPC multiproceso y posteriormente latencia end-to-end.
6. Con autorización y asesoría de Ariel, evaluar inyección de estados ocultos de LLM pequeños, con controles causales.
7. Preparar un informe reproducible y solicitar revisión de Ariel. No modificar sus repositorios sin su permiso.
