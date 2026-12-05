# Arquitectura

La capa de transporte está separada de la auditoría. `transport.py` contiene dos backends: referencia local mediante SharedMemory y adaptador de PMTP. `audit.py` contiene hash de bytes con tipo y forma, métricas numéricas, cuantización uniforme de referencia y adaptador de SEMQ. `geometry.py` contiene Procrustes, ortonormalización polar y medición de defecto. `evaluation.py` mide recuperación por identidad; `experiment.py` compone el pipeline; `semq_lab.py` ejecuta los controles con `Floor` y la compresión con el SDK real de SEMQ (opcional); `crossmodel.py` contiene E07 (alineación entre espacios); `multiseed.py` repite y resume por semillas; `cli.py` expone `latentbridge` y `latentbridge-crossmodel`.

Las dependencias de terceros son opcionales y se importan al invocar cada adaptador. Ninguna función cambia silenciosamente de backend. El tensor original y su copia de auditoría se mantienen separados; la conversión a FP32 y normalización pueden eliminar información de magnitud, por eso se conserva un hash del original y se miden diferencias antes de normalizar.

No se diseñó un protocolo distribuido, cifrado ni autorización para producción. Los ejemplos emplean datos sintéticos locales. No registrar activaciones reales sensibles en artefactos públicos.
