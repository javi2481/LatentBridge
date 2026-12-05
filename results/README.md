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
