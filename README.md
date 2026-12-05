# LatentBridge Lab

**Laboratorio independiente de auditoría, geometría y comunicación latente.**

Proyecto de investigación aplicada inspirado en [POLYDIM / EinsofOS](https://github.com/AGT1973/POLYDIM_EinSof) (Ariel H. García Traba) y [SEMQ](https://github.com/The-SEMQ-Group/semq). No es un proyecto oficial de ninguno de los dos equipos ni implica su aval.

## Pregunta de investigación

¿Una auditoría simbólica complementa la verificación geométrica y numérica de tensores transportados por PMTP? ¿Qué cambios detecta, cuáles ignora y cuáles afectan una tarea de recuperación?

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

El tensor original nunca se modifica para auditarlo. La compresión es un experimento separado.

## Estado del proyecto

| Componente | Estado |
|---|---|
| Transporte de referencia por memoria compartida (mismo proceso, dos handles) | Ejecutado |
| Auditoría SHA-256, coseno, diferencia y códigos uniformes | Ejecutado |
| Procrustes sobre datos sintéticos, evaluación fuera del conjunto de ajuste | Ejecutado |
| Cuantización uniforme y retracción polar de un marco | Ejecutado |
| Adaptadores para API real de PMTP y SEMQ | Implementados según documentación pública; no ejecutados |
| Embeddings reales / estados ocultos de LLM / comunicación multiagente | Pendiente |

**La cuantización de referencia no es SEMQ, y la memoria compartida de referencia no es PMTP.** No se simula una integración exitosa. El modo `--upstream` falla explícitamente si las dependencias no están disponibles.

## Instalación y ejecución (CPU, sin API ni GPU)

Python 3.11 o superior. Desde el directorio raíz:

```bash
python -m venv .venv
source .venv/bin/activate # Linux/macOS; Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
python -m pytest -q
latentbridge --seed 42 --dim 64 --rows 256 --output results/local.json
```

El comando ejecuta experimentos con vectores artificiales, no modelos de lenguaje. Los datos se generan localmente y no se utilizan credenciales. Se incluye el resultado obtenido en `results/reference_seed42.json`.

## Integración real (opcional, pendiente de validación)

Para investigación no comercial y respetando las licencias de terceros:

```bash
python -m pip install -e '.[test,semq]'
git clone https://github.com/AGT1973/POLYDIM_EinSof.git ../POLYDIM_EinSof
# Revisar primero su README, dependencias, código y licencia; no ejecutar scripts desconocidos.
# Instalar las dependencias que indique la revisión del upstream (incluido torch si corresponde).
PYTHONPATH=../POLYDIM_EinSof latentbridge --upstream --output results/upstream.json
```

Registrar los commits upstream y versiones de dependencias antes de comparar. En Windows configurar `PYTHONPATH` mediante PowerShell. El adaptador llama a `PmtpShmBus.publish_tensor/read_tensor/cleanup` y a `Codec.quant/encode` + `diff().as_dict()`. La compatibilidad con la instalación concreta todavía requiere pruebas. No se incluye código de terceros ni se redistribuye SEMQ.

## Primer resultado

Con seed 42, 256 vectores y 64 dimensiones, el marco ortonormal original tiene defecto Frobenius ~7.73e-16; cuantizado uniformemente a 4 bits, ~0.614; tras retracción polar, ~3.55e-15. El coseno medio de las columnas reconstruidas respecto del original es ~0.9624. Esto ilustra que corregir la geometría no implica recuperar el contenido original. El experimento es sintético y no evalúa la implementación de Stiefel de Ariel.

El control con filas permutadas recuperó 0% de las identidades correctas a top-1; el alineamiento de una rotación artificial conocida recuperó 100%. La tarea es deliberadamente sencilla: no demuestra conservación semántica de lenguaje.

## Documentación

- [Arquitectura](docs/architecture.md)
- [Fundamentos matemáticos en lenguaje sencillo](docs/mathematics.md)
- [Protocolo experimental y limitaciones](docs/methodology.md)
- [Resultados de referencia](results/README.md)
- [Fuentes y licencias](docs/references.md)
- [Hoja de ruta](docs/roadmap.md)
- [Reglas para agentes colaboradores](AGENTS.md)

## Licencia

MIT para el código original de este laboratorio; SEMQ tiene su propia licencia PolyForm Noncommercial 1.0.0. La integración opcional no concede ningún permiso adicional sobre SEMQ. Antes de uso comercial, revisar las condiciones y obtener las autorizaciones correspondientes.
