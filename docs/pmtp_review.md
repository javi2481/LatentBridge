# Revisión del upstream PMTP (antes de ejecutar)

Revisión estática, solo lectura, del código de PMTP en el repositorio de Ariel H. García Traba. **No se instaló ni se ejecutó ningún archivo del upstream.** El objetivo es decidir si `latentbridge --upstream` puede correrse con seguridad y qué mediría realmente.

## Revisión fijada

| Campo | Valor |
|---|---|
| Repositorio | https://github.com/AGT1973/POLYDIM_EinSof |
| Commit revisado (HEAD) | `0892934f0e36936d3f9ef4af8cd00c210604abb0` (2026-12-05) |
| Último commit que toca `pmtp/pmtp_shm_bus.py` | `f791227d2ae026d9b56f041e700f0780bf1b2d24` |
| Archivo usado por el adaptador | `pmtp/pmtp_shm_bus.py` (clase `PmtpShmBus`, exportada por `pmtp/__init__.py`) |
| Fecha de revisión | 2026-12-05 |

Hay otras dos implementaciones con el mismo nombre (`polydim/transport/pmtp_shm.py` y una copia distinta en `benchmarks/kaggle_p0_p1_run/pmtp/`). El adaptador importa `from pmtp import PmtpShmBus`, que resuelve a `pmtp/pmtp_shm_bus.py` si `PYTHONPATH` apunta a la raíz del upstream.

## Licencia

MIT (Copyright 2026 Ariel H. García Traba). Permite usar, modificar y redistribuir, incluso con fines comerciales, conservando el aviso de copyright. Es más permisiva que SEMQ (PolyForm Noncommercial). Igualmente, este laboratorio **no copia ni redistribuye** código upstream: lo importa desde un clon externo, y no modificará los repositorios de Ariel sin su permiso (ver [roadmap](roadmap.md), punto 7).

## Compatibilidad con el adaptador

`src/latentbridge/transport.py::pmtp_roundtrip` llama a `PmtpShmBus(prefix, max_slabs, max_dim)`, `publish_tensor`, `read_tensor` y `cleanup`. Las cuatro existen con esa firma en la revisión fijada.

| Comportamiento del upstream | Efecto en nuestro experimento |
|---|---|
| `read_tensor` verifica por defecto que la norma del vector sea 1 (±1e-6) y falla si no lo es. | El experimento envía `rows_unit(x[:1])[0]`, un vector unitario: pasa. Un vector sin normalizar fallaría. |
| `publish_tensor` convierte siempre a float64. | El adaptador ya convierte a float64; el original float32 no se modifica. |
| Cada lectura verifica una etiqueta de integridad (SipHash-2-4, 64 bits) sobre cabecera y datos. | Es una verificación extra que el transporte de referencia no tiene. Conviene registrarla en el informe. |
| `read_tensor` devuelve una **copia** (`view.copy()`); la lectura sin copia es `get_zero_copy_dlpack_tensor`. | El roundtrip no mide "zero-copy". |
| El bus guarda sus segmentos en un diccionario local; `read_tensor` solo funciona en el mismo objeto que publicó. | Publicar y leer ocurren en **el mismo proceso**, igual que en la referencia. No se prueba comunicación entre procesos. |
| El constructor arranca un hilo de vigilancia (`pmtp-watchdog-ttl`); `cleanup()` no lo detiene (hay que llamar a `stop_watchdog()`). | Si el adaptador se llamara muchas veces, quedarían hilos vivos. Hoy se llama una vez por corrida. |
| En Windows no hay `memfd` ni permisos 0600: usa `multiprocessing.shared_memory` y registra `0600_PRIVATE_SESSION`. | Funciona en Windows, pero sin las garantías de permisos que describe la documentación. |
| La documentación de la clase dice "BLAKE2s-64"; el código calcula SipHash-2-4. | Inconsistencia de documentación; no afecta el resultado. |

## Dependencias y seguridad

- `pyproject.toml` del upstream declara solo `numpy`, pero `import pmtp` carga todo el paquete, y `pmtp/pmtp_weight_space.py` importa `safetensors` a nivel de módulo. **Hace falta instalar `safetensors`** aunque el bus no lo use. `scipy` y `torch` aparecen en otros módulos del paquete; `pmtp/pmtp_riemannian_stiefel.py` importa `scipy` a nivel de módulo pero `__init__.py` no lo carga.
- Sin `subprocess`, `os.system`, `eval`, `exec` ni `pickle` en `pmtp/`. `pmtp_security.py` bloquea formatos basados en pickle.
- Red: solo `pmtp_aladin.py` abre sockets (`AladinTelepathyClient`), y únicamente si se instancia. El adaptador no lo usa.
- Código nativo: `pmtp_types.py` carga con `ctypes` una biblioteca `atelier_siphash.dll/.so/.dylib` **si existe** junto al paquete. En la revisión fijada no hay binarios en `pmtp/` (solo la fuente Rust `atelier_siphash.rs`), así que se usa la implementación en Python. Antes de ejecutar, verificar que no aparezca ningún binario en esa carpeta.

## Qué mediría `--upstream` y qué no

**Mediría:** que un vector unitario de 64 dimensiones, publicado y leído con `PmtpShmBus` en un mismo proceso, vuelve idéntico (o no), con su auditoría SHA-256, coseno y SEMQ. Es una prueba de integridad del contenedor de PMTP.

**No mediría:** comunicación entre procesos, transporte sin copia, latencia, ni nada sobre la alineación entre modelos (`PmtpStiefelAdapter`, `PmtpOrthogonalProcrustes`), que son otros módulos.

## Pasos recomendados antes de ejecutar

1. Crear un entorno virtual aparte para el upstream e instalar solo `numpy` y `safetensors` (y SEMQ si se usa `--semq`).
2. Confirmar que `pmtp/` no contiene `.dll`, `.so` ni `.dylib`.
3. Ajustar el adaptador para llamar a `bus.stop_watchdog()` después de `cleanup()`, con un test.
4. Ejecutar `latentbridge --upstream` con `PYTHONPATH` apuntando al clon fijado y registrar el commit, las versiones y el resultado en `results/`.
5. Como experimento separado, diseñar una prueba entre dos procesos con la API de bajo nivel (`allocate_tensor_slab`, `publish_snapshot_atomic`) para medir lo que el roundtrip en un proceso no mide.
