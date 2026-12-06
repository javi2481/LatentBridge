# Diseño: prueba de PMTP entre dos procesos (paso 5 de la revisión)

Fecha: 2026-12-05 · Rama: `exp/pmtp-two-process` · Upstream fijado: POLYDIM_EinSof `0892934f0e36936d3f9ef4af8cd00c210604abb0` (MIT)

## Intención

La primera ejecución real (`results/pmtp_upstream_seed42.json`) mostró que `PmtpShmBus` devuelve un vector intacto **dentro de un mismo proceso**. `docs/pmtp_review.md` (paso 5) deja abierto lo que esa prueba no mide: si los datos llegan intactos y coherentes **a otro proceso**, usando la API de bajo nivel (`allocate_tensor_slab`, `publish_snapshot_atomic`). Este experimento mide eso y nada más.

## Hechos de la revisión estática que condicionan el diseño

Revisión de solo lectura de `pmtp/pmtp_shm_bus.py` y `pmtp/pmtp_types.py` en el commit fijado:

1. **No hay API pública para abrir un slab existente.** `allocate_tensor_slab` siempre crea (`SharedMemory(create=True)`, nombre `prefix_<nonce aleatorio>_<slab_id hex>`). El resto de los métodos buscan el slab en `self.slabs`, un diccionario local. El nombre sí es público: `allocate_tensor_slab` devuelve el objeto `SharedMemory` y su `.name`.
2. **Los candados son locales.** `self._local_lock` es un `threading.Lock`. Los contadores de lectores (`state_and_readers`, bytes 48..56 de la cabecera) viven en memoria compartida, pero se leen y escriben sin operación atómica entre procesos.
3. **La clave del sello (MAC SipHash-2-4) es aleatoria por bus**, salvo que se pase `auth_key` o la variable `PMTP_SHM_KEY`. Los dos procesos necesitan la misma clave.
4. **`read_snapshot_leased` verifica el MAC sobre una lectura del payload y devuelve otra lectura distinta** (`_verify_mac` lee bytes y después `view.copy()` vuelve a leer). Entre ambas hay una ventana en la que otro proceso podría escribir.
5. **El watchdog expira slabs por tiempo.** `allocate_tensor_slab` registra `acquired_at`; pasado `lease_ttl_seconds` (30 s por defecto), el hilo del bus pone el bit de destrucción, **pone a cero** el segmento, lo cierra y lo desvincula. Si el bus del proceso lector registra el slab, su watchdog destruiría el segmento del escritor.
6. **`cleanup()`/`release_all()` ponen a cero el segmento** antes de cerrar. El lector nunca debe llamarlas sobre un slab que no creó.
7. **`publish_snapshot_atomic` reescribe el contador de lectores con un valor viejo.** Lee la cabecera (incluido `state_and_readers`), calcula el MAC y recién después escribe los 64 bytes de cabecera con ese valor leído al principio (líneas 535-575). Si otro proceso toma o suelta un lease en ese intervalo, el cambio se pierde o se revierte. Un contador que queda arriba bloquea para siempre las publicaciones a ese slot (`False`, la generación deja de avanzar); uno que queda abajo abre la puerta a lecturas incoherentes aceptadas.
8. Sin binarios nativos en `pmtp/`, el MAC corre en Python puro. Es lento con payloads grandes (estimado: decenas de ms con 8192 elementos), y eso limita cuántas publicaciones y lecturas entran en cada corrida.
9. En Windows se usa `multiprocessing.shared_memory` (mapeo con nombre). El mapeo desaparece cuando se cierra el último handle, así que el escritor debe mantener el suyo hasta que el lector termine. `unlink()` no hace nada en Windows.

## Hipótesis

**H1 (integridad entre procesos).** Un vector publicado por el proceso A con `allocate_tensor_slab` + `publish_snapshot_atomic` se lee en el proceso B bit a bit idéntico, y su MAC verifica con la clave compartida.

**H2 (lectura concurrente).** Mientras A publica muchas generaciones seguidas, B lee con el camino de lectura del upstream (`read_snapshot_leased`). Se mide si alguna lectura **aceptada** (sin excepción) devuelve datos incoherentes. Hipótesis nula a refutar: "ninguna lectura aceptada es incoherente". Dados los hechos 2 y 4, no se espera que el protocolo lo garantice entre procesos; el experimento cuenta lo que ocurre, no lo presupone.

## Enfoques considerados (decididos con el usuario)

| Enfoque | Qué hace el lector (proceso B) | A favor | En contra |
|---|---|---|---|
| **A: lector propio** | Abre el segmento con `SharedMemory(name=...)`, desempaqueta la cabecera con `PmtpCompactHeader.unpack` y verifica el MAC con `derive_pmtp_key16` + `siphash24_u64` (funciones públicas del upstream). | No toca internos del upstream. | No ejercita `read_snapshot_leased`. |
| **B: inyección en `bus.slabs`** | Crea un `PmtpShmBus` propio con la clave compartida, abre el segmento por nombre y lo registra a mano en `bus.slabs[slab_id]` con las claves que el bus espera. Después llama a `read_snapshot_leased`. | Ejercita el código de lectura real, incluidos leases y MAC. | Depende de internos; uso no previsto por el autor. Se declara en el informe. |

**Decisión del usuario:** A para H1, B para H2.

## Qué se mide

### H1 (enfoque A)

- Vector: el mismo de la primera ejecución, el vector unitario de 64 dimensiones de `seed 42` (`rows_unit(x[:1])[0]`) en float64.
- A: `PmtpShmBus(prefix=lb<uuid>, max_slabs=8, max_dim=64, auth_key=K)` → `allocate_tensor_slab(1, 64, float64)` → `publish_snapshot_atomic(1, v)`. Envía a B el nombre del segmento, `slab_id`, `num_elements` y el dtype.
- B: abre, lee la cabecera, toma el slot activo, verifica el MAC, copia el payload y responde con SHA-256, `generation`, `active_slot` y el resultado del MAC.
- Métricas: SHA-256 igual (sí/no), error absoluto máximo, coseno, MAC verificado (sí/no) y generación esperada (2) frente a la observada.

**Controles de H1:**

| Control | Qué se hace | Resultado esperado |
|---|---|---|
| Clave equivocada | B verifica con una clave K' ≠ K. | MAC rechazado. |
| Byte alterado | Después de publicar, A invierte un bit de un byte del payload del slot activo **en la memoria compartida** (no el vector original) y B vuelve a leer. | MAC rechazado. |
| Referencia | Mismo vector entre los mismos dos procesos con `SharedMemory` simple, sin cabecera ni MAC. Se reporta como **referencia**, nunca como PMTP. | SHA-256 igual. |

H1 se considera confirmada solo si el caso principal da SHA-256 igual con MAC verificado **y** los dos controles negativos son rechazados. Si un control negativo no rechaza, el resultado del caso principal no vale como evidencia del MAC.

### H2 (enfoque B)

- Carga: en la generación `g`, el payload es un vector float64 con todos sus elementos iguales a `float(g)`. Los enteros hasta 2^53 son exactos en float64, así que cualquier mezcla de dos escrituras se detecta.
- Tamaños: 64 y 8192 elementos (8192 = `max_dim` por defecto; un payload más grande abre más la ventana de escritura).
- A publica con `publish_snapshot_atomic` en bucle durante una duración fija (ver más abajo) y cuenta los `True`/`False` que devuelve.
- B lee en bucle con `read_snapshot_leased(slab_id, verify_mac=True)` y clasifica cada lectura:

| Categoría | Condición |
|---|---|
| `ok` | Sin excepción, todos los elementos iguales y su valor igual a la generación devuelta. |
| `incoherent_accepted` | Sin excepción, pero los elementos no son todos iguales **o** su valor difiere de la generación devuelta. **Métrica principal.** |
| `mac_rejected` | `PermissionError` del MAC. |
| `header_invalid` | `ValueError` al validar la cabecera. |
| `lease_timeout` | `TimeoutError` en `acquire_reader_lease`. |
| `destroying` | `RuntimeError` por bit de destrucción. |
| `other_error` | Cualquier otra excepción (se guarda tipo y mensaje, máximo 20 ejemplos). |

- También se cuentan las **regresiones de generación** (una generación menor que la anterior aceptada) y se guardan hasta 20 ejemplos de lecturas `incoherent_accepted` (generación y valores mínimo y máximo, nunca el vector completo).
- Repeticiones: 3 corridas por tamaño. Se reportan una por una; los resultados no son deterministas.
- **Bloqueo del escritor (decisión del implementador, hecho 7):** si las publicaciones dejan de avanzar, es un **hallazgo a reportar**, no un motivo para abortar ni repetir la corrida. A nunca reinicia el contador, porque eso cambiaría el protocolo bajo prueba. Métricas extra por corrida: publicaciones `True` y `False`, momento de la última publicación exitosa, `state_and_readers` al final (lectores en slot 0 y slot 1) y cuántas lecturas `ok` devolvieron una generación congelada (igual a la última publicada antes del bloqueo).
- **Cantidad de lecturas (decisión del implementador, hecho 8):** no hay un mínimo. Se reportan N publicaciones y N lecturas de cada corrida, y la conclusión se expresa como "observado / no observado en N lecturas". Para dar margen con el MAC lento, cada corrida dura **30 s** (en lugar de 10 s), sin cambiar `lease_ttl_seconds = 120`.

**Controles de H2:**

| Control | Qué se hace | Para qué |
|---|---|---|
| Un solo proceso | Misma carga con escritor y lector en dos hilos del **mismo** bus, el caso que el candado local protege. | Separar "falla entre procesos" de "falla siempre". |
| Clasificador con datos fabricados (positivo, test) | Test unitario con payloads mezclados a mano (dos generaciones en un mismo vector, valor distinto de la generación). | Probar siempre, sin procesos ni upstream, que el clasificador detecta incoherencias. |
| Lector sin protección con ventana forzada (positivo) | En B, lee la cabecera para saber el slot activo, **espera a propósito** y después copia el slot directo de la memoria compartida, sin lease ni MAC, con el mismo clasificador. La pausa es igual al tiempo de un cálculo de MAC para ese tamaño, medido en B antes de la corrida: es la misma demora que `read_snapshot_leased` tiene entre verificar y copiar (hecho 4). Corre en **corridas separadas** del lector principal (3 por tamaño, 30 s cada una). | Demostrar que, con una ventana de ese tamaño, las incoherencias aparecen y el clasificador las ve. Se informa como **ventana forzada a propósito**: no mide la frecuencia en uso normal. Si este control da cero incoherencias, un cero en el caso principal no prueba nada y se informa así. |

Decisión del usuario (2026-12-05): control positivo con ventana forzada, más el test con datos fabricados. Se descartó el lector sin pausa porque casi seguro daría cero (copia en microsegundos).

## Detalles de construcción decididos

- **Entorno:** `~/.venvs/latentbridge-pmtp`, con `PYTHONPATH` apuntando al clon fijado. Antes de cada ejecución: árbol limpio, commit igual al fijado y ningún `.dll`, `.so` ni `.dylib` en `pmtp/`. Si algo no coincide, se aborta.
- **Proceso B:** se lanza con `subprocess` usando el mismo intérprete. La comunicación va por stdin/stdout en JSON por líneas.
- **Clave compartida:** A genera 32 bytes con `os.urandom` y se los pasa a B **por stdin**, nunca por argumentos, variables de entorno ni archivos. La clave no se escribe en los resultados ni en los registros.
- **Ciclo de vida, escritor (A):** mantiene su handle abierto hasta que B confirma que terminó. Después llama a `cleanup()` y `stop_watchdog()` (como `_shutdown` en `transport.py`).
- **Ciclo de vida, lector en H2 (B):** crea su bus con `lease_ttl_seconds` mayor que la duración de la corrida y llama a `stop_watchdog()` **antes** de registrar el slab (hecho 5). Al terminar, quita el slab de `bus.slabs` y cierra solo su handle (`shm.close()`). **Nunca** llama a `cleanup()`, `release_all()` ni `unlink()` (hecho 6).
- **Watchdog del escritor:** A usa `lease_ttl_seconds` mayor que la duración de la corrida, para que su propio watchdog no destruya el slab a mitad de la prueba.
- **Duración de H2:** 30 s por corrida, medidos en el escritor; el lector lee hasta que A avisa el fin. `lease_ttl_seconds = 120`.
- **Upstream:** no se modifica ni se copia código. Se importan sus funciones. El diccionario que se inyecta en `bus.slabs` replica las claves que `allocate_tensor_slab` registra (`shm`, `num_elements`, `dtype`, `itemsize`, `payload_bytes`, `name`, `perm_mode`, `backend`, `acquired_at`); `perm_mode` se marca como `"attached_by_latentbridge"`.
- **Separación de piezas (AGENTS.md):**
  - `src/latentbridge/pmtp_ipc.py`: lector de H1 (enfoque A), clasificador de H2, helper de inyección y cierre seguro del lector (enfoque B), y lectura de referencia. Funciones pequeñas y testeables.
  - `scripts/pmtp_two_process.py`: orquestación de procesos y escritura de resultados. Sin lógica de evaluación.
  - `tests/test_pmtp_ipc.py`: tests del clasificador, de la serialización de resultados y del ciclo de vida del lector (verifica que no se llama a `cleanup`), con un bus falso como en `tests/test_transport_pmtp.py`. Los tests que necesitan el upstream se saltan si `pmtp` no se puede importar.
- **Resultados:** `results/pmtp_two_process_h1.json`, `results/pmtp_two_process_h2.json` y `results/pmtp_two_process.provenance.json` (commit del upstream, commit de LatentBridge, versiones de paquetes, plataforma, comando y alcance; mismo formato que `pmtp_upstream_seed42.provenance.json`). Más una sección nueva en `results/README.md`, en lenguaje simple.

## Objetivos, no objetivos y anti-objetivos

- **Objetivos:** responder H1 y H2 con controles que permitan creer el resultado.
- **No objetivos:** latencia, velocidad, transporte sin copia (DLPack), la variante Linux `memfd`, `publish_tensor`/`read_tensor` de alto nivel y alineación entre modelos.
- **Anti-objetivos (aunque "funcione", sería un fracaso):**
  - Presentar un cero de `incoherent_accepted` como prueba de seguridad sin que el control positivo haya detectado incoherencias.
  - Llamar PMTP a la referencia.
  - Que el lector destruya o ponga a cero el segmento del escritor.
  - Filtrar la clave.
  - Modificar el repositorio upstream.
  - Generalizar de Windows a otros sistemas.

## Límites conocidos, a declarar en el informe

- Solo Windows 11 y Python 3.12.10, con el backend `SharedMemory` (sin permisos 0600 reales: `0600_PRIVATE_SESSION`).
- El enfoque B usa internos del upstream; un cambio del upstream puede invalidarlo.
- Un resultado de H2 sin incoherencias aceptadas es "no observado en N lecturas", no una garantía.

## Lo que queda al implementador

- Formato exacto de los mensajes JSON entre procesos.
- Cómo se sincroniza el arranque de las corridas (por ejemplo, B avisa "listo" antes de que A empiece a publicar).
- Nombres internos de funciones y estructura del JSON de resultados, siempre que contengan las métricas de este documento.
