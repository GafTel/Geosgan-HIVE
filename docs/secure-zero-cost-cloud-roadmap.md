# Inferencia remota segura con coste obligatorio cero

## Alcance y condición de lanzamiento

El objetivo es reducir la carga de inferencia del equipo local sin
habilitar facturación. El runtime de RC1, su modo Ollama y la puerta
de lanzamiento existente siguen siendo la referencia. Este trabajo
posterior comienza con simulación. No se habilita un proveedor real
hasta demostrar una barrera de cobro y obtener autorización expresa
del propietario para el cambio de la puerta.

## Fases y criterios verificables

| Fase | Entregable | Criterio de aceptación |
| --- | --- | --- |
| 1. Calificar el proveedor | Registro fechado de términos, región, cuenta, clase de credencial, operación, endpoint, modelo, tarifas, cuotas y prueba de bloqueo de cobro. | Una barrera impuesta por el proveedor impide cargos en el alcance evaluado al agotar cuota o cambiar el estado de la cuenta. Ausencia de prueba, créditos promocionales, alertas, presupuesto local o plan gratuito anunciado inscriben al proveedor como inelegible. |
| 2. Vincular la evidencia | Perfil versionado y aprobado que referencia a cuenta y credencial mediante identificadores sin secreto. | Rotación, cambio de modelo, endpoint, política o evidencia caducada invalidan el perfil antes de abrir la conexión. Un proveedor nunca se autoriza por el nombre del modelo. |
| 3. Reservar cuota | Reusar el libro SQLite y las operaciones transaccionales del motor existente. Vincular claves de idempotencia a identidad, ventana, proveedor y operación. | Pruebas concurrentes con varios procesos confirman que las reservas de solicitudes y tokens no sobrepasan el límite. Divergencia, reloj incierto o SQLite no disponible bloquean el envío. |
| 4. Aplicar autorización y salida | Modo remoto voluntario por proyecto. Resolver identidad, permisos y contenido permitido antes de entregar una credencial a un adaptador limitado. | HTTPS con validación de certificado, destinos y rutas aprobados, redirecciones rechazadas y restricción de salida aplicada fuera del modelo. Adjuntos, secretos, memoria sensible y resultados de herramientas permanecen locales salvo permiso explícito conforme a política. |
| 5. Recuperar sin duplicar | Estados durables para reserva, envío, confirmación y resultado ambiguo. Límites explícitos para respuesta, reintentos, concurrencia y duración. | Un fallo antes del envío permite devolver la reserva demostrablemente no usada. Timeout posterior al posible envío conserva la reserva y requiere reconciliación. El reinicio no reenvía solicitudes ambiguas. |
| 6. Alternar rutas | Seleccionar entre Ollama y proveedores remotos previamente autorizados para el mismo proyecto y clase de datos. | Cada intento alternativo repite permiso, vínculo, validación de coste y reserva. El agotamiento no cambia identidad ni política, y no provoca rotación de cuentas. Sin ruta elegible, mostrar bloqueo o esperar hasta una ventana verificable. |
| 7. Validar operación | Pruebas sin red con adaptadores sintéticos y una revisión independiente después de fases 1–6. Solo entonces considerar una prueba real limitada con autorización. | Cubrir agotamiento, cambio de tarifa, revocación, carrera de reservas, credenciales incorrectas, cifrado de transporte, inyección indirecta, interrupciones y caída durante streaming. Ningún fallo abre la ruta remota. |

## Decisiones de diseño

- El proveedor debe bloquear cargos incluso si fallan HIVE y sus
  estimaciones. El control local es una defensa adicional. Una cuenta
  elegible debe conservar la barrera durante la vigencia de la evidencia.
  Si el proveedor no ofrece esa propiedad, se mantiene como candidato
  documental y no se llama a su API.
- Reutilizar la puerta, el gateway, las políticas y la contabilidad
  existente. Mantener el transporte y las credenciales fuera de los
  agentes. Tratar texto y metadatos devueltos como datos no confiables.
- Antes de reservar, acotar entrada, salida, tiempo y número de llamadas.
  Contabilizar con el peor caso soportado cuando el total no sea fiable.
  Mantener un margen para uso concurrente fuera de HIVE o requerir una
  credencial dedicada con cuota aislada. Las indicaciones de reinicio del
  proveedor solo se usan si su semántica y origen están verificados.
- Registrar autorización, reserva, ruta, categoría de error y suspensión
  con identificadores no sensibles. Omitir contenido, encabezados de
  autorización y credenciales. Publicar métricas agregadas y mostrar al
  usuario si se usó inferencia local, remota o ninguna por política.
- El piloto híbrido prioriza operaciones remotas expresamente permitidas
  de bajo riesgo y conserva en local el acceso a memoria, documentos y
  herramientas. Medir carga de CPU, RAM y latencia frente a la misma
  prueba local. Publicar resultados con hardware, modelo y límites.
- Desactivar perfiles remotos por configuración y revocar credenciales
  es la ruta de reversión. Mantener los registros de cuota necesarios
  para reconciliar envíos inciertos. El rollback conserva el modo local.

La fase de implementación arranca únicamente después de la aceptación
de RC1. El primer hito es un expediente de calificación y una matriz
de pruebas sintéticas. No supone consumir servicios externos.
