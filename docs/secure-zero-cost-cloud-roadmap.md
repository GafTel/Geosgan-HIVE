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

## Amenazas y pruebas de aceptación de v1.1.0

| Riesgo prioritario | Límite de confianza | Prueba sin servicios externos |
| --- | --- | --- |
| P0. Cobro por cambio de plan o por reintento | La aprobación y la barrera se vinculan al proveedor, cuenta, credencial, ruta y operación. Si la prueba de vigencia no puede verificarse, se bloquea el despacho. | Simular cambio de cuenta, nuevo precio, renovación, evidencia obsoleta y credencial rotada entre selección y envío. Afirmar cero llamadas al transporte. |
| P0. Duplicado tras timeout o caída | Persistir intención y reserva antes del envío. Una solicitud que pudo salir queda incierta y consume su peor caso hasta reconciliación verificable. | Inyectar caída antes y después de escribir al socket y antes de confirmar. Reiniciar dos trabajadores. Afirmar que ningún resultado incierto origina una repetición automática. |
| P0. Carrera de cuotas | Transacción única para verificar identidad, ventana, idempotencia y límites de todos los contadores necesarios. | Ejecutar procesos paralelos sobre SQLite, cruzar ventanas y simular servicio externo que consume la misma cuota. Afirmar bloqueo si no se puede establecer saldo fiable. |
| P0. Fuga de información o secretos | Construir el cuerpo remoto mediante proyección autorizada. Mantener el secreto en el transporte. Modelos y herramientas no controlan destinos. | Adjuntar tokens y datos sintéticos a memoria, documentos y respuestas no confiables. Interceptar el transporte de prueba y comprobar que el cuerpo, logs y trazas excluyen los datos. |
| P0. Redirección o cambio de destino | Origen de conexión, identidad TLS y política de salida fuera del agente. Tratar DNS, contenido y redirecciones como entradas no confiables. | Simular destinos no autorizados y fallos de certificado. Comprobar rechazo antes de enviar secretos o contenido. |
| P1. Salida incompleta y fallback en cadena | Repetir autorización y reserva por ruta. Acotar tiempo, longitud y número de intentos. El perfil ligero prefiere ejecución secuencial. | Simular 429, streaming truncado, cuota local y remota agotada, Ollama ausente, reinicio de reloj y espera cancelada. Comprobar estado durable y ausencia de reintentos ilimitados. |

Orden propuesto para v1.1.0: primero el expediente verificable,
con Gemini, Groq y Cloudflare como candidatos documentales y
OpenRouter después por su segundo salto de enrutamiento. Después,
adaptadores simulados, migración reversible y pruebas de concurrencia.
Luego, piloto autorizado de una operación y un proveedor con datos
sintéticos. La selección remota automática y el uso híbrido quedan
para cuando pase ese piloto y exista un control de reversión probado.

Riesgos abiertos: condiciones y cuotas cambiantes, evidencia de
cuenta no observable, descuadre entre contadores, procesamiento
regional y términos del modelo, y ausencia de idempotencia remota
en algunas rutas. Si ninguno ofrece una barrera verificable en la
cuenta real, v1.1.0 conserva Ollama y la investigación documental.
La [matriz](v1.1-provider-research.md) registra el estado por proveedor.
