# Diagnóstico en Fedora con pocos recursos

| Síntoma | Qué comprobar | Qué probar |
| --- | --- | --- |
| Respuesta inicial lenta | `ollama ps` muestra el procesador y el modelo cargado. Compara los tiempos de carga e inferencia del JSON. | Usa el perfil ligero y una sola tarea. Si la segunda respuesta mejora, anota la diferencia entre carga inicial y ejecución con el modelo ya en memoria. |
| Equipo lento o bloqueado | `free -h` y `vmstat 1` muestran memoria disponible y actividad de intercambio. | Cierra aplicaciones pesadas, reduce el contexto y usa un 1B cuantizado ya autorizado. Repite con el mismo texto corto. |
| Ollama se cierra | `journalctl -k -b | grep -Ei 'oom|out of memory|killed process'` puede mostrar una terminación por falta de RAM. | Reduce modelo, contexto y concurrencia. Registra el fallo en el informe y conserva el perfil de una solicitud simultánea. |
| No queda disco | `df -h .` y `du -sh .hive-local` separan el espacio disponible del tamaño del proyecto. | Conserva las copias de seguridad y revisa Ollama por separado. El margen sugerido de 2 GiB para instalar HIVE excluye modelos y no es un mínimo certificado. |
| No hay respuesta del modelo | Comprueba `ollama list` y `ss -lnt`. HIVE usa el puerto 8377 y Ollama el 11434, ambos en loopback. | Usa exactamente la etiqueta instalada. Conserva el bloqueo de la nube. Si el primer procesamiento agota el tiempo, prueba una entrada más corta. |
| El especialista falla y el chat simple responde | Revisa la ruta observada y si el modelo produce una instrucción estructurada válida. | Reduce la tarea a un objetivo con un único especialista. Registra ambos resultados. El éxito del chat simple no valida colaboración. |
| No se reanuda una tarea | Comprueba que se alcanzó el estado pausado y que se mantiene la misma carpeta, etiqueta y configuración. | Reinicia con el mismo comando. Usa el token de operador local y comprueba el identificador original. |
| La sonda rechaza el entorno | Comprueba que ambos servidores y la sonda comparten un espacio de red con solo loopback. | Sigue la guía de aislamiento. Registra aceptación pendiente si el equipo no admite la prueba controlada. |

Registra RAM disponible antes de arrancar, latencia con modelo frío y
caliente, tokens, tamaño del modelo, disco utilizado y CPU/RSS de HIVE
y Ollama por separado. Incluye los procesos hijos de Ollama al medir
el coste completo. Excluye tokens de acceso, conversaciones y rutas
personales del informe compartido.

[Instalación](fedora-instalacion.md) · [Sonda](fedora-local-validation.md)
