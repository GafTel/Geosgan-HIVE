# GEOSGAN HIVE en Fedora

## 1. Instalar sin permisos de administrador

Usa el kit estándar de aceptación y su manifiesto SHA-256 entregado
por un canal de confianza. Abre una terminal en la carpeta del kit.
En Fedora x86_64 con Python 3.12:

```bash
sha256sum -c SHA256SUMS
bash fedora-rc1.sh equipo
bash fedora-rc1.sh instalar
```

El instalador descarga solo dependencias fijadas por versión y hash
desde PyPI. Crea un entorno privado en `.hive-local` y ejecuta la
demostración simulada. La prueba de equipo muestra arquitectura,
RAM disponible y disco libre. Si falta Python 3.12, pide instalar ese
paquete de Fedora antes de continuar. HIVE no instala Ollama ni descarga
modelos.

Para la primera prueba, reserva **2 GiB de disco libre para HIVE y
la instalación**, más el tamaño del modelo y espacio de trabajo.
Es un margen práctico, no un mínimo verificado. La RAM de inferencia
depende del modelo, la cuantización y el contexto. Si hay poca RAM
disponible, cierra otras aplicaciones y empieza por un Llama 3.2 1B
cuantizado ya instalado y autorizado. Evalúa un 3B aparte si el equipo
tiene margen y el 1B no sigue bien las instrucciones.

## 2. Abrir la interfaz local

Una vez instaladas las dependencias, desconecta las redes externas para
la prueba. Conserva el acceso local. En una terminal usa tu Ollama
instalado, con una sola solicitud simultánea y un solo modelo cargado.

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 \
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

En otra terminal verifica la etiqueta instalada y arranca HIVE.

```bash
ollama list
bash fedora-rc1.sh iniciar llama3.2:1b
```

Abre `http://127.0.0.1:8377/`, pega el token local de operador que
aparece en la terminal y crea una conversación. Envía «Dime un color
primario en una palabra». Para la prueba usa datos inventados. El espacio
de aceptación conserva tokens y transcripciones reanudables en disco
local dentro de `.hive-local`. Conserva los permisos privados de esa
carpeta y evita copiarla al informe.

## 3. Registrar la aceptación

| Prueba | Criterio observable |
| --- | --- |
| Colaboración | Pide comparar dos opciones sintéticas. Usa el modo automático y después elige un especialista. Comprueba en el historial que se ejecutó el especialista. |
| Memoria | Guarda un dato inventado en un proyecto. Búscalo en el mismo proyecto y confirma que no aparece en otro. |
| Documentos | Adjunta un TXT sintético, descárgalo y comprueba su contenido. Si se autoriza el procesamiento, registra por separado el resultado de la herramienta y su restricción de ámbito. |
| Pausa y recuperación | Pausa una ejecución durante un turno. Espera al estado pausado, detén HIVE con Ctrl+C y vuelve a arrancar con el mismo comando. Reanuda como operador y comprueba que continúa el mismo identificador. |
| Cancelación | Cancela otra ejecución y verifica que una respuesta tardía no modifica el estado final. |

Para generar el JSON de latencia, tokens y memoria, ejecuta la sonda
incluida en un espacio de red con solo loopback. La sonda exige que
HIVE y Ollama estén en ese espacio. El procedimiento avanzado documenta
cómo prepararlo. La sonda mide inferencia directa y las comprobaciones
de la tabla se registran aparte. Para observar CPU y disco durante una
prueba usa `ps -p PID_HIVE,PID_OLLAMA -o pid,etimes,%cpu,rss` y
`du -sh .hive-local`. Incluye los procesos hijos de Ollama si quieres
medir el consumo total del modelo.

## 4. Resolver problemas y desinstalar

- Si falla SHA-256, detén la instalación y recupera el kit original.
- Si falta el modelo, verifica su etiqueta con `ollama list`. Elige una etiqueta que ya tengas.
- Si un puerto está ocupado, identifica el proceso con `ss -lnt`. No inicies un segundo servidor sobre el mismo puerto.
- Si una primera instalación queda a medias, conserva los mensajes y
  renombra la carpeta incompleta `.hive-local` antes de reintentar.
- Para desinstalar, detén HIVE y Ollama con Ctrl+C en sus terminales.
  Exporta o respalda los datos que quieras conservar y elimina la
  carpeta del kit. Ollama y sus modelos se gestionan por separado.

[Sonda y procedimiento avanzado](fedora-local-validation.md)
