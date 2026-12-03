# Reproducción del experimento admitido

Esta guía utiliza rutas relativas y omite direcciones, cuentas y claves del servidor.
El experimento base P1 es `l4s_roy_14_v1_50ep_seed42`. Las secciones 7, 8 y 10
describen P2, la selección CAM de P3 y P4; las secciones 11 y 12 describen la
evaluación final y la consolidación de las cuatro propuestas.

Los comandos de transferencia usan usuarios, servidores `example.org` y una ruta
local de ejemplo. Sustituirlos por los valores del entorno de trabajo. Si no hay
servidor puente, omitir la opción `-J`. `AGENTS.md` es un archivo local opcional
y no se necesita para ejecutar el repositorio publicado.

## 1. Entorno

Desde la raíz del repositorio, crear un entorno aislado con Python compatible con
las dependencias y registrar las versiones instaladas:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` no sustituye el registro exacto del entorno de una corrida previa.
La configuración activa usa CUDA; instalar PyTorch compatible con la GPU y el entorno.
El ejecutor usa `fcntl`, por lo que requiere un entorno compatible, como Linux.

## 2. Datos externos obligatorios

Los datasets y pesos no están incluidos. Proporcionar los archivos admitidos,
sin regenerar particiones, en las ubicaciones indicadas por los manifiestos:

```text
data/landslide4sense/TrainData/
data/landslide4sense/ValidData/
data/landslide4sense/TestData/
data/prepared/roy14_v1/img/
data/prepared/roy14_v1/mask/
```

Los nombres y hashes están en `splits/l4s_roy_14_v1/`. Una descarga genérica de
Landslide4Sense no garantiza disponer de todas las referencias locales de
validación/prueba: comprobar la procedencia y coincidencia de cada archivo.
Roy requiere la reconstrucción descrita en [la ficha](datasets/l4s_roy_14_v1.md).
Respetar las condiciones de acceso y atribución de las fuentes originales.

Los scripts de preparación conservan dependencias de recursos originales externos.
No ejecutar nuevamente admisión o generación de particiones para eludir un archivo
ausente o un hash distinto. Los datos de esta versión no se redistribuyen aquí.

## 3. Comprobación previa

```bash
python -m unittest discover -s tests -v
python scripts/check_joint_experiment.py --models --device cuda
```

La comprobación conjunta requiere los datos externos. Revisa manifiestos, archivos
y arrays; el paso de modelos usa un lote de ambas fuentes y objetivos sintéticos
para el segmentador, sin optimización. No obtiene métricas de prueba.

## 4. Entrenamiento y validación

```bash
python -u scripts/run_joint_experiment.py --phase train-val
```

Alternativamente, ejecutar primero solo clasificadores:

```bash
python -u scripts/run_joint_experiment.py --phase classifiers
```

El ejecutor procesa las cuatro ramas, conserva salidas y recupera estados compatibles.
Repetir el comando continúa hasta el presupuesto configurado; no añade otras 50 épocas.
No modificar código o configuración mientras se reanuda una corrida.

## 5. Evaluación final

Después de completar validación y congelar decisiones:

```bash
python -u scripts/run_joint_experiment.py --phase test
```

No seleccionar umbrales o variantes usando prueba. El test del experimento ya fue
observado en el reporte disponible; declarar esa circunstancia en análisis posteriores.

## 6. Productos

- Clasificadores: `results/experiments/l4s_roy_14_v1_MODELO_50ep_seed42/`.
- Etapas espaciales: `results/joint/l4s_roy_14_v1_50ep_seed42/`.
- Conservar configuración efectiva, entorno, historiales, checkpoints, umbrales,
  predicciones por muestra y métricas, además de los CSV agregados.

Las salidas completas quedan excluidas de Git por tamaño. Seleccionar informes
ligeros para una entrega posterior, verificando su procedencia. El reporte actual
es una transcripción de cifras del servidor con análisis aritmético, no una auditoría
de sus archivos originales.

El [índice de estructura y evidencias](../ESTRUCTURA_REPOSITORIO.md) relaciona cada
producto con su objetivo. No se publican datasets ni checkpoints de terceros.

## 7. Ablación: etiquetas binarias solo en pseudoetiquetas de train

Configuración nueva:
[`pipeline_train_image_labels.json`](../configs/experiments/l4s_roy_14_v1/pipeline_train_image_labels.json).
ID: `l4s_roy_14_v1_50ep_seed42_train_image_labels`.

La única variable experimental es `pseudo_labels.train_gate=image_label`:

- Train con etiqueta binaria 0: pseudomáscara vacía.
- Train con etiqueta binaria 1: mapa Grad-CAM umbralizado, aunque el clasificador
  haya predicho ausencia. Un mapa nulo sigue dando una máscara vacía; no se inventan regiones.
- Validación/test: generación de pseudomáscaras con presencia predicha, como el baseline.
  Las etiquetas reales se usan para métricas, nunca para corregir esas predicciones.

Se reutilizan los mapas y umbrales calibrados del baseline. No se entrenan de nuevo
los clasificadores ni se cambia su resultado. Tampoco se recalibra el umbral espacial
ni el umbral final 0,5 en esta ablación. DeepLabv3+ se entrena desde la misma
inicialización aleatoria por semilla, durante 50 épocas, con la misma loss, optimizador,
preprocesamiento y selección de checkpoint. No se continúa desde el segmentador viejo.
Las máscaras reales de train no se abren; los labels binarios se verifican contra el
manifiesto original. Las máscaras de validación siguen seleccionando el checkpoint.

### Preparación local y transferencia

Comprobar el código local con datos sintéticos:

```bash
.venv/bin/python -m unittest tests.test_pipeline -v
```

Transferir al servidor esta revisión de `src/`, `tests/`, `configs/` y `docs/` a una
copia de trabajo para la ablación, con los manifiestos y datos admitidos accesibles
en sus rutas originales. No copiar entornos virtuales ni sustituir artefactos del baseline.
Conservar también la revisión anterior del código: su ejecutor verifica hashes y no
permite reanudar una corrida original con código modificado.

Esta guía prepara la ejecución; transferir archivos no inicia entrenamientos.
En el servidor, activar el entorno GPU habitual y situarse en la raíz de esa copia.
No usar `run_joint_experiment.py` para esta ablación: seguir los comandos de abajo
para reutilizar mapas y entrenar solamente los segmentadores.

Alternativamente, el lanzador `scripts/run_train_label_ablation.sh` ejecuta las pruebas,
genera las cuatro colecciones, entrena los cuatro segmentadores en secuencia y compara
con la validación del baseline. Requiere también sus cuatro
`segmentation_val/summary.json`. Guarda `run.log` y `comparison_val_baseline.csv`
en la salida nueva; el CSV incluye métricas globales y por fuente en escala 0–1,
con diferencias en puntos porcentuales (`delta_pp`).

Desde una copia nueva del código en `~/TESIS-2-train-labels`, con datos y baseline
conservados en `~/TESIS-2`, ejecutar dentro de una sesión `tmux`:

```bash
bash scripts/run_train_label_ablation.sh "$HOME/TESIS-2"
```

El argumento indica la raíz original que se lee: no se enlaza `data/` fuera de esa
raíz ni se escribe en ella. El Python predeterminado es
`~/TESIS-2/.venv-ia/bin/python`; se puede especificar otro con `ABLATION_PYTHON`.
La GPU visible respeta `CUDA_VISIBLE_DEVICES` si lo define la asignación del servidor.
El lanzador exige una salida nueva y se detiene al primer error; no reanuda por sí
solo una carpeta existente. Las instrucciones de reanudación manual están al final
de esta sección. Conservar código y entorno mientras haya una corrida en curso.

### Artefactos necesarios antes de entrenar

Para cada rama (`resnet18`, `resnet50`, `deit_small`, `mit_b1`) deben existir:

```text
results/joint/l4s_roy_14_v1_50ep_seed42/RAMA/maps_train/metadata.json
results/joint/l4s_roy_14_v1_50ep_seed42/RAMA/maps_train/manifest.csv
results/joint/l4s_roy_14_v1_50ep_seed42/RAMA/maps_train/maps/*.npz
results/joint/l4s_roy_14_v1_50ep_seed42/RAMA/calibration/threshold.json
```

También hacen falta las imágenes de train/val, máscaras de val y manifiestos admitidos.
Los checkpoints clasificadores no se cargan si los mapas ya están guardados.
Si faltan mapas, se pueden regenerar desde los checkpoints clasificadores originales
con `src.pipeline.maps`; si faltan esos checkpoints también, esta ruta de reutilización
no está disponible. No regenerar splits ni sustituir automáticamente los umbrales.

Primero generar las cuatro colecciones, sin entrenamiento de redes. El comando
verifica integridad, población, etiquetas, clasificador y compatibilidad de calibración;
guarda cada salida en una carpeta nueva y se detiene al primer fallo:

```bash
(
  set -e
  ABLATION_CONFIG=configs/experiments/l4s_roy_14_v1/pipeline_train_image_labels.json
  BASELINE_RUN=results/joint/l4s_roy_14_v1_50ep_seed42
  ABLATION_RUN=results/joint/l4s_roy_14_v1_50ep_seed42_train_image_labels
  for BRANCH in resnet18 resnet50 deit_small mit_b1; do
    python -m src.pipeline.pseudo generate \
      --config "$ABLATION_CONFIG" --root . \
      --maps "$BASELINE_RUN/$BRANCH/maps_train" \
      --calibration "$BASELINE_RUN/$BRANCH/calibration/threshold.json" \
      --output "$ABLATION_RUN/$BRANCH/pseudo_train"
  done
)
```

En cada `pseudo_train/metadata.json`, `presence_gate` registra la regla efectiva y
`gate_statistics` cuenta máscaras cambiadas respecto a la compuerta predicha,
positivos clasificados como negativos, negativos clasificados como positivos y
positivos cuya pseudomáscara sigue vacía. Estos conteos no son métricas espaciales
ni utilizan máscaras reales de train. Revisarlos antes de invertir en entrenamiento.

### Entrenamiento y evaluación en validación

Este bloque sí inicia cuatro entrenamientos de segmentación en el servidor:

```bash
(
  set -e
  ABLATION_CONFIG=configs/experiments/l4s_roy_14_v1/pipeline_train_image_labels.json
  ABLATION_RUN=results/joint/l4s_roy_14_v1_50ep_seed42_train_image_labels
  for BRANCH in resnet18 resnet50 deit_small mit_b1; do
    python -u -m src.segmentation.train train \
      --config "$ABLATION_CONFIG" --root . \
      --pseudo "$ABLATION_RUN/$BRANCH/pseudo_train" \
      --output "$ABLATION_RUN/$BRANCH/segmenter"
    python -m src.segmentation.train evaluate --root . --split val \
      --checkpoint "$ABLATION_RUN/$BRANCH/segmenter/best.pt" \
      --output "$ABLATION_RUN/$BRANCH/segmentation_val"
  done
)
```

Los comandos rechazan sobrescribir salidas existentes. Si se interrumpe un entrenamiento,
ejecutar solo el comando `train` de esa rama añadiendo `--resume`, con el mismo código,
entorno, configuración y pseudoetiquetas; después ejecutar su evaluación pendiente.
No repetir el bucle completo sobre carpetas ya terminadas. Una generación de pseudoetiquetas
interrumpida se conserva para diagnóstico; usar una ruta nueva y actualizar los comandos.

Comparar `segmentation_val/summary.json` del baseline y la variante, rama por rama:
IoU macro positivo como criterio principal, acompañado de IoU micro, Dice/F1,
precisión, recall y falsas regiones en imágenes negativas, también por fuente.
Las métricas de clasificación y localización de validación pertenecen al baseline
reutilizado: esta variante solo cambia los objetivos de entrenamiento del segmentador.
Una sola semilla sirve como prueba de viabilidad, no como conclusión general CNN/ViT.
No lanzar test durante esta decisión. No hay una mejora de IoU demostrada hasta medirla.

### Resultado reportado de la primera ablación

El autor compartió una captura de la comparación de **segmentación en validación**:

| Rama | Baseline, IoU macro positivo (%) | Etiquetas de train (%) | Diferencia (pp) |
|---|---:|---:|---:|
| ResNet18 | 3,914 | 4,946 | +1,032 |
| ResNet50 | 6,923 | 6,411 | -0,512 |
| DeiT-S | 1,205 | 0,887 | -0,318 |
| MiT-B1 | 2,546 | 2,515 | -0,031 |

Son cifras redondeadas transcritas de la captura, no una verificación local de los
checkpoints remotos. No hubo mejora consistente en las cuatro ramas. Conservar
esta ablación y su implementación; no combinarla con la siguiente al estudiar
el efecto del método de localización.

## 8. Segunda ablación: Grad-CAM frente a LayerCAM, solo validación

Configuración: [`cam_ablation.json`](../configs/experiments/l4s_roy_14_v1/cam_ablation.json).
Implementación: [`cam_ablation.py`](../src/pipeline/cam_ablation.py).
Lanzador: [`run_cam_ablation.sh`](../scripts/run_cam_ablation.sh).
ID: `l4s_roy_14_v1_cam_methods_seed42`.

Esta fase compara **localización/pseudoetiquetas**, no la segmentación final de la
tabla anterior. Usa los cuatro clasificadores originales, con sus pesos sin actualizar,
y exclusivamente las imágenes de validación. No entrena clasificadores ni segmentadores,
no abre máscaras de train y no evalúa test. La política de presencia sigue siendo
la predicción del clasificador. No incorpora `train_gate=image_label` de la primera ablación.

El diseño prueba las mismas cuatro condiciones por rama:

| Condición | Método | Capa |
|---|---|---|
| `gradcam_original` | Grad-CAM | Original; control de reproducción |
| `layercam_original` | LayerCAM | Original; cambia el método |
| `gradcam_intermediate` | Grad-CAM | Intermedia; cambia la capa |
| `layercam_intermediate` | LayerCAM | Intermedia; permite comparar ambos métodos en esa capa |

Capas y geometría nativa para entradas de 128×128×14:

| Rama | Original | Intermedia |
|---|---|---|
| ResNet18 / ResNet50 | `backbone.layer4`, 4×4 | `backbone.layer3`, 8×8 |
| DeiT-S | `backbone.blocks[-1].norm1`, 8×8 | `backbone.blocks[-2].norm1`, 8×8 |
| MiT-B1 | `encoder.last_hidden_state`, 4×4 | `encoder.encoder.layer_norm[2]`, 8×8 |

En DeiT, cambiar de bloque **no aumenta la resolución**: se estudia la profundidad
de las características. Se excluyen los tokens prefijo y se reconstruye la cuadrícula
de parches. En MiT, los tokens de la tercera etapa se reorganizan según su reducción
espacial. Estos adaptadores verifican formas y gradientes; LayerCAM en Transformers
se registra como adaptación experimental a características espaciales. No representa
attention rollout ni una validación publicada del método en estas arquitecturas.

La fórmula de LayerCAM sigue las ecuaciones 6–8 de
[Jiang et al. (2021)](https://mmcheng.net/mftp/Papers/21TIP_LayerCAM.pdf):
ponderación local por gradientes positivos, suma de canales y ReLU. Se mantiene
la misma interpolación bilineal y normalización del baseline. No se fusionan capas
ni se aplica CRF en esta prueba.

### Umbrales, controles y trazabilidad

Cada condición utiliza la misma grilla de validación del baseline (0,05…0,95), el
mismo criterio IoU macro positivo y la misma regla de empate. Además se evalúa
con el umbral original fijo de cada rama para separar el efecto de recalibrar.
La calibración y evaluación en el mismo conjunto se declaran como análisis de
desarrollo; no equivalen a una medición final independiente.

Antes de las variantes se exige reproducir el umbral y las métricas de localización
originales (tolerancia absoluta 1e-6). Todas las condiciones deben preservar las
probabilidades del clasificador dentro de 1e-6 y exactamente las decisiones de
presencia. Si cambia la población, el checkpoint, la configuración de entrada o
esa reproducción falla, la ejecución se detiene para revisión.

Se necesitan en la raíz original del servidor los checkpoints de las cuatro ramas
y, para cada una, `maps_val/{metadata.json,manifest.csv}`,
`calibration/threshold.json` y `localization_val/summary.json` del baseline. Las
imágenes y máscaras de val se leen desde sus manifiestos admitidos. Las curvas
originales deben corresponder a la grilla configurada; no se sustituyen por curvas
de test ni de otro experimento.

### Transferencia y ejecución

Crear una carpeta nueva para esta revisión del código, como `~/TESIS-2-cam-ablation`.
Transferir allí `src/`, `scripts/`, `configs/`, `tests/`, `docs/` y `requirements.txt`.
Mantener `~/TESIS-2` y `~/TESIS-2-train-labels` como estaban.
Desde una sesión `tmux` ubicada en esa carpeta nueva:

```bash
bash scripts/run_cam_ablation.sh "$HOME/TESIS-2"
```

Se usa por defecto `~/TESIS-2/.venv-ia/bin/python`, configurable con `CAM_PYTHON`;
la GPU respeta la asignación mediante `CUDA_VISIBLE_DEVICES`. El lanzador ejecuta
las pruebas técnicas antes de iniciar las 16 condiciones de validación.

La salida se crea, exclusivamente en la copia nueva, bajo:

```text
results/ablations/l4s_roy_14_v1_cam_methods_seed42/
    experiment.json             # configuración, entorno, hashes y procedencia
    baseline_reference.json     # copia de la evidencia de comparación original
    implementation/             # copia del código, pruebas y configuraciones
    run.log
    completed/                  # hashes y duración de cada etapa terminada
    RAMA/CONDICION/
        config.json
        diagnostics.json        # geometría, mapas constantes, estabilidad de clasificación
        maps_val/               # ID, mapa nativo firmado, raw, normalizado, probabilidades
        calibration/            # grilla y umbral elegido
        pseudo_val/
        localization_val/       # métricas y registros por muestra
        calibration_fixed/      # umbral original fijo, con procedencia explícita
        pseudo_val_fixed/
        localization_val_fixed/
    comparison_val/
        comparison.csv
        comparison_by_dataset.csv
        comparison.json
```

La tabla en terminal muestra IoU de pseudoetiquetas en porcentaje y diferencia en
puntos porcentuales respecto a la localización original. El CSV conserva métricas
en escala 0–1, umbrales, resolución y diferencias `*_pp`; también separa el cambio
de método en la misma capa y el cambio de capa con el mismo método. Incluye IoU,
Dice, precisión, recall, F1 y falsas regiones en imágenes negativas. No sustituir
con esta tabla las métricas finales de DeepLabv3+.

### Reanudación sin sobrescribir

Tras una interrupción, con el mismo código, entorno y configuración:

```bash
bash scripts/run_cam_ablation.sh "$HOME/TESIS-2" --resume
```

Se comprueba la integridad de las etapas terminadas y se conservan. Una etapa
incompleta se renombra con `.interrupted_FECHA` antes de rehacer solo esa etapa.
Un artefacto terminado que cambió provoca un error; no se reemplaza silenciosamente.
La ejecución registra fallos en `run.log` y evita dos procesos simultáneos sobre
la misma salida. No editar código durante una corrida o su reanudación.

El siguiente entrenamiento de segmentación sería otra decisión experimental,
después de revisar estas métricas y los mapas. No hay selección automática de un
ganador ni conclusión de superioridad CNN/ViT a partir de esta prueba.

### Revisión gráfica de los mapas guardados

Los mapas ya están en `RAMA/CONDICION/maps_val/maps/*.npz` (arrays `raw`,
`normalized`, `signed_native`). El `manifest.csv` relaciona cada archivo con su
imagen. Para verlos, el exportador independiente
[`export_cam_gallery.py`](../scripts/export_cam_gallery.py) lee estos artefactos y
las pseudomáscaras existentes, sin ejecutar modelos ni requerir GPU. Se transfiere
solo ese script: no hace falta reemplazar el código de la corrida terminada.

Desde la computadora local:

```bash
scp -J usuario_puente@servidor-puente.example.org \
  /ruta/al/repositorio/TESIS-2/scripts/export_cam_gallery.py \
  usuario@servidor-calculo.example.org:~/TESIS-2-cam-ablation/scripts/
```

En el servidor:

```bash
cd "$HOME/TESIS-2-cam-ablation"
"$HOME/TESIS-2/.venv-ia/bin/python" -m scripts.export_cam_gallery \
  --root "$HOME/TESIS-2" \
  --samples 8 \
  --output results/visual_reviews/cam_v1
```

Se producen 32 PNG: ocho imágenes comunes a las cuatro ramas. Cada PNG muestra
las cuatro condiciones en filas; sus columnas son imagen RGB orientativa,
máscara real de validación, mapa normalizado, superposición y pseudoetiqueta
guardada. El contorno verde en la superposición indica la máscara real. El color
del CAM representa intensidad relativa normalizada por mapa, no probabilidad.
Se muestran el umbral, el IoU por muestra, la probabilidad de presencia y si la
regla del clasificador vació la pseudoetiqueta. IoU N/D significa que referencia
y predicción están vacías, conforme a la implementación de métricas del proyecto.

La selección predeterminada usa seed42 y alterna grupos de fuente/etiqueta sin
consultar IoU ni predicciones. Es una selección cualitativa; sus proporciones no
representan necesariamente las del conjunto. Las mismas imágenes se muestran en
todas las ramas. RGB usa índices 3/2/1 y contraste por percentiles 2–98 únicamente
para mostrar: no modifica el preprocesamiento ni la geometría de entrenamiento.

La salida incluye `index.html` para navegar, los PNG y `gallery.json` con IDs,
procedencia, hashes, selección y configuración visual. No sobrescribe una carpeta
existente ni admite una salida dentro de la corrida original. Para descargarla,
desde la computadora local:

```bash
scp -r -J usuario_puente@servidor-puente.example.org \
  usuario@servidor-calculo.example.org:~/TESIS-2-cam-ablation/results/visual_reviews/cam_v1 \
  "$HOME/Downloads/"
```

Abrir `~/Downloads/cam_v1/index.html` en el navegador y desplegar cada entrada;
los PNG también se pueden abrir directamente en VS Code o un visor de imágenes.
Para revisar únicamente una rama, añadir `--branches resnet50`. Para incluir
toda validación, usar `--samples 363` y otra salida. Para repetir casos específicos,
usar `--sample-id ID` una o más veces. La opción `--threshold-mode fixed`, con una
salida nueva, muestra las pseudomáscaras ya guardadas con el umbral original fijo.
No recalibra umbrales ni modifica métricas.

## 9. Diagnóstico de la cuadrícula de LayerCAM y mapas vacíos de DeiT

Configuración: [`cam_diagnostics.json`](../configs/experiments/l4s_roy_14_v1/cam_diagnostics.json).
Lanzador: [`run_cam_diagnostics.sh`](../scripts/run_cam_diagnostics.sh).
Implementación: [`cam_diagnostics.py`](../src/pipeline/cam_diagnostics.py) y
[`diagnostics.py`](../src/localization/diagnostics.py).
ID: `l4s_roy_14_v1_cam_diagnostics_seed42`.

Es un **diagnóstico**, no una nueva variante de entrenamiento ni una promesa de
mejora de IoU. Se motiva en la revisión de la galería `cam_v1`: mapas amplios,
puntos regularmente espaciados en LayerCAM intermedio de las CNN, mapas planos
en DeiT pese a predicciones positivas y descartes por clasificación en MiT.
Son observaciones de ocho imágenes, no estimaciones de frecuencia en toda val.

La auditoría lee los mapas y pseudomáscaras de las 363 imágenes de validación en
las 16 condiciones de la segunda ablación. Comprueba sus hashes, normalización,
umbral y regla de presencia. Guarda IoU, Dice, precisión y recall por muestra,
área real/predicha, mapas vacíos y descartes, con resúmenes por rama, condición y
fuente. Los recuentos de CAM vacío, descarte y pseudo vacía pueden solaparse.

Los probes de gradientes y la oclusión usan **las mismas ocho imágenes** en las
cuatro ramas: `l4s_validdata_115`, `l4s_validdata_169`, `point_0871`, `point_0910`,
`l4s_validdata_41`, `l4s_validdata_225`, `point_0924`, `point_0374`. Son la selección
previa seed42 por fuente/etiqueta de la galería; no se seleccionaron por IoU. No
representan las proporciones del conjunto. Las máscaras reales solo se abren
para evaluación y figuras de validación, nunca como entrada del clasificador.

### Qué mide

- **Antes de ReLU:** conserva el mapa firmado, contribuciones positivas y
  negativas y su cancelación. Distingue un mapa nulo, uno eliminado por ReLU y
  uno constante eliminado por min–max. Una predicción positiva no garantiza un
  CAM positivo. No cambia signos ni elimina filtros para fabricar una mejora.
- **Gradientes nativos:** guarda activaciones y gradientes completos de la capa,
  su magnitud espacial y masa por paridad de filas/columnas. En una cuadrícula
  par uniforme cada grupo tiene 0,25 de la masa. Concentrarse en un grupo es un
  indicio para revisar; no demuestra por sí solo un bug ni una causa. En DeiT
  conserva también activaciones y gradientes de los tokens prefijo separados.
- **Reproducción:** ambos métodos deben reproducir los mapas ya guardados de
  cada capa. Probabilidades: diferencia absoluta máxima 1e-6 y misma decisión;
  arrays: `atol=1e-6`, `rtol=1e-5`. Los errores se registran y una discrepancia
  fuera de tolerancia detiene la prueba. No se reutilizan modelos aleatorios
  como si fueran los checkpoints entrenados.
- **Oclusión:** recorre todas las posiciones de ventanas 16×16 y 32×32, con pasos
  8 y 16, respectivamente, incluyendo los bordes. Tapa simultáneamente los 14
  canales con la media o mediana de cada canal de esa imagen ya preprocesada;
  no vuelve a normalizar. No usa GT para elegir ventanas. Guarda el cambio
  firmado `logit_original - logit_ocluido`, cambio de probabilidad por ventana,
  rellenos y cobertura. El mapa muestra el promedio de ventanas superpuestas;
  no se umbraliza ni se convierte en pseudoetiqueta. La sensibilidad depende
  del relleno/tamaño y puede incluir efectos de entradas fuera de distribución.
  No demuestra causalidad por sí sola. Se inspira en el análisis de sensibilidad
  de [Zeiler y Fergus](https://cs.nyu.edu/~fergus/papers/zeilerECCV2014.pdf).

Las escalas espaciales y capas son las mismas de la segunda ablación. Los pesos
y buffers del modelo se verifican mediante hashes antes y después; no hay
optimizador. El test no se abre. No hay cambio de umbral ni elección automática
de una arquitectura o explicación ganadora.

### Preparar una copia nueva y ejecutar en el servidor

Desde la computadora local, crear una carpeta nueva de código y copiar:

```bash
(
  set -e
  cd /ruta/al/repositorio/TESIS-2
  ssh -J usuario_puente@servidor-puente.example.org usuario@servidor-calculo.example.org \
    'mkdir "$HOME/TESIS-2-cam-diagnostics"'
  rsync -avh --partial --exclude='__pycache__/' \
    -e 'ssh -J usuario_puente@servidor-puente.example.org' \
    src scripts configs tests docs requirements.txt \
    usuario@servidor-calculo.example.org:~/TESIS-2-cam-diagnostics/
)
```

Si la carpeta existe, el bloque se detiene; revisar antes de transferir otra
revisión. Se conservan `~/TESIS-2`, `~/TESIS-2-train-labels` y
`~/TESIS-2-cam-ablation`. La fuente debe ser la segunda ablación terminada, con
sus mapas, pseudomáscaras, calibraciones y `completed/comparison.json` intactos.

Abrir una sesión persistente desde la computadora local:

```bash
ssh -t -J usuario_puente@servidor-puente.example.org usuario@servidor-calculo.example.org \
  'tmux new-session -s tesis_diag -c "$HOME/TESIS-2-cam-diagnostics"'
```

Dentro del servidor:

```bash
bash scripts/run_cam_diagnostics.sh
```

Los valores por defecto son `~/TESIS-2` para datos/checkpoints y
`~/TESIS-2-cam-ablation/results/ablations/l4s_roy_14_v1_cam_methods_seed42` para los
resultados que se diagnostican. El entorno es `~/TESIS-2/.venv-ia/bin/python`,
configurable mediante `DIAG_PYTHON`; se respeta `CUDA_VISIBLE_DEVICES`.
Las pruebas técnicas corren antes del diagnóstico. La oclusión requiere numerosas
inferencias; su duración depende de la GPU. No es un nuevo entrenamiento.

Para desconectarse sin detenerlo: Ctrl+B, luego D. Para volver, desde local:

```bash
ssh -t -J usuario_puente@servidor-puente.example.org usuario@servidor-calculo.example.org \
  'tmux attach -t tesis_diag'
```

### Resultados y reanudación

La salida se crea en la copia nueva:

```text
results/diagnostics/l4s_roy_14_v1_cam_diagnostics_seed42/
    experiment.json       # protocolo, entorno, hashes de código/datos/checkpoints/fuentes
    implementation/       # código, configuración y pruebas usados
    completed/            # hashes por etapa terminada
    run.log
    RAMA/
        audit/per_sample.{csv,json}   # todas las condiciones y toda val
        model_integrity.json
        sample_NNN/
            probe/{original,intermediate}.npz
            probe/probe.json
            probe/native_maps.png
            occlusion/*.npz
            occlusion/occlusion.json
            occlusion/occlusion.png
    report/
        index.html
        summary.{csv,json}
        probes.csv
        occlusion.csv
```

Los probes guardan la cuadrícula sin interpolar, valores firmados, activaciones y
gradientes, además del mapa normalizado. Las figuras y la tabla comparan etapas
del procesamiento; no sustituyen las métricas finales de segmentación.

Para reanudar tras una interrupción, desde la carpeta nueva del servidor:

```bash
bash scripts/run_cam_diagnostics.sh \
  "$HOME/TESIS-2" \
  "$HOME/TESIS-2-cam-ablation/results/ablations/l4s_roy_14_v1_cam_methods_seed42" \
  --resume
```

Exige el mismo código/configuración, entorno, datos y fuentes. Conserva las etapas
terminadas verificadas; archiva una etapa incompleta con `.interrupted_FECHA`.
No ejecutar otra copia simultánea sobre la misma salida. Si ya sigue corriendo en
tmux, basta reconectarse: no usar `--resume` en paralelo.

Para descargar el diagnóstico terminado, desde local:

```bash
scp -r -J usuario_puente@servidor-puente.example.org \
  usuario@servidor-calculo.example.org:~/TESIS-2-cam-diagnostics/results/diagnostics/l4s_roy_14_v1_cam_diagnostics_seed42 \
  "$HOME/Downloads/"
```

Abrir `~/Downloads/l4s_roy_14_v1_cam_diagnostics_seed42/report/index.html`.
Descargar toda la carpeta, porque el HTML enlaza las figuras en sus subcarpetas.

## 10. Estandarización por fuente + balanceo de clases + selección de CAM

Experimento: `l4s_roy_14_v1_standardize_class_balance_seed42`.
Configuración: `configs/experiments/l4s_roy_14_v1/standardize_class_balance.json`.
Ejecutor: `src.pipeline.standardize_balance`.

Es una intervención conjunta sobre el entrenamiento. Compara los cuatro CAM del
experimento anterior con los mismos CAM obtenidos de clasificadores nuevos.
Después selecciona un CAM por rama en validación y entrena el mismo segmentador
con sus pseudoetiquetas. Los resultados anteriores se leen, nunca se sobrescriben.
No aplica la primera ablación de `train_gate=image_label`.

### Protocolo y alcance de la comparación

1. **Estandarización:** `x_normalizada = (x - media) / desviación`, por banda y por
   fuente (`landslide4sense`, `roy_l4s_pe`). Media y desviación poblacional se
   calculan sobre todos los píxeles de **train**, sin máscaras ni selección por
   etiqueta. Se congelan para clasificación, CAM y segmentación, tanto en train
   como en validación. No se reajustan por imagen ni se recortan valores. Una
   fuente desconocida, valores no finitos o una banda con desviación cero detienen
   la ejecución. Separar las fuentes evita mezclar directamente escalas distintas;
   no demuestra que sus unidades físicas sean equivalentes.
2. **Balanceo de clasificación:** peso por clase `N / (2 * N_clase)`, calculado con
   las etiquetas binarias de train. BCE ponderada solo al entrenar el clasificador,
   con media por lote; también se registra la BCE sin ponderar. El muestreo sigue
   siendo el barajado original, sin sobremuestreo ni pesos por fuente. Validación
   y selección del checkpoint mantienen la pérdida sin ponderar. No es balanceo
   de píxeles y no se cambia la pérdida del segmentador.
3. **Cuatro clasificadores:** inicialización nueva con la misma semilla 42 y
   presupuesto original; 14 canales, 128 × 128, 50 épocas en la configuración
   actual. El ejecutor hereda y comprueba los parámetros de los checkpoints
   originales, incluidos optimizador, lotes, umbral de clasificación y política
   de selección. No continúa entrenando los pesos antiguos.
4. **Cuatro condiciones CAM por clasificador:** Grad-CAM y LayerCAM, cada uno en
   capa original e intermedia, heredadas de la ablación anterior. Se conserva la
   misma cuadrícula de umbrales de validación. Se compara cada condición antes y
   después, tanto con su umbral calibrado como con el umbral fijo del Grad-CAM
   original anterior. En ViT son adaptaciones de atribución por gradientes sobre
   características espaciales; LayerCAM conserva la marca experimental.
5. **Selección de CAM:** mayor IoU macro sobre imágenes positivas de validación;
   en empate exacto gana la primera condición en el orden original. La elección
   y el umbral quedan guardados. El filtro de presencia sigue siendo la
   predicción del clasificador (`p >= 0.5`) también para las pseudoetiquetas train.
6. **Cuatro segmentadores:** una ejecución por rama, usando el CAM seleccionado.
   Misma variante DeepLabv3+, inicialización, pérdida, optimizador y presupuesto
   original para las cuatro ramas; cambia la fuente de las pseudoetiquetas.
   Comparación final de segmentación contra el baseline original, en validación.

Son cuatro entrenamientos de clasificación y cuatro de segmentación; generar
los 16 conjuntos de CAM de validación no requiere otros 16 entrenamientos.
La duración depende del servidor; esta implementación no presupone que termine
en un número concreto de horas.

La comparación de un mismo CAM mide el cambio conjunto de estandarización y
balanceo. La comparación final del segmentador incluye además selección de CAM
y nuevo preprocesamiento. No permite atribuir una ganancia a cada componente
por separado: para ello harían falta ablaciones adicionales. Como validación se
usa para elegir checkpoints, CAM y umbrales, estos resultados son de desarrollo;
no sustituyen la evaluación final en test ni prueban superioridad con una semilla.
El ejecutor no abre el manifiesto ni las imágenes de test. No carga máscaras
reales de train en ninguna etapa. Las máscaras reales de val solo se usan para
calibración/evaluación y selección del segmentador.

### Comprobación local realizada

El cálculo sobre las 4.365 imágenes train produjo estadísticas finitas con
desviación positiva en las 14 bandas de ambas fuentes: 3.799 imágenes L4S y
566 Roy. Las etiquetas suman 1.588 negativas y 2.777 positivas, con pesos
`[1.3743702770780857, 0.7859200576161325]` para clases `[0, 1]`.
El servidor vuelve a calcular y guardar estos parámetros sobre sus datos
verificados; no depende de los archivos temporales de la comprobación local.

### Copiar desde local y ejecutar en el servidor

Primera transferencia, **en la terminal local**:

```bash
cd /ruta/al/repositorio/TESIS-2
ssh -J usuario_puente@servidor-puente.example.org usuario@servidor-calculo.example.org \
  'mkdir "$HOME/TESIS-2-std-balance"'
rsync -av --exclude='__pycache__' \
  -e 'ssh -J usuario_puente@servidor-puente.example.org' \
  src scripts configs tests docs requirements.txt \
  usuario@servidor-calculo.example.org:~/TESIS-2-std-balance/
ssh -J usuario_puente@servidor-puente.example.org usuario@servidor-calculo.example.org
```

`mkdir` crea una copia nueva; si ya existe, comprobar si corresponde a una
ejecución iniciada y usar la reanudación. No volver a transferir código sobre una
copia que esté ejecutándose. No hace falta copiar el dataset ni los checkpoints.

Después de conectar, **en la terminal del servidor**:

```bash
cd ~/TESIS-2-std-balance
tmux new -s tesis_std_balance
bash scripts/run_standardize_balance.sh
```

El script usa por defecto:

- Datos y baseline: `~/TESIS-2` (`STD_ROOT`).
- Ablación CAM terminada:
  `~/TESIS-2-cam-ablation/results/ablations/l4s_roy_14_v1_cam_methods_seed42`
  (`STD_SOURCE_RUN`).
- Python existente: `~/TESIS-2/.venv-ia/bin/python` (`STD_PYTHON`).

Los nombres entre paréntesis permiten cambiar rutas mediante variables de
entorno. Se respeta `CUDA_VISIBLE_DEVICES`. El script primero ejecuta las pruebas
de esta variante; luego verifica referencias, datos y métricas antes de entrenar.
No instala ni cambia dependencias. Para dejarlo corriendo al desconectarse:
Ctrl+B, soltar, luego D. Para volver desde local:

```bash
ssh -t -J usuario_puente@servidor-puente.example.org usuario@servidor-calculo.example.org \
  'tmux attach -t tesis_std_balance'
```

Opcionalmente, `bash scripts/run_standardize_balance.sh --through localization`
termina después de entrenar clasificadores y comparar CAM. Después,
`bash scripts/run_standardize_balance.sh --resume` continúa con segmentación.
Sin esa opción se ejecuta todo automáticamente.

### Resultados y reanudación

La salida queda **en la copia nueva**:

```text
results/ablations/l4s_roy_14_v1_standardize_class_balance_seed42/
    experiment.json       # protocolo, hashes de datos, referencias, código y entorno
    implementation/       # copia del código, configuración y pruebas
    training_inputs/      # estadísticas por fuente/banda, pesos y hashes de imágenes train
    effective_configs/    # configuración efectiva de cada clasificador
    completed/            # comprobación de integridad por etapa
    run.log
    RAMA/
        classifier/       # best.pt, last.pt, historial y configuración
        CONDICION_CAM/
            config.json
            diagnostics.json
            maps_val/     # mapas raw, normalizados y nativos firmados
            calibration/  # umbral seleccionado y curva de sensibilidad
            pseudo_val/
            localization_val/
            calibration_fixed/
            pseudo_val_fixed/
            localization_val_fixed/
            maps_train/   # solo en la condición seleccionada
            pseudo_train/ # solo en la condición seleccionada
        segmenter/        # best.pt, last.pt, historial y configuración
        segmentation_val/
    report_localization/  # disponible antes de los segmentadores
        index.html
        comparison.csv
        comparison.json
        selection.json
    report/               # informe completo después de segmentación
        index.html
        comparison.csv
        comparison.json
        selection.json
```

El HTML compara F1 de clasificación e IoU de pseudoetiquetas/segmentación. El CSV
y JSON incluyen las métricas de tesis, matriz de confusión por sus conteos y
resultados por fuente, además del cambio respecto al resultado anterior.

Tras una interrupción, ejecutar **en el servidor, dentro de la copia nueva**:

```bash
bash scripts/run_standardize_balance.sh --resume
```

Se continúa desde la última época completa guardada en `last.pt`; también se
recupera una interrupción entre la última época y el registro de etapa terminada.
Las etapas terminadas se verifican y conservan. Una etapa incompleta de mapas o
informes se archiva con `.interrupted_FECHA` antes de regenerarse. La reanudación
exige el mismo código, configuración, referencias, datos y entorno. Un bloqueo
impide dos ejecuciones simultáneas en la misma salida.

Para descargar el informe completo, **desde local**:

```bash
mkdir -p "$HOME/Downloads/l4s_roy_14_v1_standardize_class_balance_seed42"
scp -r -J usuario_puente@servidor-puente.example.org \
  usuario@servidor-calculo.example.org:~/TESIS-2-std-balance/results/ablations/l4s_roy_14_v1_standardize_class_balance_seed42/report \
  "$HOME/Downloads/l4s_roy_14_v1_standardize_class_balance_seed42/"
```

Abrir `~/Downloads/l4s_roy_14_v1_standardize_class_balance_seed42/report/index.html`.
El informe es autónomo y contiene tablas; los mapas y checkpoints completos
quedan conservados en el servidor. Para revisar antes de terminar segmentación,
descargar `report_localization` en lugar de `report`.

## 11. Evaluación final de P1 y P4

Después de completar entrenamiento y selección en validación de P4, ejecutar
desde una copia de código separada de los directorios de los experimentos:

```bash
bash scripts/run_final_test.sh
```

Las variables `TEST_ROOT`, `TEST_VARIANT_RUN` y `TEST_PYTHON` permiten indicar la
raíz de datos/P1, la ejecución completa de P4 y el intérprete. Sus valores por
defecto están documentados en `scripts/run_final_test.sh`. El ejecutor comprueba
checkpoints y umbrales ya seleccionados y reutiliza informes históricos de P1
cuando están disponibles. No entrena modelos ni recalibra sobre prueba.

La salida se conserva en
`results/final_evaluations/l4s_roy_14_v1_standardize_class_balance_seed42_test_v1/`.
Para recuperar una interrupción con los mismos archivos de origen:

```bash
bash scripts/run_final_test.sh --resume
```

Los resultados de prueba de P1 ya habían sido observados. Esta evaluación se
interpreta con esa limitación, sin utilizarla para modificar parámetros.

## 12. Consolidación de las cuatro propuestas

El protocolo está en
[`complete_proposals.json`](../configs/experiments/l4s_roy_14_v1/complete_proposals.json).
Requiere las ejecuciones previas de P1, P2, la ablación CAM, P4 y la evaluación
final de la sección 11. Ejecutar desde otra copia de código, con una salida
separada de todas esas fuentes:

```bash
bash scripts/run_complete_proposals.sh
```

Las rutas pueden especificarse mediante `PROPOSAL_ROOT`, `PROPOSAL_LABEL_RUN`,
`PROPOSAL_CAM_RUN`, `PROPOSAL_VARIANT_RUN`, `PROPOSAL_PREVIOUS_TEST` y
`PROPOSAL_PYTHON`; ver sus valores por defecto en el script. El ejecutor conserva
los clasificadores, los segmentadores de P2 y las calibraciones anteriores.
Completa los segmentadores de P3 con el mismo presupuesto y la selección CAM de
validación, y consolida las evaluaciones de P1–P4. No debe confundirse con una
evaluación que solo carga pesos: puede entrenar los segmentadores pendientes de P3.

El informe queda en
`results/final_evaluations/l4s_roy_14_v1_all_proposals_seed42_v1/report/`, con
tablas CSV/JSON y `index.html`. La recuperación de una interrupción usa:

```bash
bash scripts/run_complete_proposals.sh --resume
```

Los hashes verifican que las fuentes y configuraciones no hayan cambiado. Para
reanudar una ejecución histórica debe conservarse su copia exacta de código,
dependencias y archivos de procedencia; una revisión nueva del repositorio no
sustituye esa copia. Las salidas completas, datos y pesos permanecen fuera de Git.
