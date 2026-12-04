# TP IA Embebida — Compresión de CIFAR-100

El trabajo propone llevar un clasificador de CIFAR-100 a un ESP32-S3 con recursos limitados, tomando como referencia la ResNet-56 de FIUBA. Esta entrega parcial acredita **Oro** con una red depthwise separable (DWS).

## Recorrido

Comencé por Bronce con ResNet-20 (10,20,40), reutilizando el constructor oficial. Primero entrené con entropía cruzada; después probé knowledge distillation con la ResNet-56 oficial como profesor congelado (alpha 0,9, temperatura 4). Ambos cumplieron recursos, pero sus accuracies INT8 oficiales quedaron por debajo del 63 % requerido. Una ampliación a (10,20,42) empeoró la validación y se descartó sin ejecutar test.

Decidí explorar Oro como un nivel independiente. Elegí bloques DWS de la cátedra: stem de 12 canales, etapas 24×2→48×2→64×2, resolución 32→16→8→4, pooling global y 100 salidas. Entrené sin destilación durante 200 épocas con SGD/Nesterov, OneCycleLR, batch 128, crop/flip y semilla 2026. Seleccioné el mejor checkpoint por validación, en la época 196.

Para estudiar la caída por cuantización comparé ReLU con ReLU6, conservando la receta. ReLU6 bajó float val de 55,18 % a 53,44 % e INT8 val de 52,34 % a 50,60 %; la caída siguió en 2,84 puntos y el archivo creció. Cerré esa prueba como resultado negativo y seleccioné ReLU por validación.

| Experimento | INT8 val | INT8 test oficial | ESP-DL |
|---|---:|---:|---:|
| ResNet-20 CE | 63,78 % | 62,85 % | 152256 B |
| ResNet-20 KD | 64,16 % | 62,91 % | 150896 B |
| DWS ReLU | 52,34 % | **52,26 %** | **39792 B** |
| DWS ReLU6 | 50,60 % | No evaluado | 55216 B |

La DWS ReLU obtuvo **54,92 % float test**, **1035776 MACs** y **15360 bytes de pico**. El evaluador de FIUBA informó `['Oro']`: cumple INT8 ≥52 %, ESP-DL ≤65536 B, MACs ≤2000000 y pico ≤16384 B. Test se utilizó para cerrar la evaluación, no para ajustar el entrenamiento. Bronce y Plata no están acreditados.

## Ejecución

Para evaluar el modelo sin entrenar:

1. Abrir `TP_IA_Embebida.ipynb` en un Colab limpio con runtime **CPU**. El notebook descarga `oro.onnx` del repositorio público si no está presente.
2. Configurar `EVALUAR_ENTREGA=True` y `REPRODUCIR_ENTRENAMIENTO=False`.
3. Ejecutar las secciones **1, 2 y 7**. El resultado queda en `salidas/evaluacion_oro.json`; el evaluador muestra las métricas y los niveles alcanzados.

Las secciones 3 a 6 corresponden solo a la reproducción del entrenamiento y pueden omitirse. Para entrenar se usa GPU, `REPRODUCIR_ENTRENAMIENTO=True` y `EVALUAR_ENTREGA=False`, ejecutando las secciones 1 a 6. Ambas opciones comienzan desactivadas.

El notebook obtiene fuentes y dependencias públicas del [TP oficial de FIUBA](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida/tree/b576e1820270877fabf495a3f7b81fb3b6e72a6a/evaluaciones/tp_cifar100), fijadas al commit `b576e1820270877fabf495a3f7b81fb3b6e72a6a`. Prepara Python 3.11.14 aislado con uv 0.9.11 y el `pyproject.toml`/`uv.lock` oficial: no hace falta mantener otro listado de dependencias. En la evaluación acreditada se usaron PyTorch 2.15.0, ONNX 1.23.2, ONNX Runtime 1.32.0 y esp-ppq 1.2.10. Las curvas usan Matplotlib del kernel de Colab. Se necesita internet y la primera instalación puede descargar varios GB.

Los scripts académicos se utilizan sin cambios. El entrenamiento adapta su carga para no utilizar test, valida en float32 cada época y exporta el mejor checkpoint. Las reproducciones quedan en `salidas/` y no reemplazan `oro.onnx`; otro hardware puede producir resultados distintos.

La sección final ejecuta el evaluador original sobre el archivo entregado:

```bash
.trabajo/entorno/.venv/bin/python .trabajo/fiuba/evaluar.py oro.onnx --device cpu --n-test 10000 --json salidas/evaluacion_oro.json --espdl salidas/oro.espdl
```

Este comando corresponde a la carpeta de trabajo después de preparar el entorno. La calibración permanece fija en 512 imágenes de validación.

SHA-256 de `oro.onnx`, copiado sin reexportar del modelo acreditado:

```text
e47e573a9e1ae3e0746c9c2c97f975b86e2d4d414fa181d784a15d76602556ad
```
