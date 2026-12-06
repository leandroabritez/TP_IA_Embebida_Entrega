# TP IA Embebida - CIFAR-100

**Alumno:** Leandro A Britez

**Carrera:** CEIA

**Entrega parcial - Niveles Bronce y Oro**

El objetivo del trabajo es reducir un modelo de clasificación de CIFAR-100 para que pueda ejecutarse en un ESP32-S3, respetando las restricciones de memoria, cantidad de operaciones y precisión definidas por la cátedra.

## Pruebas realizadas

Comencé trabajando sobre una ResNet-20, más pequeña que la ResNet-56 original. Primero probé un entrenamiento convencional y después knowledge distillation, utilizando el modelo de la cátedra como referencia.

En ambos casos conseguí reducir bastante el tamaño y las operaciones, pero no alcancé el 63 % de accuracy INT8 necesario para Bronce. También probé aumentar ligeramente los canales de la red, aunque no mejoró los resultados.

Como los niveles se evalúan de manera independiente, decidí probar con Oro.

Para eso utilicé una red con convoluciones depthwise separables (DWS), que permiten trabajar con muchos menos parámetros y operaciones. La entrené sobre CIFAR-100 y obtuve un resultado cercano al mínimo requerido.

También hice una prueba reemplazando ReLU por ReLU6, para ver si mejoraba la cuantización. En este caso la precisión fue menor, así que mantuve la versión original.

Después volví a Bronce con la misma ResNet-20 de canales (10, 20, 40) y knowledge distillation desde la ResNet-56 de la cátedra. Comparé nuevas corridas de entrenamiento usando solo el conjunto de validación, elegí una única candidata y la evalué una sola vez con el evaluador oficial.

## Resultado actual

Los dos modelos alcanzaron su nivel utilizando el evaluador proporcionado por la cátedra.

| Métrica | Bronce (`bronce.onnx`) | Oro (`oro.onnx`) |
|---|---:|---:|
| Arquitectura | ResNet-20 (10, 20, 40) con KD | DWS con ReLU |
| Accuracy INT8 | 63,30 % | 52,26 % |
| Tamaño ESP-DL | 152.944 bytes | 39.792 bytes |
| MACs | 16.050.080 | 1.035.776 |
| Pico de activaciones | 30.720 bytes | 15.360 bytes |

## Cómo ejecutarlo

Abrir `TP_IA_Embebida.ipynb` en Google Colab y ejecutar las celdas con CPU.

El notebook descarga los archivos necesarios de la cátedra y evalúa `oro.onnx` y `bronce.onnx`, incluidos en este repositorio. No hace falta volver a entrenar para comprobar los resultados.

El código utilizado para construir y entrenar los dos modelos también queda incluido como referencia para reproducir el procedimiento.

Esta es una entrega parcial. Por el momento, los niveles alcanzados son Bronce y Oro.
