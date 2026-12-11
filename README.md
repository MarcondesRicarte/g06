# g06 – CafeSano-IA: detección de enfermedades en hojas de café con YOLO y asistente RAG

| | |
|---|---|
| **Grupo** | g06 |
| **Integrantes** | Walter Saucedo Vega (`wsaucedov`) |
| **Cliente** | Cooperativa Agraria Cafetalera "Alto Mayo Verde" (ficticia), Moyobamba, San Martín. Usuario: técnico extensionista |
| **Modalidad** | imagen + texto (multimodal: detector visual y capa LLM con RAG) |
| **Estado** | CP1 ☑ · CP2 ☐ · Artículo ☐ · CP3 ☐ · CP4 ☐ · Final ☐ |

---

## 1. Problema y cliente (CP1)

**Problema.** La **roya amarilla del cafeto** (*Hemileia vastatrix*) es la enfermedad del café que más daño causa en el Perú. Según el SENASA, en una campaña reciente su incidencia estuvo entre 32 % y 70 % (RIVAR, 2025). El café peruano lo producen sobre todo pequeños productores: más de 220 000 en quince regiones. Hoy el diagnóstico es **visual y manual**: depende de la experiencia del técnico, suele llegar tarde, cuando la severidad ya es alta, y no deja un registro trazable. Además, la recomendación de manejo no siempre sigue los manuales oficiales del INIA y del SENASA.

**Cliente.** Es una cooperativa ficticia del Alto Mayo (San Martín), con unos 300 socios y 4 técnicos de campo.
- **Usuario principal:** el técnico extensionista, que fotografía hojas en la finca y debe emitir un diagnóstico y una recomendación.
- **Usuario secundario:** el productor, que recibe el informe en lenguaje sencillo.

**Proceso actual.** El técnico revisa la parcela a simple vista, estima la severidad según su experiencia y recomienda un tratamiento de memoria o con un manual impreso.

**Evidencia inicial.** *[Pendiente: entrevista breve a un técnico o productor cafetalero: cómo detecta hoy la roya, cuánto tarda y qué consulta para recomendar. Indicar fecha y rol, sin datos personales.]*

**Por qué importa.** Un diagnóstico más temprano y uniforme ayuda a reducir las pérdidas. Si el informe se basa en los manuales oficiales, la recomendación es trazable. La decisión final siempre la toma el técnico.

**Solución propuesta.** Foto de la hoja → **detector YOLO ajustado** (cajas, clase y confianza) → conteo y severidad aproximada → **RAG** sobre los manuales del INIA y el SENASA → informe técnico en español con las fuentes citadas, en una app de Gradio.

**Métricas de éxito**
- **Detector:** mAP@0,5, mAP@0,5:0,95 y F1 por clase, sobre una partición de prueba sin fuga, comparados con la línea base.
- **Generalización local:** sensibilidad y especificidad para "roya" frente a "sana" en hojas de Saposoa (San Martín).
- **RAG:** fidelidad y relevancia de las respuestas (RAGAS o rúbrica manual), sobre unas 30 preguntas.
- **Uso:** una prueba de tarea con al menos un técnico o productor.

### PEAS

| Componente | Descripción |
|---|---|
| **Desempeño (P)** | mAP y F1 por clase del detector; sensibilidad para roya en hojas locales; fidelidad y relevancia del informe RAG; latencia por consulta |
| **Entorno (E)** | Fincas de café arábica de San Martín; fotos de hojas tomadas con celular, con luz y fondo variables; manuales técnicos oficiales |
| **Actuadores (A)** | Imagen anotada con cajas, conteo de lesiones y severidad aproximada; informe técnico con recomendación de manejo y fuentes citadas |
| **Sensores (S)** | Cámara del celular (foto de la hoja); consulta textual del técnico; corpus recuperado de los manuales |

**Alcance.** Sí se implementa: ajuste fino de YOLO, línea base, prueba externa con hojas de San Martín, RAG y app en Gradio. No se implementa: app móvil nativa, uso sin conexión, broca del fruto ni recomendaciones de dosis de agroquímicos sin revisión de un técnico.

---

## 2. Artículo científico base (CP1, validado por el profesor)

**Referencia.** Fragoso, J., Silva, C., Paixão, T., Alvarez, A. B., Castro Júnior, O., Florez, R., Palomino-Quispe, F., Savian, L. G. y Trazzi, P. A. (2025). *Coffee-Leaf Diseases and Pests Detection Based on YOLO Models*. **Applied Sciences**, 15(9), 5040. https://doi.org/10.3390/app15095040

**Idea central.** El artículo compara 16 detectores YOLO: las variantes v8, v9, v10 y v11 en tamaños n, s, m y l. Todos parten de pesos preentrenados en COCO y se ajustan sobre **BRACOL**, re-anotado por expertos con cajas delimitadoras: 8 226 anotaciones en las clases roya, phoma, minador y cercospora. El mejor resultado fue el de **YOLOv8s**, con un mAP de 54,5 % y un recall de 93 %, entrenado en una GPU de laptop RTX 3050.

**Qué se reproduce o adapta**
- **Se reproduce:** el ajuste fino de YOLOv8s y de YOLO11n con Ultralytics sobre el BRACOL re-anotado, con las mismas métricas.
- **Se adapta:**
  1. La partición se hace **por hoja**, para evitar la fuga entre recortes de una misma hoja. El artículo usa una partición aleatoria estratificada.
  2. Se agrega una **validación externa** con hojas de Saposoa (San Martín).
  3. Se agrega una **capa RAG**, que el artículo no tiene.

**Modelo preentrenado.** YOLOv8s (unos 11,2 M de parámetros) y YOLO11n (unos 2,6 M), de Ultralytics, preentrenados en COCO, con licencia AGPL-3.0. Es la misma familia del artículo. El **LLM** es Qwen2.5-7B-Instruct en 4 bits con Ollama (Apache-2.0); la alternativa es Llama 3.1 8B por el nivel gratuito de Groq.

**Viabilidad técnica (estimada; se medirá en el CP2)**

| Aspecto | Estimación |
|---|---|
| Entorno | Google Colab con GPU T4 (16 GB); respaldo: Kaggle Notebooks |
| Parámetros entrenados | Unos 11,2 M (YOLOv8s, ajuste completo) o unos 2,6 M (YOLO11n) |
| Memoria de GPU | Entre 4 y 6 GB con imágenes de 640 px y lote de 16 |
| Tiempo | Entre 1 y 2 h por modelo, con hasta 100 épocas y *early stopping* |
| Datos | Unas 1 200 imágenes de entrenamiento, 350 de validación y 175 de prueba (partición 70/20/10 por hoja) |
| Si faltan recursos | YOLO11n, imágenes de 512 px, `freeze=10`, subconjunto de datos y AMP. Plan alternativo: clasificación con YOLO11n-cls |

**Trabajo relacionado.** Mondal, S. *Vision Meets Language: A RAG-Augmented YOLOv8 Framework for Coffee Disease Diagnosis and Farmer Assistance*. arXiv:2505.21544. Es un preprint y no evalúa el RAG de forma cuantitativa.

---

## 3. Datos (CP2)

> Avance del CP1: fuentes identificadas. La limpieza y las particiones se entregan en el CP2. Los datasets completos no se versionan; ver `data/README.md`.

| Dataset | Uso | Fuente / licencia | Volumen | Etiquetas |
|---|---|---|---|---|
| BRACOL re-anotado | Entrenamiento, validación y prueba | [Kaggle](https://www.kaggle.com/datasets/jonatanfragoso/bracol-for-yolov8-detection) · licencia por confirmar | 1 747 imágenes · 8 226 cajas | roya 6 013, phoma 1 671, minador 341, cercospora 201 |
| Hojas de café de Saposoa | Solo prueba externa | [Mendeley, DOI 10.17632/mfpxg4y65r.2](https://doi.org/10.17632/mfpxg4y65r.2) · CC BY 4.0 | 1 500 imágenes | sana, roya y ojo de gallo (500 por clase) |
| Corpus RAG | Recuperación (no se usa para entrenar) | Manuales del INIA y el SENASA (públicos) | — | — |

**Riesgos.** Desbalance de clases, con pocas cajas de cercospora y minador; brecha de dominio entre Brasil y San Martín; la clase ojo de gallo no aparece en BRACOL, así que se trata como fuera de distribución.

## 4. Línea base (CP2)

> Plan del CP1. Los resultados se entregan en el CP2.

| Modelo | mAP@0,5 | mAP@0,5:0,95 | Observaciones |
|---|---|---|---|
| YOLO-World-s zero-shot (sin ajuste) | — | — | Vocabulario abierto, con prompts por clase |
| YOLO11n por defecto, pocas épocas | — | — | Referencia mínima |
| *Referencia del artículo: YOLOv8s* | *54,5 % (mAP reportado)* | — | *No es comparable: la partición es distinta* |

## 5. Mejora sobre la línea base (CP3)

Ajuste fino completo de YOLOv8s y YOLO11n sobre BRACOL con la partición por hoja. Los detalles irán en `docs/experiments.md`.

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)

```
usuario (foto) → app/ (Gradio) → detector YOLO ajustado → consulta (clase, conteo, severidad)
               → recuperador RAG (multilingual-e5-small + FAISS, manuales INIA/SENASA)
               → LLM (Qwen2.5-7B-Instruct) → informe con fuentes citadas
```

## 7. Resultados, riesgos y limitaciones (Final)

*Pendiente.*

## 8. Cómo ejecutar

*Pendiente (CP2 en adelante).*

## 9. Informe final (Final)

*Pendiente.*

## 10. Créditos y licencias

- Ultralytics YOLO: AGPL-3.0
- Qwen2.5: Apache-2.0
- BRACOL re-anotado (Fragoso et al., 2025): licencia por confirmar en Kaggle
- Coffee leaf dataset by phytosanitary class (Saposoa): CC BY 4.0
- Manuales del INIA y el SENASA: documentos públicos, citados como fuente del corpus

## 11. Bitácora de entregas

| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | `<#1>` | `cp1` | 06/12/2026 |
| CP2 | | `cp2` | |
| CP3 | | `cp3` | |
| CP4 | | `cp4` | |
| Final | | `final` | |
