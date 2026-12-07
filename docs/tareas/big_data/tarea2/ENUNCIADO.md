---
title: "Tarea 2 – Gradiente descendente y clasificación de texto a escala"
---

**Tarea #:** 2 (Machine learning 1. Especialización de Big Data y Analytics)

**Tema:** Optimización por gradiente descendente y clasificación de texto con datos reales a escala (TF‑IDF disperso, modelos lineales, árboles, LSTM)

**Fecha de entrega:** martes 15 de diciembre de 2026, 11:59 pm (hora de Colombia). Es la misma fecha de cierre de las dos competencias de Kaggle.

**Objetivo:** Derivar e implementar desde cero el algoritmo de gradiente descendente para encontrar los parámetros de una señal. Construir un pipeline de clasificación de texto sobre ~78.000 contratos públicos reales (SECOP II), sin fuga de información, con representaciones dispersas que escalen. Comparar con rigor modelos lineales, de árboles y redes recurrentes.

**Entrega:** En el mismo repositorio de la Tarea 1 debe existir una carpeta llamada **tarea 2**, que a su vez debe incluir una carpeta **doc** con este documento con todas las respuestas, interpretaciones y gráficos. También debe incluir una carpeta **src** con los notebooks y el código utilizado. El audio generado (punto 1.5) va en la carpeta **tarea 2**. La cuenta **jdramirez** debe seguir siendo colaboradora del proyecto. Antes de que termine el día de entrega, envíe un correo electrónico con el commit que desea que sea calificado y su **nombre de usuario en Kaggle**. Las entregas por otro medio tienen una reducción de 0,5 puntos.

**Reglas generales**

- Todo el trabajo se hace en Python. Donde dice **"sin librerías"**, solo puede usar `numpy`, `scipy.sparse` y `pandas`. No puede usar `scipy.optimize`, `sklearn`, `torch.autograd` ni equivalentes para ese punto. Después puede usar la librería para **verificar** su resultado.
- Fije la semilla (`random_state`, `np.random.seed`, `tf.random.set_seed`) para que sus resultados se puedan reproducir.
- Cada gráfico y cada tabla debe ir acompañado de una interpretación de 2 a 4 líneas. Un resultado sin interpretación vale la mitad.
- En Kaggle tiene **5 envíos por día** en cada competencia. Al final debe **seleccionar 2 envíos** para el leaderboard privado.

---

## 1. Gradiente descendente: descubrir la señal (30%)

Estaba en un parque de la ciudad y escuché un ruido constante. Tomé el celular y grabé el sonido, pero la grabación tiene **ruido** y solo cubre el intervalo $x \in [0, 4\pi)$. El objetivo es encontrar la señal y **extrapolarla** al intervalo $[4\pi, 20\pi)$.

**Competencia de Kaggle:** [*Descubrir senal sonido 2026*](https://www.kaggle.com/competitions/descubrir-senal-sonido-2026) (privada: entre con el enlace de invitación del correo del curso). Descargue `train.csv` (`example_id, x, TARGET`, donde `TARGET` es $y$) y `test.csv` (`example_id, x`). La métrica es **RMSE**.

Cualquier sonido cosenoidal tiene la forma

$$\hat{y} = a\cos(bx + c) + d$$

Nuestro error es el error cuadrático medio (LSE) sobre un lote de datos $B$:

$$L(a,b,c,d) = \frac{1}{|B|}\sum_{i\in B}\left(y_i - a\cos(bx_i + c) - d\right)^2$$

1.1. **Derive a mano** las derivadas parciales de $L$ con respecto a $a$, $b$, $c$ y $d$: ese vector es el **gradiente**. Escríbalas en el documento (LaTeX o foto legible) y muestre el paso a paso con la regla de la cadena.

1.2. **Implemente el algoritmo de gradiente descendente sin librerías**, que consiste en:

- Iniciar los valores de $a$, $b$, $c$ y $d$.
- Iterar por muchos *epochs* (muchas pasadas por los datos).
- En cada epoch, tomar muestras aleatorias (mini‑lotes), calcular el gradiente con las derivadas del punto 1.1 y ajustar los valores anteriores con el *learning rate*: $\theta \leftarrow \theta - \eta \,\nabla L$.
- Terminar cuando se alcanza el número de epochs.

> **Pista para iniciar los valores.** La función de error **no es convexa** en $b$: si inicia $b$ muy lejos del valor real, el algoritmo se queda atascado en un mínimo local. Use la gráfica de los datos: el **período** $T$ es la distancia entre dos picos y $b \approx 2\pi/T$; la amplitud es $a \approx (\max - \min)/2$; el nivel es $d \approx$ promedio de $y$. Si la pérdida se queda alta, pruebe con 3 o 4 valores distintos de $c$ entre $-\pi$ y $\pi$ y quédese con el de menor error.

1.3. Grafique los datos y la función aprendida en los epochs **10, 400, 1000 y 2000**, junto con una tabla de los valores de $a$, $b$, $c$ y $d$ en cada uno. Grafique también la curva de pérdida por epoch.

1.4. Pruebe **3 learning rates** distintos (uno muy pequeño, uno adecuado y uno muy grande) y muestre las 3 curvas de pérdida en una misma gráfica. ¿Qué pasa en cada caso?

1.5. **Extrapolación y audio.** Con los parámetros aprendidos, cree la señal por un periodo más largo de tiempo:

```python
long_s = [y_predict(a, b, c, d, xi) for xi in np.arange(4 * np.pi, 20 * np.pi, 0.001)]
```

Dibuje la señal y guárdela como audio con `scipy.io.wavfile.write("senal.wav", 44100, np.array(long_s, dtype=np.float32))`. Si su computador tiene audio, escúchela con `sounddevice.play(long_s)`. Adjunte el audio en el GitHub y envíe a Kaggle la predicción del archivo `test.csv` con el formato `example_id,TARGET`.

---

## 2. Clasificación de texto a escala: contratos públicos SECOP II (60%)

Colombia publica en [SECOP II](https://www.datos.gov.co/Estad-sticas-Nacionales/SECOP-II-Contratos-Electr-nicos/jbjy-vk9h) millones de contratos públicos. Cada contrato tiene un **objeto** en texto libre y un código de clasificación de bienes y servicios (UNSPSC). La entidad elige el código a mano y con frecuencia se equivoca. Un clasificador automático ayuda a auditar el gasto público y a detectar contratos mal clasificados.

**Competencia de Kaggle:** [*Clasificar contratos SECOP II 2026*](https://www.kaggle.com/competitions/clasificar-contratos-secop-ii-2026) (privada: entre con el enlace de invitación del correo del curso). Hay 54.729 contratos de entrenamiento y 23.456 de prueba, todos firmados en 2025, con **15 categorías** (segmentos UNSPSC):

| Columna | Descripción |
|---|---|
| `id` | identificador |
| `objeto` | objeto del contrato (texto libre; los números de 6 o más dígitos fueron reemplazados por `#`) |
| `tipo_de_contrato`, `modalidad_de_contratacion`, `orden`, `sector`, `departamento` | metadatos categóricos |
| `valor_del_contrato` | valor en pesos |
| `categoria` | **variable objetivo** (solo en train) |

La métrica de la competencia es el **F1 macro**: el promedio simple del F1 de cada clase. Las clases están desbalanceadas (`gestion_administrativa` tiene 3 veces más contratos que las demás). **Usted no tiene las etiquetas de test.** Separe un conjunto de validación estratificado (20%) de `train.csv` y úselo para comparar todos los modelos.

2.1. **Exploración (sin librerías de NLP).**

- Cuente los documentos, las palabras totales y las palabras únicas (vocabulario) antes y después de normalizar: minúsculas, quitar tildes y puntuación.
- Grafique la **ley de Zipf**: frecuencia contra rango en escala log‑log. ¿Qué porcentaje del vocabulario aparece una sola vez?
- Grafique la distribución de la longitud del objeto por categoría y la distribución de las clases.
- Cuente cuántos objetos están **duplicados o casi duplicados** dentro de train, es decir, iguales después de quitar números y puntuación. ¿Por qué los duplicados entre train y validación inflan la métrica? Decida qué hacer con ellos y justifíquelo.

2.2. **Stop words.** Identifique las palabras más frecuentes. Construya su lista de stop words combinando la lista de `nltk` en español con palabras propias del dominio que no aportan información ("prestar", "servicios", "contrato", "municipio"…). Para decidir cuáles agregar, use la información de cada palabra respecto a la categoría, no solo su frecuencia. Por ejemplo, compare la entropía de la distribución de categorías de los documentos que contienen la palabra. Muestre las 20 palabras más y menos informativas.

2.3. **TF‑IDF disperso sin librerías.** La matriz de términos densa de este conjunto ocupa más de **7 GB** en `float64` y no cabe en la RAM de un computador personal ni de Colab. Implemente TF‑IDF con `scipy.sparse.csr_matrix`:

- **Ajuste solo con train:** construya el vocabulario y el vector IDF con la partición de entrenamiento.
- $\text{TF}_{ij} = \dfrac{\#\text{ veces que la palabra } j \text{ aparece en el documento } i}{\#\text{ palabras del documento } i}$
- $\text{IDF}_j = \log\dfrac{1 + m}{1 + \#\text{documentos con la palabra } j} + 1$, donde $m$ es el número de documentos de entrenamiento.
- $\text{TFIDF} = \text{TF} \cdot \text{diag}(\text{IDF})$, normalizado por fila con norma L2.
- **Transforme validación y test** con el vocabulario y el IDF de train. Las palabras nuevas se ignoran.

Verifique que su matriz coincide con `TfidfVectorizer` de sklearn configurado de forma equivalente (diferencia máxima < $10^{-8}$). Reporte la memoria de su matriz dispersa y la de la densa equivalente, y la **densidad**: el porcentaje de celdas distintas de cero. Repita con unigramas + bigramas: ¿cómo cambian el tamaño del vocabulario y la memoria?

> En la versión anterior de esta tarea se calculaba el TF‑IDF con todos los datos antes de dividir. Aquí eso **no se acepta**: explique en sus palabras por qué es fuga de información.

2.4. **Modelos.** Entrene y compare como mínimo los siguientes modelos:

a. **Regresión logística** sobre su TF‑IDF. Ajuste `C` con validación cruzada y compare con y sin `class_weight="balanced"`.

b. **Random forest.** Un random forest sobre 90.000 columnas dispersas es lento y pierde información. Reduzca primero la dimensión con **SVD truncado** (`TruncatedSVD`, 100–300 componentes; es el análisis semántico latente, LSA) y entrene el bosque sobre esa representación. Relacione el SVD truncado con el PCA de la Tarea 1: ¿por qué aquí no se centra la matriz? ¿Cuánta varianza explican los componentes?

c. **LSTM o GRU bidireccional** con capa de *embedding* entrenada desde cero, como en el parcial. Justifique el tamaño del vocabulario y la longitud máxima de secuencia con lo encontrado en el punto 2.1. Use *early stopping* sobre validación y grafique las curvas de pérdida de train y validación.

Para cada modelo reporte: accuracy, **F1 macro**, precisión y recall por clase, matriz de confusión normalizada por fila, tiempo de entrenamiento y tiempo de predicción. Resuma todo en una tabla comparativa.

2.5. **Interpretación y análisis de errores.**

- Para la regresión logística, muestre las 10 palabras con mayor coeficiente en cada clase. ¿Tienen sentido?
- ¿Cuáles son los dos pares de clases que más se confunden? Muestre 10 contratos mal clasificados de esos pares y discuta si el error es del modelo o de la **etiqueta**: recuerde que la entidad elige el código a mano.
- ¿Qué clase es la más difícil y por qué?

2.6. **Metadatos.** Agregue al mejor modelo de texto las variables `tipo_de_contrato`, `modalidad_de_contratacion`, `orden`, `sector` y $\log(1+\text{valor})$. Use *one‑hot* disperso y concatene con `scipy.sparse.hstack`. ¿Cuánto mejora el F1 macro? ¿Es legítimo usar estas variables si el objetivo es clasificar un contrato en el momento en que se registra?

2.7. **Escalabilidad.** SECOP II tiene más de **5,7 millones** de contratos y no caben en memoria con su TF‑IDF.

- Implemente un entrenamiento **por bloques**: lea `train.csv` con `pd.read_csv(..., chunksize=5000)`, use `HashingVectorizer` (sin vocabulario, memoria constante) y `SGDClassifier(loss="log_loss")` con `partial_fit`. Compare su F1 macro y su memoria pico con el modelo del punto 2.4a.
- Haga una **curva de aprendizaje**: entrene la regresión logística con el 5%, 10%, 25%, 50% y 100% de train y grafique el F1 macro de validación y el tiempo de entrenamiento. ¿Vale la pena conseguir más datos?
- En máximo media página, describa cómo entrenaría y serviría este clasificador sobre los 5,7 millones de contratos, con una actualización diaria (por ejemplo con Spark MLlib o Dask). ¿Qué partes del pipeline son paralelizables?

2.8. **Kaggle.** Envíe a Kaggle las predicciones de **al menos 3 modelos distintos** con el formato `id,categoria`. En una tabla, compare el F1 macro de validación con el puntaje público de Kaggle. ¿Coinciden? Si no coinciden, ¿por qué? Seleccione sus 2 envíos finales y justifique la elección.

**Bono (+0,5 sobre la nota de la tarea, máximo 5,0):** use un modelo *transformer* preentrenado en español o multilingüe. Puede afinar (*fine‑tuning*) `dccuchile/bert-base-spanish-wwm-cased` o `distilbert-base-multilingual-cased`, o usar embeddings de `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` con una regresión logística. Compare con los modelos anteriores en F1 macro, tiempo y costo de cómputo. ¿La mejora justifica el costo?

---

## 3. Competencias de Kaggle (10%)

La nota se calcula con el **leaderboard privado** de cada competencia, de 5% cada una:

| Posición | Nota |
|---|---|
| Supera la línea base del profesor | 5,0 |
| Queda por debajo de la línea base pero supera el envío de ejemplo | 3,5 |
| Solo envía el ejemplo o no envía | 0 |

La línea base del profesor aparece en el leaderboard: para la señal es un coseno ajustado con gradiente descendente pero con pocas iteraciones (RMSE ≈ 0,70), y para SECOP es una regresión logística con TF‑IDF de unigramas. **Si su código no reproduce el puntaje que envió a Kaggle (±0,01), no recibe esta nota.**

---

## Rúbrica resumida

| Punto | Peso |
|---|---|
| 1. Gradiente descendente (derivadas, algoritmo, gráficas por epoch, learning rate, extrapolación y audio) | 30% |
| 2.1–2.3 Exploración, stop words y TF‑IDF disperso sin fuga | 20% |
| 2.4–2.5 Modelos, métricas e interpretación | 25% |
| 2.6–2.8 Metadatos, escalabilidad y Kaggle | 15% |
| 3. Leaderboard privado | 10% |

*Fuente de los datos:* «SECOP II – Contratos Electrónicos» (conjunto `jbjy-vk9h`), Agencia Nacional de Contratación Pública – Colombia Compra Eficiente, publicado en datos.gov.co (https://www.datos.gov.co/d/jbjy-vk9h), contratos firmados en 2025, consultado el 5 de diciembre de 2026. Licencia Creative Commons Atribución‑CompartirIgual 4.0 (CC BY‑SA 4.0): los archivos de la competencia son una obra derivada y se comparten con la misma licencia. Solo se incluyen columnas sin datos personales; los números de 6 o más dígitos del texto se reemplazaron por `#`. Uso académico.
