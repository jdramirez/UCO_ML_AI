---
title: "Tarea 2 – Gradiente descendente y clasificación de texto"
---

**Tarea #:** 2 (Machine learning 1. Especialización de Big Data y Analytics)

**Tema:** Optimización por gradiente descendente y clasificación de texto con datos reales (TF‑IDF, modelos lineales, árboles, LSTM)

**Fecha de entrega:** martes 15 de diciembre de 2026, 11:59 pm (hora de Colombia). Es la misma fecha de cierre de las dos competencias de Kaggle.

**Objetivo:** Derivar e implementar desde cero el algoritmo de gradiente descendente para encontrar los parámetros de una señal. Construir un pipeline de clasificación de texto sobre ~78.000 contratos públicos reales (SECOP II), sin fuga de información. Comparar con rigor modelos lineales, de árboles y redes recurrentes.

**Entrega:** En el mismo repositorio de la Tarea 1 debe existir una carpeta llamada **tarea 2**, que a su vez debe incluir una carpeta **doc** con este documento con todas las respuestas, interpretaciones y gráficos. También debe incluir una carpeta **src** con los notebooks y el código utilizado. El audio generado (punto 1.5) va en la carpeta **tarea 2**. La cuenta **jdramirez** debe seguir siendo colaboradora del proyecto. Antes de que termine el día de entrega, envíe un correo electrónico con el commit que desea que sea calificado y su **nombre de usuario en Kaggle**. Las entregas por otro medio tienen una reducción de 0,5 puntos.

**Reglas generales**

- Todo el trabajo se hace en Python. Donde dice **"sin librerías"**, solo puede usar `numpy`, `scipy.sparse` y `pandas`. No puede usar `scipy.optimize`, `sklearn`, `torch.autograd` ni equivalentes para ese punto. Después puede usar la librería para **verificar** su resultado.
- Fije la semilla (`random_state`, `np.random.seed`, `tf.random.set_seed`) para que sus resultados se puedan reproducir.
- Cada gráfico y cada tabla debe ir acompañado de una interpretación de 2 a 4 líneas. Un resultado sin interpretación vale la mitad.
- **Los resultados de los puntos 1 y 2 se envían a Kaggle.** En el punto 1 se hace un envío con su mejor modelo. En el punto 2 se hace **un envío por cada algoritmo** (regresión logística, random forest y LSTM/GRU). En el documento debe aparecer el puntaje público de cada envío. Un resultado sin envío en Kaggle no se califica.
- En Kaggle tiene **5 envíos por día** en cada competencia. Al final debe **seleccionar 2 envíos** para el leaderboard privado.

---

## 1. Gradiente descendente: descubrir la señal (20%)

Estaba en un parque de la ciudad y escuché un ruido constante. Tomé el celular y grabé el sonido, pero la grabación tiene **ruido** y solo cubre el intervalo $x \in [0, 4\pi)$. El objetivo es encontrar la señal y **extrapolarla** al intervalo $[4\pi, 20\pi)$.

**Competencia de Kaggle:** *Descubrir senal sonido 2026*. La competencia es restringida: para participar, únase con este enlace de invitación: <https://www.kaggle.com/t/ed77bc440d4349fdbdb04cfeea830726>. Descargue `train.csv` (`example_id, x, TARGET`, donde `TARGET` es $y$) y `test.csv` (`example_id, x`). La métrica es **RMSE**.

Cualquier sonido cosenoidal tiene la forma

$$\hat{y} = a\cos(bx + c) + d$$

Nuestro error es el error cuadrático medio (MSE) sobre un lote de datos $B$:

$$L(a,b,c,d) = \frac{1}{|B|}\sum_{i\in B}\left(y_i - a\cos(bx_i + c) - d\right)^2$$

1.1. **Derive la función de error y calcule el gradiente**, es decir, las derivadas parciales de $L$ con respecto a $a$, $b$, $c$ y $d$. Escríbalas en el documento.

> **Ojo: la función es cíclica.** Como el coseno se repite, la función de error **no es convexa**: tiene muchos mínimos locales y el gradiente descendente puede quedarse atascado en uno de ellos. El gradiente solo funciona bien en una región donde la función es convexa, cerca del mínimo correcto. Por eso, tome primero **la parte de los datos en que la función es convexa** (por ejemplo, un tramo corto de $x$ que cubra uno o dos ciclos), ajuste ahí los parámetros y use esos valores como punto de partida para entrenar con todos los datos.

1.2. **Implemente el algoritmo de gradiente descendente sin librerías**, que consiste en:

- Iniciar los valores de $a$, $b$, $c$ y $d$.
- Iterar por muchos *epochs* (muchas pasadas por los datos).
- En cada epoch, tomar muestras aleatorias (mini‑lotes), calcular el gradiente con las derivadas del punto 1.1 y ajustar los valores anteriores con el *learning rate*: $\theta \leftarrow \theta - \eta \,\nabla L$.
- Terminar cuando se alcanza el número de epochs.

> **Pista para iniciar los valores.** Si inicia $b$ muy lejos del valor real, el algoritmo se queda atascado en un mínimo local. Use la gráfica de los datos: el **período** $T$ es la distancia entre dos picos y $b \approx 2\pi/T$; la amplitud es $a \approx (\max - \min)/2$; el nivel es $d \approx$ promedio de $y$. Si la pérdida se queda alta, pruebe con 3 o 4 valores distintos de $c$ entre $-\pi$ y $\pi$ y quédese con el de menor error.

1.3. Grafique los datos y la función aprendida en los epochs **10, 400, 1000 y 2000**, junto con una tabla de los valores de $a$, $b$, $c$ y $d$ en cada uno. Grafique también la curva de pérdida por epoch.

1.4. Pruebe **3 learning rates** distintos (uno muy pequeño, uno adecuado y uno muy grande) y muestre las 3 curvas de pérdida en una misma gráfica. ¿Qué pasa en cada caso? Haga una tabla con el learning rate, los parámetros $a, b, c, d$ aprendidos y la pérdida final.

1.5. **Extrapolación y audio.** Con los parámetros aprendidos, cree la señal por un periodo más largo de tiempo:

```python
long_s = [y_predict(a, b, c, d, xi) for xi in np.arange(4 * np.pi, 20 * np.pi, 0.001)]
```

Dibuje la señal y guárdela como audio con `scipy.io.wavfile.write("senal.wav", 44100, np.array(long_s, dtype=np.float32))`. Si su computador tiene audio, escúchela con `sounddevice.play(long_s)`. Adjunte el audio en el GitHub y envíe a Kaggle la predicción de `test.csv` de su mejor modelo con el formato `example_id,TARGET`. Muestre una captura del leaderboard con su puntaje.

---

## 2. Clasificación de texto: contratos públicos SECOP II (60%)

Colombia publica en [SECOP II](https://www.datos.gov.co/Estad-sticas-Nacionales/SECOP-II-Contratos-Electr-nicos/jbjy-vk9h) millones de contratos públicos. Cada contrato tiene un **objeto** en texto libre y un código de clasificación de bienes y servicios (UNSPSC). La entidad elige el código a mano y con frecuencia se equivoca. Un clasificador automático ayuda a auditar el gasto público y a detectar contratos mal clasificados.

**Competencia de Kaggle:** *Clasificar contratos SECOP II 2026*. La competencia es restringida: para participar, únase con este enlace de invitación: <https://www.kaggle.com/t/8c0bec55d0b2424aa2cccf0961d68362>. Hay 54.729 contratos de entrenamiento y 23.456 de prueba, todos firmados en 2025, con **15 categorías** (segmentos UNSPSC):

| Columna | Descripción |
|---|---|
| `id` | identificador |
| `objeto` | objeto del contrato (texto libre; los números de 6 o más dígitos fueron reemplazados por `#`) |
| `tipo_de_contrato`, `modalidad_de_contratacion`, `orden`, `sector`, `departamento` | metadatos categóricos |
| `valor_del_contrato` | valor en pesos |
| `categoria` | **variable objetivo** (solo en train) |

La métrica de la competencia es el **F1 macro**: el promedio simple del F1 de cada clase. Las clases están desbalanceadas (`gestion_administrativa` tiene 3 veces más contratos que las demás). **Usted no tiene las etiquetas de test.** Separe un conjunto de validación estratificado (20%) de `train.csv` y úselo para comparar todos los modelos.

2.1. **Exploración.** En este punto puede usar las librerías que quiera (`pandas`, `nltk`, `spacy`, `matplotlib`, `seaborn`, etc.).

- Cuente los documentos, las palabras totales y las palabras únicas (vocabulario) antes y después de normalizar: minúsculas, quitar tildes y puntuación.
- **Ley de Zipf.** En cualquier idioma, unas pocas palabras se usan muchísimo ("de", "la", "y") y la gran mayoría se usan muy poco. La ley de Zipf describe ese patrón: si ordena las palabras de la más frecuente a la menos frecuente, la palabra en la posición $r$ (su **rango**) aparece aproximadamente $f(r) \approx C / r$ veces, donde $C$ es la frecuencia de la palabra más común. Es decir, la segunda palabra aparece más o menos la mitad de veces que la primera, la tercera un tercio, la décima un décimo, y así sucesivamente. Si se toma logaritmo a ambos lados, $\log f(r) \approx \log C - \log r$: en una gráfica con **ambos ejes en escala logarítmica**, los puntos forman casi una **línea recta con pendiente cercana a $-1$**.

  Haga la gráfica de frecuencia contra rango en escala log‑log, ajuste la recta y reporte la pendiente. ¿Se cumple la ley en estos contratos? ¿En qué parte de la gráfica se aleja de la recta?

  > **Pista.** Normalice los textos, sepárelos en palabras y cuente cuántas veces aparece cada una en todo el conjunto, por ejemplo con `collections.Counter` o con `pd.Series(palabras).value_counts()`, que ya las devuelve ordenadas de mayor a menor. El rango es la posición en esa lista: `rango = np.arange(1, len(frecuencias) + 1)`. Grafique con `plt.loglog(rango, frecuencias)` y obtenga la pendiente con `np.polyfit(np.log(rango), np.log(frecuencias), 1)`.
- ¿Qué porcentaje de las palabras del vocabulario aparece **una sola vez** en todo el conjunto? Estas palabras se llaman *hapax*. Dé 10 ejemplos y comente qué son (errores de digitación, nombres propios, códigos…) y qué implica esto para el tamaño del vocabulario de los modelos.
- Grafique la distribución de la longitud del objeto por categoría y la distribución de las clases.
- Cuente cuántos objetos están **duplicados o casi duplicados** dentro de train, es decir, iguales después de quitar números y puntuación. ¿Por qué los duplicados entre train y validación inflan la métrica? Decida qué hacer con ellos y justifíquelo.

2.2. **Stop words.** Identifique las palabras más frecuentes. Construya su lista de stop words combinando la lista de `nltk` en español con palabras propias del dominio que no aportan información ("prestar", "servicios", "contrato", "municipio"…). Para decidir cuáles agregar, use la información de cada palabra respecto a la categoría, no solo su frecuencia. Por ejemplo, compare la entropía de la distribución de categorías de los documentos que contienen la palabra. Muestre las 20 palabras más y menos informativas.

2.3. **TF‑IDF sin librerías.** Tome una **muestra de 2.000 contratos** de su partición de entrenamiento e implemente TF‑IDF solo con `numpy` y `pandas`:

- Construya el vocabulario y el vector IDF con la muestra.
- $\text{TF}_{ij} = \dfrac{\#\text{ veces que la palabra } j \text{ aparece en el documento } i}{\#\text{ palabras del documento } i}$
- $\text{IDF}_j = \log\dfrac{1 + m}{1 + \#\text{documentos con la palabra } j} + 1$, donde $m$ es el número de documentos de la muestra.
- $\text{TFIDF} = \text{TF} \cdot \text{diag}(\text{IDF})$, normalizado por fila con norma L2.

Verifique que su matriz coincide con `TfidfVectorizer` de sklearn configurado de forma equivalente (diferencia máxima < $10^{-8}$). Muestre las 10 palabras con mayor TF‑IDF de 3 contratos y comente si describen bien el contrato.

> En la versión anterior de esta tarea se calculaba el TF‑IDF con todos los datos antes de dividir. Aquí eso **no se acepta**: explique en sus palabras por qué es fuga de información.

2.4. **Modelos.** En este punto **sí puede usar librerías** (`sklearn`, `keras`, etc.) y debe trabajar con una **muestra de textos más grande** que la del punto 2.3: idealmente toda la partición de entrenamiento.

- Construya el TF‑IDF con `TfidfVectorizer` de sklearn, **ajustado solo con la partición de entrenamiento** y aplicado después a validación y test.
- Use los parámetros `min_df` y `max_df` para **reducir el número de palabras del vocabulario**. `min_df` elimina las palabras que aparecen en muy pocos documentos (por ejemplo, `min_df=3`). `max_df` elimina las que aparecen en casi todos (por ejemplo, `max_df=0.5`). Reporte el tamaño del vocabulario antes y después de aplicarlos, y explique cómo los eligió.

Entrene y compare como mínimo los siguientes modelos:

a. **Regresión logística** sobre TF‑IDF. Ajuste `C` con validación cruzada y compare con y sin `class_weight="balanced"`.

b. **Random forest.** Un random forest sobre miles de columnas dispersas es lento y pierde información. Reduzca primero la dimensión con **SVD truncado** (`TruncatedSVD`, 100–300 componentes; es el análisis semántico latente, LSA) y entrene el bosque sobre esa representación. Relacione el SVD truncado con el PCA de la Tarea 1: ¿por qué aquí no se centra la matriz? ¿Cuánta varianza explican los componentes?

c. **LSTM o GRU bidireccional** con capa de *embedding* entrenada desde cero, como en el parcial. Justifique el tamaño del vocabulario y la longitud máxima de secuencia con lo encontrado en el punto 2.1. Use *early stopping* sobre validación y grafique las curvas de pérdida de train y validación.

Para cada modelo reporte: accuracy, **F1 macro**, precisión y recall por clase, matriz de confusión normalizada por fila, tiempo de entrenamiento y tiempo de predicción. **Envíe a Kaggle la predicción de `test.csv` de cada algoritmo.** Resuma todo en una tabla comparativa que incluya el F1 macro público de Kaggle.

2.5. **Interpretación y análisis de errores.**

- Para la regresión logística, muestre las 10 palabras con mayor coeficiente en cada clase. ¿Tienen sentido?
- ¿Cuáles son los dos pares de clases que más se confunden? Muestre 10 contratos mal clasificados de esos pares y discuta si el error es del modelo o de la **etiqueta**: recuerde que la entidad elige el código a mano.
- ¿Qué clase es la más difícil y por qué?

2.6. **Kaggle.** Debe haber en Kaggle **un envío por cada algoritmo** (regresión logística, random forest y LSTM/GRU), con el formato `id,categoria`. En una tabla, compare el F1 macro de validación de cada algoritmo con su puntaje público de Kaggle. ¿Coinciden? Si no coinciden, ¿por qué? Seleccione sus 2 envíos finales y justifique la elección.


---

## 3. Competencias de Kaggle (20%)

La nota se calcula con el **leaderboard privado** de cada competencia, 10% cada una. **El envío con el máximo puntaje recibe 5,0** y los demás reciben una nota proporcional a ese máximo:

| Competencia | Nota |
|---|---|
| Señal (RMSE, menor es mejor) | $5{,}0 \times \dfrac{\text{mejor RMSE del curso}}{\text{su RMSE}}$ |
| SECOP II (F1 macro, mayor es mejor) | $5{,}0 \times \dfrac{\text{su F1 macro}}{\text{mejor F1 macro del curso}}$ |

Quien no envía, o solo envía el archivo de ejemplo, saca 0 en esa competencia.

Como referencia, la línea base del profesor aparece en el leaderboard: para la señal es un coseno ajustado con gradiente descendente pero con pocas iteraciones (RMSE ≈ 0,70), y para SECOP es una regresión logística con TF‑IDF de unigramas. **Si su código no reproduce el puntaje que envió a Kaggle (±0,01), no recibe esta nota.**

---

## Rúbrica resumida

| Punto | Peso |
|---|---|
| 1. Gradiente descendente (derivadas, algoritmo, gráficas por epoch, learning rate, extrapolación, audio y envío a Kaggle) | 20% |
| 2.1–2.3 Exploración, stop words y TF‑IDF sin librerías | 20% |
| 2.4–2.5 Modelos, métricas e interpretación | 25% |
| 2.6 Envíos a Kaggle | 15% |
| 3. Leaderboard privado (proporcional al mejor puntaje del curso) | 20% |

*Fuente de los datos:* «SECOP II – Contratos Electrónicos» (conjunto `jbjy-vk9h`), Agencia Nacional de Contratación Pública – Colombia Compra Eficiente, publicado en datos.gov.co (https://www.datos.gov.co/d/jbjy-vk9h), contratos firmados en 2025, consultado el 5 de diciembre de 2026. Licencia Creative Commons Atribución‑CompartirIgual 4.0 (CC BY‑SA 4.0): los archivos de la competencia son una obra derivada y se comparten con la misma licencia. Solo se incluyen columnas sin datos personales; los números de 6 o más dígitos del texto se reemplazaron por `#`. Uso académico.
