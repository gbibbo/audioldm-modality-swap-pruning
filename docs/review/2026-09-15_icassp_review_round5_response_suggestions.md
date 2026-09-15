# Quinta revisión ICASSP (borderline 3/5) — qué se puede responder con lo que ya existe en el repo

**Fecha:** 2026-09-15 (MVD). **Manuscrito de referencia:** Draft 17 (`icassp/icassp_operating_point.tex`, la
"clarity revision" entregada por Gabriel el 2026-09-15; título *Post-Pruning Recovery in Text-to-Audio Diffusion
Depends on the Inference Setting*; 4 páginas de contenido + página 5 solo de referencias).
**Destinatario:** el editor del draft. **Regla de este documento:** cada número lleva su artefacto congelado; nada
aquí proviene de un experimento nuevo. Intervalos = bootstrap percentil 95 % sobre prompts, B = 10⁴, salvo indicación.

> Nota previa (actualizada 15:47): el primer envío del "análisis del otro agente" era una copia de la revisión; el
> análisis real llegó después y se contrasta en §0b. **Ese análisis se hizo sobre el Draft 16** (título
> "Recovery Gain Is Operating-Point Dependent…", sección "Prompt-sample and short-generation diagnostics", frase
> "order of magnitude"), no sobre el Draft 17 que es el manuscrito vigente. Varias cosas que declara "ya resueltas en
> el repo" están resueltas en el 16 y **no** en el 17 (ver §0b).

## 0. Resumen ejecutivo

Cinco de las siete debilidades se responden **sin cómputo nuevo** y con números que ya están congelados en
`configs/research/`. Las dos restantes (semillas de entrenamiento, semillas por prompt) no caben en el presupuesto
(≈ 2.6 cr disponibles frente a ≈ 13–16 cr y ≈ 5 cr respectivamente) y se resuelven por reformulación, que es la
alternativa que el propio revisor ofrece.

| # | Debilidad del revisor | ¿Respondible ya? | Costo | Acción en el draft |
|---|---|---|---|---|
| 1 | Contribución modesta; J es "aritmética"; falta mecanismo; hipótesis de longitud latente OOD | **Sí, con datos existentes** | 0 | Descomponer J con el ancla densa (§1); subir el check de recorte a Resultados con su partición ventana/longitud; corroborar con KL/PANNs (no dependen del sesgo de duración de CLAP); discutir la hipótesis OOD con la evidencia a favor y en contra |
| 2 | Cambio de ruta de preprocesado CLAP entre 3.84 y 10.24 s | **Sí: la objeción parte de una premisa falsa** | 0 | El scorer congelado recorta *todo* clip a ≤ 10.0 s antes de CLAP, de modo que ningún clip entra en la ruta de fusión; reescribir la frase de 2.2 (§2) |
| 3 | Experimento de duración de entrenamiento débil | Reformulación (piloto) | 0 (3 semillas ≈ 13–16 cr, inviable) | Etiquetar como piloto direccional; reportar cómputo (§3); mantener ΔJ pero con el lenguaje del revisor |
| 4 | Hip-hop es cambio de datos, no de inferencia; "nueve veces" es titular | Presentación | 0 | Quitar "nine times" del abstract; llamar "prompt set" al eje; añadir Human-CLAP en hip-hop (negativo) si hay espacio (§4) |
| 5 | Título sobredeclara | Presentación | 0 | Título con "requested duration and prompt set"; sacar "sampling settings" de la lista de ejes en la Introducción (§5) |
| 6 | 65 % enterrado y preocupante | **Sí, con datos existentes** | 0 | Tabla corta en Resultados con las dos muestras, la diferencia entre muestras y el pool n = 176 (§6) |
| 7 | Escucha informal sobreinterpretada | Presentación | 0 | La frase citada ("Listening confirms…") **no está** en el Draft 17; aun así, reducir 3.4 a dos frases dentro de Limitaciones (§7) |

Comentarios menores: semillas por prompt (reformular con la evidencia de réplicas existente), FAD/IS (existe FAD a
10.24 s; por duración sería 0 cr en CPU pero solo para el companion), tabla A/B (recomiendo comprimir, no tabular),
justificación de 192/96 (existe), cómputo de los fine-tunes (existe), frase del abstract (propuesta en §9).

## 0b. Contraste con el análisis del otro agente

Coincidimos en lo esencial: el crop check al centro, el experimento de 20k como piloto, quitar "nine times", separar
duración de conjunto de prompts en el título, no gastar en entrenamientos nuevos, no meter FAD/IS. Difiero en cuatro
puntos, y el primero es el que importa para el editor.

| Punto | Otro agente | Este informe | Por qué |
|---|---|---|---|
| Control CLAP a 10.0 s | "No se cierra con los números actuales; hay que truncar 10.24 → 10.0 s y re-puntuar" | **Ese control ya está hecho por construcción**: el scorer congelado recorta centrado todo clip a 10.0 s antes de CLAP. El J = 0.159 del paper *es* el J con clips de 10.0 s. Re-puntuar reproduciría los mismos números (salvo 0.12 s de desplazamiento entre recorte centrado y recorte de cabeza). | `gate0_clap_scorer.py::_load`, líneas 57–63: `cap = SR * 10; if len(w) > cap: w = w[s:s+cap]`; la rama de fusión de `ClapFeatureExtractor._get_input_mel` exige `len > max_length`. Lo que falta no es un experimento sino la frase de §2. |
| 65 % "ya mejorado en el repo, no hace falta tabla" | Cita la sección "Prompt-sample and short-generation diagnostics" | Esa sección existe en el **Draft 16** archivado; en el **Draft 17** el 65 % volvió a Limitaciones, que es exactamente lo que el revisor critica. Sigue haciendo falta ponerlo en Resultados (tabla de 4 filas o 3 frases, a gusto del editor; los números son los de §6). | `grep` sobre `icassp/icassp_operating_point.tex` (Draft 17): sin esa sección; el 65 % está en el párrafo "The scope is one model family…" de la Discusión. |
| "order of magnitude" | "La última versión todavía la tiene" | El Draft 17 dice "about nine times smaller" en el abstract; el efecto es el mismo y la acción también (quitarlo). | Abstract, línea 51 del `.tex`. |
| "prompt domain" y término paraguas "evaluation condition" | Usar "domain shift" / "prompt domain" | Usar **"prompt set"** (la palabra del revisor). El registro del proyecto evita "domain" porque el conjunto hip-hop cambia contenido *y* estilo de caption a la vez (captions 7× más largas; `docs/claims_matrix.md` C4: "domain bundles content and caption style"). El paraguas "evaluation condition" me parece bien; el Draft 17 ya lo usa en la Discusión ("Recovery depends on the evaluation conditions"). | Claims matrix C4; ledger RECOVERY-CROSS-SEVERITY-REP-1-RESULT §7 ("say context dependence, NOT domain interaction"). |

Dos sugerencias suyas que adopto y no estaban en mi versión: (i) quitar la Ec. 3 y explicar la predicción en una frase
(ahorra ≈ 3 líneas; añadido a §10); (ii) la frase mecanicista en Discusión con la palabra "hypothesis", que coincide
con mi §1 y cuya redacción suya es buena: "One plausible mechanism is a mismatch between short latent trajectories
and the fixed duration used during training, although the present experiments do not isolate this effect." Añadiría
la evidencia en contra que ya tenemos (el denso responde como el audio real; al 65 % el podado conserva la respuesta),
porque un revisor que propuso la hipótesis va a preguntar por ella.

Sobre su recomendación de hacer *primero* el control a 10.0 s y dejar que "ese resultado determine cuánto endurecer el
resto": no hay nada que esperar. El resultado ya existe y es el del paper.

## 1. Debilidad 1 — mecanismo y "aritmética"

**Lo que el revisor tiene razón en decir.** Por definición J = s(P+FT) − s(P), con s(·) la respuesta a la duración
(CLAP a 10.24 s menos CLAP a 3.84 s del mismo sistema, emparejada por prompt). El revisor lee s(P) ≈ 0.04 como "P es
ruido" y s(P+FT) ≈ 0.20 como "el scorer premia audio largo". El paper ya tiene los anclajes para convertir esa lectura
en el argumento central, pero los presenta dispersos.

**Descomposición con el ancla densa (misma tanda de 192 prompts, ruido compartido; `xsev_dense_192_control_result.json`):**

| Cantidad | Valor |
|---|---:|
| s(dense) | +0.147 [+0.117, +0.177] |
| s(P) − s(dense) | −0.107 [−0.137, −0.076] |
| s(P+FT) − s(dense) | **+0.053 [+0.017, +0.089]** |
| s(real audio, recorte vs completo) | +0.167 [+0.150, +0.184] (corregido por piso: +0.150 [+0.133, +0.166]) |

Entonces J = 0.159 = [s(P+FT) − s(dense)] + [s(dense) − s(P)] = 0.053 + 0.107. Dos tercios de J son "el podado al 83 %
perdió la respuesta a la duración que muestran el modelo denso y el audio real"; un tercio es "el recuperado responde
a la duración *más* que el denso", y esa parte está resuelta por encima de cero. Esto responde directamente al
"J ≈ pendiente de P+FT menos una baseline plana": la baseline plana es el fenómeno, no un artefacto, porque el denso y
el audio real no son planos. Propuesta: un párrafo en 3.1 con estas tres líneas, en lugar de la frase actual "A
complementary check compares duration responses…", que solo compara denso con real.

**P no es ruido según el propio scorer** (`draft5_floor_ceiling_result.json`, piso = coseno con captions de *otros*
prompts): P queda por encima de su propio piso en +0.020 [+0.004, +0.036] a 3.84 s y +0.035 [+0.018, +0.052] a
10.24 s. Es poco, pero resuelto. Corregido por piso, s_c(P) = +0.015 [+0.004, +0.026]: P no gana casi nada por
generar más largo. Conviene decir "cerca del piso" con esos dos números, en vez de dejar que el revisor lo diga.

**El check de recorte ya tiene una partición ventana/longitud que el paper no muestra** (`draft5_floor_ceiling_result.json`,
`sev2_xsev192`, corregido por piso): del incremento de P+FT entre duraciones, la parte atribuible a *generar* más
largo (recorte de la generación larga a 3.84 s menos generación corta directa) es +0.115 [+0.092, +0.138] y la parte
atribuible a *puntuar* la ventana completa es +0.091 [+0.077, +0.106]; para P ambas son ≈ 0 (−0.000 [−0.009, +0.009] y
+0.015 [+0.005, +0.025]). En crudo: R_crop − R_short = +0.087 [+0.065, +0.110] y R_native − R_crop = +0.072 [+0.055,
+0.089]. Sugiero mover el check de recorte al primer lugar de 3.1 con estas dos partes, como pide el revisor.

**Corroboración sin CLAP** (`draft5_sweep_secondary_metrics.json`; la referencia de KL se trunca a la duración
generada, así que no hereda la preferencia de CLAP por audio largo):

| Sistema | KL 3.84 → 10.24 s (menor es mejor) | PANNs top-10 capture 3.84 → 10.24 s |
|---|---|---|
| dense | 2.75 → 2.42 | 1.23 → 1.45 |
| P | 3.91 → **4.43** (empeora) | 0.62 → 0.60 (plano) |
| P+FT | 3.25 → 2.21 | 0.81 → 1.46 |

El podado no aprovecha la duración extra en ninguna de las tres familias de métricas; el recuperado y el denso sí.
Esto es lo que convierte "el scorer premia audio largo" en "el 83 %-podado no usa el audio largo", que es una
afirmación sobre generación.

**Hipótesis del revisor (U-Net entrenado a longitud latente fija; 3.84 s = OOD).** Vale la pena escribirla en
Discusión con la evidencia disponible: (a) el denso, entrenado con el mismo latente fijo, responde a la duración como el
audio real (s_c(dense) +0.142 [+0.111, +0.172] vs s_c(real) +0.150 [+0.133, +0.166]), así que el cambio de longitud
latente por sí solo no degrada al generador denso más que al propio scorer; (b) al 65 % (n = 80) el podado conserva la
respuesta densa (s(P) +0.149 vs s(dense) +0.150; diferencia −0.001 [−0.056, +0.055], `draft4_dense_duration_control_result.json`),
y al 83 % la pierde; (c) los dos fine-tunes de 20k pasos, incluso el entrenado a latente 96, ganan más a 10.24 s.
Lectura honesta: la pérdida de respuesta a la duración es específica de la poda severa y la recuperación la restaura;
si el latente corto es OOD, lo es para la U-Net podada y no para la densa, y el paper no puede separar ambas cosas.
Esto es una frase de Discusión, no un resultado.

## 2. Debilidad 2 — ruta de preprocesado CLAP: la premisa es falsa y el paper lo dice mal

Verificado en código y configuración (`scripts/research/gate0_clap_scorer.py` `_load`, usado por todos los scripts de
scoring del paper; `preprocessor_config.json` de la revisión `365dea6e`; `transformers` 4.30.2
`ClapFeatureExtractor._get_input_mel`):

* El scorer congelado **recorta centrado todo clip a ≤ 480 000 muestras (10.0 s a 48 kHz) antes de CLAP**. Un clip
  de 10.24 s queda exactamente en 10.0 s, y la rama de fusión con recortes aleatorios solo se activa cuando
  `len > max_length`. **Ningún clip del paper entra en la ruta de fusión.** Los clips de 3.84 s y los de 10.0 s siguen
  la misma rama: relleno por repetición (`padding: repeatpad`) y mel apilado cuatro veces con `is_longer = False`.
* La única estocasticidad que queda es una peculiaridad de `transformers` 4.30.2: cuando ningún miembro del batch es
  "longer", marca **uno** al azar como `is_longer = True`. El protocolo la controla con semilla fija, orden fijo y un
  batch de 192 ítems por sistema, de modo que el sorteo queda emparejado por posición entre sistemas. Efecto medido
  sobre medias ≤ 0.002 (ledger DRAFT4-DENSE-DURATION-CONTROL); por clip hasta 0.10.
* El check con audio real usa la misma rama (referencias de 10 s y su recorte a 3.84 s).
* La asimetría que sí queda entre duraciones no es la fusión sino el **relleno por repetición**: un clip de 3.84 s se
  repite ≈ 2.6 veces hasta 10 s, un clip de 10.0 s no. Esa asimetría la absorbe el check de recorte: la generación
  larga recortada a 3.84 s y la generación corta directa pasan por *exactamente* el mismo preprocesado (mismo relleno,
  misma longitud), y aun así R_crop = 0.172 [0.150, 0.194] frente a R_short = 0.085 [0.066, 0.105]. Es decir, el
  check de recorte ya es la comparación con ruta de scorer idéntica que el revisor pide; conviene decirlo con esas
  palabras al presentarlo.

**Cambio de texto (2.2).** La frase actual "Its short-audio preprocessing includes stochastic fusion-path selection in
the evaluated implementation…" es la que provoca la objeción. Propuesta:

> "Every clip is centre-cropped to at most 10.0 s before scoring, so no clip enters CLAP's random-crop fusion path;
> 3.84-s clips are repeat-padded to 10 s by the same preprocessing. The remaining batch-level randomness of the
> evaluated implementation is fixed by seed and item order, identically for all systems."

Costo 0. Si el editor quiere además el check que el revisor pide (un checkpoint sin fusión), re-puntuar los mismos WAV
con `laion/clap-htsat-unfused` es CPU (≈ 1 200 clips, ≈ 10–15 min, 0 cr), pero introduce un scorer nuevo en una
evaluación congelada; lo dejo como opción para Gabriel, no lo ejecuté. Con la frase corregida la objeción ya no tiene
base.

## 3. Debilidad 3 — experimento de duración de entrenamiento

**Costo de "tres semillas por condición":** el fine-tune corto costó 2.93 cr liquidados (proyección: ≈ 1.5 cr de
entrenamiento + ≈ 1.1 cr de evaluación de 384 WAV) y el largo 4.73 cr; dos corridas más por condición ≈ 13–16 cr. El pool disponible es ≈ 2.6 cr.
**Inviable.** Queda la segunda opción del revisor: reformular como piloto.

**Qué reportar (0 cr, ya medido; `r2_EXT2x2_result.json` `trainer_reports`):**

| Corrida | s/paso (T4) | Horas T4 (20k pasos) | VRAM | Costo del job incl. eval |
|---|---:|---:|---:|---:|
| P, entrenado a 3.84 s | 0.327 | 1.8 h | 5.8 GB | 2.93 cr |
| P, entrenado a 10.24 s | 0.646 | 3.6 h | — | 4.73 cr |

Con esto se contesta el comentario menor "no se indica cómputo ni tiempo" en una línea: "each 20 000-update run took
1.8 h (3.84 s) or 3.6 h (10.24 s) on one T4".

**Lenguaje.** Renombrar 2.3/3.2 como "pilot training-duration test" y decir explícitamente lo que el revisor señala:
una corrida por condición, sin variabilidad de semilla de entrenamiento, ΔJ = −0.035 [−0.064, −0.004] con intervalo
que excluye cero por poco, ganancia corta del modelo corto no resuelta (+0.009 [−0.006, +0.024]). El número de
Δ J sigue siendo el que es; lo que cambia es que ya no se presenta como "prueba" de nada. Conviene también decir que
ambos fine-tunes quedan en niveles absolutos bajos (0.02–0.03 a 3.84 s, 0.10–0.13 a 10.24 s), muy lejos del
checkpoint publicado (0.10 / 0.30), lo que ya justifica por sí solo la etiqueta de piloto.

**Sobre el "hombre de paja".** La predicción de la Ec. 3 no la inventó el paper: es la explicación que el propio
paper propone en la Introducción ("One possible explanation is that the released recovery checkpoint was fine-tuned…
with 10.24 s inputs"). Basta con presentarla como *la* explicación obvia que se prueba y no se sostiene a este
presupuesto, sin la palabra "opposite" en el abstract (ver §9).

## 4. Debilidad 4 — hip-hop es un cambio de prompts, no de inferencia

De acuerdo con el revisor. Acciones:

* Quitar "about nine times smaller" del abstract. Reemplazar por la magnitud con intervalo: hip-hop R(10.24 s) =
  +0.027 [+0.003, +0.050] frente a AudioCaps +0.244 [+0.215, +0.273]; diferencia de J AudioCaps − hip-hop = +0.158
  [+0.120, +0.197] (`r2_posthoc_review3.json`).
* Llamar al eje "prompt set" en todas partes y no mezclarlo con "inference setting" (ver §5).
* Si hay espacio, una frase de scorer cruzado: Human-CLAP en el subconjunto hip-hop congelado (n = 64, 3.84 s, tres
  réplicas) da recuperación **negativa**, −0.037 [−0.068, −0.005] (`xsev_hc_secondary.json`), mientras que CLAP da
  +0.009 [−0.013, +0.032]. Refuerza la lectura de "recuperación pequeña o nula en este conjunto" sin depender del scorer
  que el revisor considera poco fiable ahí.
* Mantener el ancla denso − barajado = +0.108 [+0.087, +0.130] como está: es lo que evita afirmar que CLAP no
  discrimina en absoluto.

## 5. Debilidad 5 — título y eje de sampler

El check de sampler (J = 0.184 [0.126, 0.243], n = 64, DDIM 200 / guidance 3.5) muestra que el sampler no cambia J;
es un control de robustez, no un eje del fenómeno. Dos cambios:

* Título propuesto: **"Post-Pruning Recovery in Text-to-Audio Diffusion Depends on Requested Duration and Prompt
  Set"**. Es lo que el revisor pide y describe exactamente lo que hay.
* Introducción: la frase "A model can generate clips of different requested durations, receive different types of
  prompts, or use different sampling settings" debe dejar de listar el sampler como eje; decir que el sampler se varió
  como control y no cambió el contraste. El n = 64 de ese check debe aparecer en el texto (hoy no está).

## 6. Debilidad 6 — 65 % en Resultados, con tabla

Números disponibles (`r2_E8_result.json`, `r2_posthoc_pooled_anchors.json`, `r2_posthoc_review3.json`,
`draft3_sensitivity_result.json`):

| Nivel | Muestra | R(3.84 s) | R(10.24 s) | J |
|---|---|---:|---:|---:|
| 65 % | original, n = 80 | +0.008 (punto) | +0.052 (punto) | +0.044 [−0.001, +0.087] |
| 65 % | disjunta, n = 96 | **−0.032 [−0.065, +0.001]** | +0.137 [+0.096, +0.179] | +0.169 [+0.116, +0.221] |
| 65 % | diferencia entre muestras (no pareada) | | | +0.124 [+0.058, +0.194] |
| 65 % | pool, n = 176 | | | +0.112 [+0.076, +0.149] |
| 83 % | mitad 1 / mitad 2 de la tanda de 192 | +0.084 / +0.086 | +0.242 / +0.246 | +0.159 / +0.160; diferencia +0.001 [−0.056, +0.057] |
| 65 % vs 83 % | mismos 96 prompts, pareado | | | J₆₅ − J₈₃ = +0.010 [−0.049, +0.067] |

Tres cosas que esta tabla dice y el texto actual no:

1. La heterogeneidad al 65 % es real (la diferencia entre muestras excluye cero) y el paper no debe esconderla.
   Explicación disponible y honesta: las dos muestras se extrajeron con reglas distintas (la de 80 de la batería V1.1,
   la de 96 de la lista de 192 del experimento al 83 %), no hay evidencia de que sea un problema de la poda.
2. Aun así, el pool n = 176 resuelve J > 0 y, sobre los *mismos* 96 prompts, el 65 % y el 83 % dan J
   indistinguibles. El efecto principal no está en duda; lo que varía es la magnitud entre tandas de prompts.
3. En la muestra de 96 al 65 %, la recuperación a 3.84 s es **nula o negativa** mientras que a 10.24 s es +0.137. Es
   la ilustración más nítida de la tesis del paper (la misma recuperación puede ser cero o grande según la duración) y
   hoy está en el companion. Merece una línea en Resultados.

Sugerencia de formato: cuatro filas (65 % n = 80, 65 % n = 96, 65 % pool, 83 % mitades) como panel D de la Tabla 1 o
tabla aparte de cuatro líneas, y una sola frase en Limitaciones en lugar del párrafo actual.

## 7. Debilidad 7 — escucha

* La frase que cita el revisor, "Listening confirms the paper's central result", **no existe** en el Draft 17 (ni en
  los dos `.tex` anteriores del bundle). El 3.4 actual dice "These listening impressions suggest that audible
  musicality and caption alignment can differ". Conviene decirlo en la respuesta al revisor si la hay.
* Aun así: un oyente que es el primer autor, ocho prompts, y un desacuerdo con CLAP a 3.84 s (P preferido 6/8 cuando
  CLAP da R = +0.085 [+0.066, +0.105] a favor de P+FT). El estudio de escucha formal fue cancelado antes de reclutar
  (`docs/listening_study_closure.md`), así que no hay nada que añadir. Recomiendo reducir 3.4 a dos frases dentro de
  Limitaciones, con el desacuerdo a 3.84 s enunciado como advertencia sobre el scorer a duración corta, no reinterpretado.
  Libera ≈ 9 líneas.

## 8. Comentarios menores

* **Una muestra por prompt.** Cierto para el conjunto principal al 83 %. Evidencia de réplicas ya disponible: en
  Gate 0 (dense + LoRA, 64 prompts × 3 semillas) las medias por réplica del incremento fueron 0.034 / 0.052 / 0.054;
  la batería al 65 % de V1.1 usó 2 réplicas por prompt (n = 96) y la de hip-hop 3. Una frase en Limitaciones:
  "replicate means of a paired gain differ by about 0.02 in our multi-seed batteries; the 83 % main set uses one
  sample per prompt". Dos semillas más en el conjunto principal ≈ 1 536 WAV ≈ 4–5 cr: inviable ahora.
* **FAD / IS.** Existen a 10.24 s (`xsev_secondary_metrics.json`, descriptivos, sin CI): FAD-VGGish P 27.4 → P+FT 6.9;
  FD-PANNs-2048 107.2 → 48.7. Por duración no se calcularon; hacerlo es CPU (VGGish/PANNs sobre WAV existentes, 0 cr,
  ≈ 1–2 h) pero con n = 192 el FAD es sesgado y no cabe en 4 páginas: solo companion. IS nunca se calculó y no lo
  recomiendo (n pequeño, y el revisor mismo admite que son métricas de conjunto).
* **Convenciones A/B (2.1).** Con el presupuesto de página, mejor comprimir a dos frases ("A is the convention of the
  65 % experiment, chosen before generation; B reproduces the published 83 % U-Net exactly on raw weights; both are
  applied to EMA weights and give the same J, 0.159 vs 0.161") y remitir al companion, en vez de una tabla.
* **Por qué 192 y 96.** 192: el protocolo congelado del experimento al 83 % fijó N = 192 para ≈ 84 % de potencia
  sobre lo95(J) > 0 al tamaño observado al 65 % (0.044) (`docs/recovery_cross_severity_rep_1.md`). 96 a 15.36 s: los
  primeros 96 de la lista de 192 por índice, tope de presupuesto GPU (E1c). 127 hip-hop = 64 congelados + 63 de
  extensión por la misma regla. Una frase cada uno.
* **Cómputo de los fine-tunes.** Ver §3.
* **Abstract.** Ver §9.

## 9. Propuestas de texto (para que Gabriel las adapte)

* **Título:** "Post-Pruning Recovery in Text-to-Audio Diffusion Depends on Requested Duration and Prompt Set".
* **Abstract, frase confusa.** Reemplazar "Even training on short clips improves long generation more; training on
  long clips produces the smaller long-minus-short gain. These runs do not support the predicted duration
  specialization at this budget." por: "In a pilot, fine-tuning the pruned model on either duration for 20,000
  updates improves long generation more than short generation, and training on long clips gives the smaller
  long-minus-short gain (ΔJ = −0.035 [−0.064, −0.004]), so training duration does not explain the pattern at this
  budget."
* **Abstract, hip-hop.** "…while on hip-hop/rap prompts the gain is small at both durations (+0.03 at 10.24 s
  versus +0.24 on AudioCaps)."
* **3.1, apertura.** Recorte primero: "Scored at the same 3.84-s length, the first 3.84 s of a 10.24-s generation
  recovers 0.172 [0.150, 0.194] against 0.085 [0.066, 0.105] for a directly generated 3.84-s clip; the remaining
  0.072 [0.055, 0.089] of the long-duration gain comes from scoring the full window. Both parts are near zero for P."
* **3.1, descomposición.** "On the same prompts the dense model's duration response is +0.147 [+0.117, +0.177] and
  real audio's +0.150 [+0.133, +0.166]. P's is 0.107 [0.076, 0.137] below dense; P+FT's is 0.053 [0.017, 0.089]
  above it. Two thirds of J is the pruned model's lost duration response; one third is recovery exceeding the dense
  response."

## 10. Presupuesto de página (estimación en líneas de una columna)

| Añadir | Líneas | Quitar | Líneas |
|---|---:|---|---:|
| Tabla 65 % (4 filas) + 2 frases | +9 | 3.4 escucha → 2 frases en Limitaciones | −9 |
| Descomposición con ancla densa (3.1) | +5 | Párrafo A/B → 2 frases | −6 |
| Partición ventana/longitud del recorte | +2 | Párrafo 15.36 s → 1 frase | −3 |
| Frase CLAP ≤ 10 s | +1 | Frase TANGO/TTA-Bench de la Introducción | −2 |
| Cómputo de fine-tunes, n de 192/96/64 | +3 | Párrafo 65 % de Limitaciones → 1 frase | −4 |
|  |  | Ec. 3 → una frase (sugerencia del otro agente) | −3 |
| **Total** | **+20** | | **−27** |

Neto ≈ −7 líneas: cabe, con margen para la frase mecanicista de Discusión.

## 11. Lo que no recomiendo

* Gastar los ≈ 2.6 cr restantes en cualquiera de las tres peticiones de cómputo (semillas de entrenamiento, semillas
  por prompt, FAD por duración en el cuerpo). Ninguna cabe entera y una versión parcial no cierra la objeción.
* Añadir un scorer nuevo (CLAP sin fusión) al cuerpo del paper: la objeción se cierra con la frase de §2.
* Reinterpretar la escucha en ninguna dirección.
