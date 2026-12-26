# Cierre del borrador IGARSS 2027 (26 dic 2026)

El borrador está completo y listo para que lo leas: `paper/igarss27/main.pdf`, 4 páginas con referencias. No se ha
subido ni enviado nada.

## R3 (ajuste fino con etiquetas CEMS), por semilla

| Semilla | Sin ajustar (R1) | Ajustado (R3) | Cambio | Mejora en | Intervalo 95 % |
| --- | --- | --- | --- | --- | --- |
| 42 | 0,421 | 0,380 | -0,041 | 15 de 38 | [-0,077, -0,008] |
| 43 | 0,427 | 0,405 | -0,022 | 18 de 38 | [-0,048, +0,003] |
| 44 | 0,408 | 0,392 | -0,016 | 17 de 38 | [-0,046, +0,012] |
| **media** | **0,418** | **0,392** | **-0,026** | 16 de 38 | [-0,055, +0,000] |

**Matiza el resultado de una semilla.** Las tres pierden, así que el signo se mantiene, pero la 42 era la peor: las nuevas
pierden más o menos la mitad. Solo el intervalo de la 42 excluye el cero.

## Qué cambia en las conclusiones

- **Antes:** "pierde 0,041 en la única semilla entrenada". **Ahora:** "no ayudó en ninguna de tres semillas; pierde 0,026
  de media, con un intervalo que incluye el cero". El paper dice que no se puede descartar un efecto casi nulo.
- **De dónde viene la pérdida:** casi igual que antes. Un tercio de la pérdida media viene de cómo ordena los píxeles (en
  la 42 era algo más de un cuarto) y el resto aparece en el umbral fijado.
- **Se repite en las tres semillas:** la pérdida se concentra en los mismos dos pliegues de cinco.
- **No cambia:** la regla no adopta ningún modelo nuevo (se fijó para la 42, y la 43 y la 44 tampoco la cumplen), y el
  resto de resultados del paper sigue igual.
- El paper avisa de que la 43 y la 44 se entrenaron conociendo ya el resultado de la 42, y de que un pliegue de la 43 se
  interrumpió y se reanudó.

## Comprobaciones

- 71 filas de cifras releídas de su fuente: todas coinciden (`PAPER-CHECK.md`).
- Revisión cruzada con Gemini: ningún error de cifras; pidió suavizar cinco frases y se aplicaron todas.

## Pendiente de ti

1. **Datos de autor:** email, ciudad y cómo escribir la afiliación (recuadro rojo en la página 1).
2. **Declaración de uso de IA:** léela en la página 4 y confirma que es exacta.
3. **Premio de estudiantes:** si te presentas, la certificación del profesor tiene que estar antes del 11 de enero. No he
   comprobado los requisitos en la web.
4. **DOI del preprint** (10.31223/X5FZ4M): ábrelo una vez. No lo he comprobado en línea.
5. **Test ciego:** si haces otro barrido antes de enviar, hay que actualizar el recuento (ahora es el del 23 de noviembre).
6. **Publicar los datos nuevos:** el paper dice que los informes son públicos, y los de las semillas 43 y 44 solo están en
   esta copia. Decide cuándo subirlos.
7. **Envío:** límite 11 de enero de 2027, 23:59 AoE. Con los tres recuadros rojos resueltos, cambia `\reviewtrue` por
   `\reviewfalse` en `main.tex`, compila y nombra el PDF `clericijurado.pdf`.
