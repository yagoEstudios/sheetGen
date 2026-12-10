# sheetGen

Convierte videos de piano/guitarra con partitura en pantalla en un PDF.

![Sample](./sample.png)

## Instalación

### 1. Python (si no lo tienes)

Hace falta Python 3.9 o superior. En Windows se instala desde PowerShell con:

```powershell
winget install -e --id Python.Python.3.12
```

Cierra y vuelve a abrir la terminal después de instalarlo. En macOS/Linux usa el Python del sistema o descárgalo de [python.org](https://www.python.org/downloads/) (en Linux instala también `python3-tk`).

### 2. sheetGen

Desde la carpeta del proyecto:

```powershell
py setup.py
```

(en macOS/Linux: `python3 setup.py`)

Crea el entorno `.venv`, instala las dependencias y genera el lanzador `sheetgen.bat` (`sheetgen.sh` en macOS/Linux).

## Uso

Interfaz gráfica: doble clic en `sheetgen.bat` (se crea al ejecutar `py setup.py`),, o:

```powershell
.\.venv\Scripts\python.exe sheetgen.py
```

Terminal:

```powershell
.\.venv\Scripts\python.exe sheetgen.py "https://www.youtube.com/watch?v=XXXX" -o salida
```

Resultado en `salida/`:
- `preview.jpg`: un fotograma con la región detectada marcada en rojo (revísalo si algo sale mal)
- `crops/page_###_MMmSS.Ss.png`: un recorte por cada cambio de partitura
- `partitura.pdf`: todos los recortes apilados en páginas A4

## Opciones útiles

| Opción | Para qué |
|---|---|
| `--preview-only` | Solo detecta la región y guarda `preview.jpg` |
| `--region x,y,ancho,alto` | Forzar la región si la detección falla |
| `--start 10 --end 300` | Ignorar intro/outro (segundos) |
| `--threshold 0.2` | Bájalo si se salta cambios, súbelo si captura duplicados |
| `--interval 0.5` | Segundos entre muestras analizadas |
| `--no-repeats` | No volver a incluir una página que ya apareció antes |
| `--one-per-page` | Un recorte por página del PDF |

## Cómo funciona

1. **Región**: en 40 fotogramas busca el mayor rectángulo blanco y se queda con el que más se repite.
2. **Cambios**: compara la "tinta" (notas y texto, sin las líneas del pentagrama) entre muestras; si cambia más del umbral y la imagen está quieta, empieza una página nueva.
3. **Recorte limpio**: cada página se guarda como la mediana de sus fotogramas, lo que borra cursores y resaltados que se mueven.
4. **PDF**: apila los recortes a lo ancho en páginas A4.
