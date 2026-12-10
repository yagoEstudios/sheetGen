"""
Instalador de sheetGen.

Uso (con cualquier Python 3.9+ instalado):
    py setup.py          (Windows)
    python3 setup.py     (macOS / Linux)

Crea un entorno virtual en .venv, instala las dependencias de requirements.txt
y genera un lanzador para abrir la interfaz con doble clic.
"""

import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
WINDOWS = sys.platform == "win32"


def pause() -> None:
    # Para que la ventana no se cierre sola si se abre con doble clic.
    try:
        input("\nPulsa Enter para salir...")
    except EOFError:
        pass


def fail(msg: str) -> None:
    print(f"\nERROR: {msg}")
    if WINDOWS:
        pause()
    sys.exit(1)


def main() -> None:
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    if sys.version_info < (3, 9):
        fail("Hace falta Python 3.9 o superior. Descargalo de https://www.python.org/downloads/")

    try:
        import tkinter  # noqa: F401
    except ImportError:
        fail("Este Python no incluye tkinter (necesario para la interfaz).\n"
             "En Windows reinstala Python desde python.org marcando 'tcl/tk and IDLE';\n"
             "en Linux instala el paquete python3-tk.")

    # 1. Entorno virtual
    py = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
    if py.exists():
        print("Entorno virtual ya existe: .venv")
    else:
        print("Creando entorno virtual en .venv ...")
        try:
            venv.create(VENV, with_pip=True)
        except Exception as e:
            fail(f"No se pudo crear el entorno virtual: {e}\n"
                 "Prueba con el Python oficial de python.org (no el de otros programas).")

    # 2. Dependencias
    print("Instalando dependencias (puede tardar un par de minutos)...")
    cmds = [
        [str(py), "-m", "pip", "install", "--upgrade", "pip"],
        [str(py), "-m", "pip", "install", "--upgrade", "-r", str(ROOT / "requirements.txt")],
    ]
    for cmd in cmds:
        if subprocess.call(cmd) != 0:
            fail("Fallo la instalacion de dependencias (revisa tu conexion a internet).")

    # 3. Lanzador con doble clic
    if WINDOWS:
        launcher = ROOT / "sheetgen.bat"
        launcher.write_text(
            '@echo off\ncd /d "%~dp0"\nstart "" ".venv\\Scripts\\pythonw.exe" sheetgen.py\n',
            encoding="ascii")
    else:
        launcher = ROOT / "sheetgen.sh"
        launcher.write_text('#!/bin/sh\ncd "$(dirname "$0")"\nexec .venv/bin/python sheetgen.py "$@"\n')
        launcher.chmod(0o755)

    print("\nListo!")
    print(f"  Interfaz: doble clic en {launcher.name}")
    print(f"  Terminal: {py.relative_to(ROOT)} sheetgen.py <url> -o salida")
    if WINDOWS:
        pause()


if __name__ == "__main__":
    main()
