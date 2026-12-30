"""
Génère l'icône personnalisée (app_icon.ico) et crée les raccourcis Windows 11
(Menu Démarrer + dossier du projet) lançant l'application sans fenêtre console
via pythonw.exe.

Avantage : toute mise à jour future de lecteur.py est prise en compte
immédiatement sans avoir à recompiler d'exécutable.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent
APP_NAME = "Lecteur Vocal"
ICON_PATH = APP_DIR / "app_icon.ico"
SCRIPT_PATH = APP_DIR / "lecteur.py"


def _encode_png_rgba(rgba: np.ndarray) -> bytes:
    """Encode un tableau numpy (H, W, 4) uint8 en PNG valide sans dépendance externe."""
    height, width, _ = rgba.shape

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=9))
        + _chunk(b"IEND", b"")
    )


def _render_icon_rgba(size: int) -> np.ndarray:
    """Dessine une icône moderne Windows 11 : carré arrondi bleu dégradé + onde sonore blanche."""
    # Supersampling 2x pour un antialiasing net
    s = size * 2
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    u = (xx + 0.5) / s  # [0, 1]
    v = (yy + 0.5) / s  # [0, 1]

    # SDF d'un carré arrondi centré
    margin = 0.06
    radius = 0.22
    half = 0.5 - margin - radius
    qx = np.abs(u - 0.5) - half
    qy = np.abs(v - 0.5) - half
    dist = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(
        np.maximum(qx, qy), 0.0
    ) - radius
    bg_alpha = np.clip(0.5 - dist * s * 0.7, 0.0, 1.0)

    # Dégradé bleu moderne (#3B82F6 -> #1D4ED8)
    t = np.clip(0.35 * u + 0.65 * v, 0.0, 1.0)
    r = (59.0 * (1.0 - t) + 29.0 * t)
    g = (130.0 * (1.0 - t) + 78.0 * t)
    b = (246.0 * (1.0 - t) + 216.0 * t)

    # 5 barres d'onde sonore centrées (capsules blanches)
    bars = [
        (0.26, 0.22),
        (0.38, 0.42),
        (0.50, 0.56),
        (0.62, 0.36),
        (0.74, 0.20),
    ]
    bar_width = 0.062
    wave_mask = np.zeros((s, s), dtype=np.float32)
    for cx, height in bars:
        half_w = bar_width * 0.5
        half_h = max(height * 0.5 - half_w, 0.001)
        dx = np.abs(u - cx)
        dy = np.maximum(np.abs(v - 0.5) - half_h, 0.0)
        d_cap = np.hypot(dx, dy) - half_w
        alpha_bar = np.clip(0.5 - d_cap * s * 0.85, 0.0, 1.0)
        wave_mask = np.maximum(wave_mask, alpha_bar)

    # Composition barre blanche sur fond bleu
    r = r * (1.0 - wave_mask) + 255.0 * wave_mask
    g = g * (1.0 - wave_mask) + 255.0 * wave_mask
    b = b * (1.0 - wave_mask) + 255.0 * wave_mask

    rgba_hi = np.stack([r, g, b, bg_alpha * 255.0], axis=-1)
    # Downsample 2x2 box filter
    rgba = rgba_hi.reshape(size, 2, size, 2, 4).mean(axis=(1, 3))
    return np.clip(rgba, 0, 255).astype(np.uint8)


def _encode_bmp_ico_entry(rgba: np.ndarray) -> bytes:
    """
    Encode un tableau numpy (H, W, 4) uint8 en DIB 32-bit BGRA (format ICO classique).
    Compatible à 100 % avec Tkinter iconbitmap et Win32 LoadImageW.
    """
    height, width, _ = rgba.shape
    # BITMAPINFOHEADER (40 octets) — biHeight est doublé (XOR + masque AND)
    bmi_header = struct.pack(
        "<IIIHHIIIIII",
        40,          # biSize
        width,       # biWidth
        height * 2,  # biHeight (XOR + AND)
        1,           # biPlanes
        32,          # biBitCount (BGRA)
        0,           # biCompression (BI_RGB)
        width * height * 4,
        0,
        0,
        0,
        0,
    )
    # Pixels bottom-up en ordre BGRA
    bgra = rgba[::-1, :, [2, 1, 0, 3]].tobytes()
    # Masque AND (1 bit/pixel, aligné sur 4 octets par ligne), tout à 0 (l'alpha 32-bit gère la transparence)
    and_row_bytes = ((width + 31) // 32) * 4
    and_mask = b"\x00" * (and_row_bytes * height)
    return bmi_header + bgra + and_mask


def generate_ico(output_path: Path) -> None:
    """
    Crée un fichier .ico multi-résolutions standard Windows 11 :
    DIB 32-bit BGRA pour 16/32/48/64 px + PNG pour 256 px.
    """
    sizes = [16, 32, 48, 64, 256]
    blobs: list[bytes] = []
    for sz in sizes:
        rgba = _render_icon_rgba(sz)
        if sz >= 256:
            blobs.append(_encode_png_rgba(rgba))
        else:
            blobs.append(_encode_bmp_ico_entry(rgba))

    header = struct.pack("<HHH", 0, 1, len(sizes))
    entries = bytearray()
    offset = 6 + 16 * len(sizes)

    for sz, blob in zip(sizes, blobs):
        dim = 0 if sz >= 256 else sz
        entries.extend(
            struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset)
        )
        offset += len(blob)

    output_path.write_bytes(header + bytes(entries) + b"".join(blobs))


def find_pythonw() -> Path:
    """Privilégie le pythonw.exe du .venv du projet, sinon celui de l'interpréteur courant."""
    venv_pythonw = APP_DIR / ".venv" / "Scripts" / "pythonw.exe"
    if venv_pythonw.is_file():
        return venv_pythonw

    current_pythonw = Path(sys.executable).with_name("pythonw.exe")
    if current_pythonw.is_file():
        return current_pythonw

    return Path(sys.executable)


def create_windows_shortcut(
    shortcut_path: Path,
    target_exe: Path,
    arguments: str,
    working_dir: Path,
    icon_path: Path,
    description: str,
) -> None:
    """Crée un raccourci Windows (.lnk) via WScript.Shell."""
    def _ps_escape(val: str) -> str:
        return val.replace("'", "''")

    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{_ps_escape(str(shortcut_path))}'); "
        f"$s.TargetPath = '{_ps_escape(str(target_exe))}'; "
        f"$s.Arguments = '{_ps_escape(arguments)}'; "
        f"$s.WorkingDirectory = '{_ps_escape(str(working_dir))}'; "
        f"$s.IconLocation = '{_ps_escape(str(icon_path))},0'; "
        f"$s.Description = '{_ps_escape(description)}'; "
        "$s.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        check=True,
    )


def main() -> None:
    print(f"Génération de l'icône : {ICON_PATH}")
    generate_ico(ICON_PATH)

    pythonw = find_pythonw()
    args = f'"{SCRIPT_PATH}"'
    description = "Lecteur vocal français hors-ligne (Piper TTS)"

    shortcuts: list[Path] = [APP_DIR / f"{APP_NAME}.lnk"]

    appdata = os.environ.get("APPDATA")
    if appdata:
        start_menu_dir = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if start_menu_dir.is_dir():
            shortcuts.append(start_menu_dir / f"{APP_NAME}.lnk")

    for shortcut in shortcuts:
        create_windows_shortcut(
            shortcut_path=shortcut,
            target_exe=pythonw,
            arguments=args,
            working_dir=APP_DIR,
            icon_path=ICON_PATH,
            description=description,
        )
        print(f"Raccourci créé : {shortcut}")

    print("\nTerminé ! Tu peux maintenant :")
    print("  1. Appuyer sur la touche Windows et taper « Lecteur Vocal »")
    print("  2. Faire clic droit -> « Épingler à la barre des tâches »")
    print("  3. Modifier lecteur.py à volonté : le raccourci utilisera toujours la dernière version !")


if __name__ == "__main__":
    main()
