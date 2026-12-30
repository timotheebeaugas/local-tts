"""
Lecteur TTS local ultra-rapide (Français) — Piper TTS + sounddevice + CustomTkinter.

Architecture :
- Chargement unique du modèle ONNX Piper en mémoire au lancement.
- Découpage intelligent du texte en phrases (chunking français).
- Pipeline producteur / consommateur multi-threadé avec queue.Queue (pré-génération en RAM).
- Lecture audio directe depuis la RAM via sounddevice + numpy (aucun fichier temporaire).
"""

from __future__ import annotations

import ctypes
import queue
import re
import sys
import threading
import tkinter as tk
from pathlib import Path
from typing import Callable, Optional

import customtkinter as ctk
import numpy as np
import sounddevice as sd

# ---------------------------------------------------------------------------
# Import résilient de Piper TTS (compatible piper-tts 1.2.x et 1.3+ / piper1-gpl)
# ---------------------------------------------------------------------------
PiperVoice = None
SynthesisConfig = None
PIPER_IMPORT_ERROR: Optional[str] = None

for _import_attempt in (
    lambda: (__import__("piper", fromlist=["PiperVoice", "SynthesisConfig"])),
    lambda: (__import__("piper.voice", fromlist=["PiperVoice"])),
    lambda: (__import__("piper_tts", fromlist=["PiperVoice", "SynthesisConfig"])),
):
    try:
        _mod = _import_attempt()
        PiperVoice = getattr(_mod, "PiperVoice", None)
        SynthesisConfig = getattr(_mod, "SynthesisConfig", None)
        if PiperVoice is not None:
            if SynthesisConfig is None:
                try:
                    from piper.config import SynthesisConfig as _SC  # type: ignore

                    SynthesisConfig = _SC
                except Exception:
                    pass
            break
    except Exception as exc:
        PIPER_IMPORT_ERROR = str(exc)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
APP_USER_MODEL_ID = "LocalTTS.LecteurVocal.1"
ICON_PATH = APP_DIR / "app_icon.ico"
DEFAULT_MODEL_NAME = "fr_FR-siwis-medium.onnx"
QUEUE_MAXSIZE = 3  # Pré-génère jusqu'à 3 phrases d'avance en RAM
AUDIO_BLOCK_FRAMES = 2048  # ~92 ms à 22050 Hz -> arrêt/pause quasi instantané
MAX_CHUNK_CHARS = 280  # Découpe les très longues phrases sans ponctuation

HUGGINGFACE_MODEL_URL = (
    "https://huggingface.co/rhasspy/piper-voices/tree/main/fr/fr_FR/siwis/medium"
)

MISSING_MODEL_GUIDE = (
    f"Modèle vocal Piper introuvable dans :\n{APP_DIR}\n\n"
    "Pour installer la voix française recommandée (Siwis Medium) :\n"
    "1. Option rapide (terminal) :\n"
    "   python -m piper.download_voices fr_FR-siwis-medium\n\n"
    "2. Option manuelle (Hugging Face) :\n"
    f"   {HUGGINGFACE_MODEL_URL}\n"
    "   Téléchargez les deux fichiers suivants dans le dossier du projet :\n"
    "   • fr_FR-siwis-medium.onnx\n"
    "   • fr_FR-siwis-medium.onnx.json\n\n"
    "Redémarrez ensuite l'application (ou cliquez sur « Recharger le modèle »)."
)


# ---------------------------------------------------------------------------
# 1. Découverte du modèle ONNX
# ---------------------------------------------------------------------------
def find_model_files(base_dir: Path = APP_DIR) -> tuple[Optional[Path], Optional[Path]]:
    """
    Cherche d'abord le modèle par défaut (fr_FR-siwis-medium.onnx),
    puis n'importe quel autre couple (.onnx + .onnx.json) dans le dossier
    du projet ou dans un sous-dossier 'models/'.
    """
    search_dirs = [base_dir, base_dir / "models"]

    # Priorité au modèle recommandé
    for directory in search_dirs:
        onnx_path = directory / DEFAULT_MODEL_NAME
        json_path = directory / f"{DEFAULT_MODEL_NAME}.json"
        if onnx_path.is_file() and json_path.is_file():
            return onnx_path, json_path

    # Sinon, premier modèle .onnx valide trouvé avec son .onnx.json
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for onnx_path in sorted(directory.glob("*.onnx")):
            json_path = Path(f"{onnx_path}.json")
            if json_path.is_file():
                return onnx_path, json_path

    return None, None


# ---------------------------------------------------------------------------
# 2. Découpage intelligent du texte en phrases (Français)
# ---------------------------------------------------------------------------
_ABBREVIATIONS = (
    r"M|Mme|Mmes|Mlle|Mlles|Mr|Dr|Prof|Pr|Me|Mgr|St|Ste|"
    r"etc|cf|ex|env|approx|av|apr|p|pp|vol|ch|art|al|fig|tab|éd|trad|"
    r"janv|févr|avr|juil|sept|oct|nov|déc|n°|tel|tél"
)
_ABBREV_RE = re.compile(rf"\b(?:{_ABBREVIATIONS})\.", flags=re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_SPEAKABLE_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]")


def _split_long_segment(segment: str, max_chars: int) -> list[str]:
    """Découpe une phrase très longue sur la ponctuation faible ou les espaces."""
    if len(segment) <= max_chars:
        return [segment]

    # Tentative 1 : découpe sur ; : — – ,
    parts = re.split(r"(?<=[;:,—–])\s+", segment)
    if len(parts) > 1:
        merged: list[str] = []
        current = ""
        for part in parts:
            candidate = f"{current} {part}".strip() if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    merged.append(current)
                if len(part) > max_chars:
                    merged.extend(_split_by_words(part, max_chars))
                    current = ""
                else:
                    current = part
        if current:
            merged.append(current)
        return merged

    return _split_by_words(segment, max_chars)


def _split_by_words(text: str, max_chars: int) -> list[str]:
    """Découpe de secours par mots pour les blocs sans aucune ponctuation."""
    words = text.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def split_into_sentences(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """
    Découpe un long texte français en phrases prêtes pour la synthèse incrémentale :
    - Préserve les paragraphes (retours à la ligne).
    - Protège les abréviations courantes (M., Dr., etc.) et les nombres décimaux.
    - Redécoupe les phrases excessivement longues pour un démarrage quasi instantané.
    """
    if not text or not text.strip():
        return []

    sentences: list[str] = []
    placeholder = "\uE000"  # Caractère privé temporaire pour protéger les points

    # Normalise les retours chariot et découpe par paragraphes
    paragraphs = re.split(r"\r?\n+", text.strip())

    for paragraph in paragraphs:
        cleaned = re.sub(r"\s+", " ", paragraph).strip()
        if not cleaned or not _SPEAKABLE_RE.search(cleaned):
            continue

        # Protège les points des abréviations et nombres décimaux
        protected = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + placeholder, cleaned)
        protected = _DECIMAL_RE.sub(rf"\1{placeholder}\2", protected)

        raw_sentences = _SENTENCE_SPLIT_RE.split(protected)
        for raw in raw_sentences:
            restored = raw.replace(placeholder, ".").strip()
            if not restored or not _SPEAKABLE_RE.search(restored):
                continue
            sentences.extend(_split_long_segment(restored, max_chars))

    return sentences


# ---------------------------------------------------------------------------
# 3. Moteur Piper TTS (chargé une seule fois en RAM)
# ---------------------------------------------------------------------------
class PiperEngine:
    """Encapsule un modèle PiperVoice chargé en mémoire pour la synthèse directe en RAM."""

    def __init__(self, onnx_path: Path, config_path: Path) -> None:
        if PiperVoice is None:
            raise RuntimeError(
                "Le module 'piper-tts' est introuvable. "
                "Installez les dépendances avec : pip install -r requirements.txt\n"
                f"Détail : {PIPER_IMPORT_ERROR}"
            )

        self.onnx_path = onnx_path
        self.config_path = config_path
        self._lock = threading.Lock()
        self.voice = PiperVoice.load(str(onnx_path), config_path=str(config_path))
        self.sample_rate: int = int(getattr(self.voice.config, "sample_rate", 22050))

    def synthesize_to_int16(self, text: str, length_scale: float = 1.0) -> np.ndarray:
        """
        Synthétise une phrase en tableau numpy int16 (mono) directement en RAM.
        Aucune écriture disque.
        """
        with self._lock:
            chunks: list[np.ndarray] = []

            # API moderne (piper-tts >= 1.3 / piper1-gpl) : voice.synthesize + SynthesisConfig
            if SynthesisConfig is not None and hasattr(self.voice, "synthesize"):
                syn_config = SynthesisConfig(length_scale=float(length_scale))
                try:
                    for chunk in self.voice.synthesize(text, syn_config=syn_config):
                        if hasattr(chunk, "audio_int16_bytes"):
                            arr = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
                            if arr.size:
                                chunks.append(arr.copy())
                        elif hasattr(chunk, "audio_float_array"):
                            float_arr = np.clip(chunk.audio_float_array, -1.0, 1.0)
                            chunks.append((float_arr * 32767.0).astype(np.int16))
                        elif isinstance(chunk, (bytes, bytearray)):
                            arr = np.frombuffer(chunk, dtype=np.int16)
                            if arr.size:
                                chunks.append(arr.copy())
                    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int16)
                except TypeError:
                    # Fallback vers l'API legacy ci-dessous si la signature diffère
                    chunks.clear()

            # API legacy (piper-tts 1.2.x) : voice.synthesize_stream_raw
            if hasattr(self.voice, "synthesize_stream_raw"):
                raw_bytes = bytearray()
                for audio_bytes in self.voice.synthesize_stream_raw(
                    text, length_scale=float(length_scale)
                ):
                    raw_bytes.extend(audio_bytes)
                if not raw_bytes:
                    return np.empty(0, dtype=np.int16)
                return np.frombuffer(bytes(raw_bytes), dtype=np.int16).copy()

            raise RuntimeError(
                "Version de piper-tts non reconnue : ni 'synthesize' ni "
                "'synthesize_stream_raw' n'est disponible."
            )


# ---------------------------------------------------------------------------
# 4. Pipeline Producteur / Consommateur multi-threadé (RAM -> sounddevice)
# ---------------------------------------------------------------------------
class TTSPlayer:
    """
    Orchestre la synthèse en arrière-plan (producteur) et la lecture temps réel
    (consommateur) via queue.Queue, avec Pause/Reprise et Stop instantanés.
    """

    def __init__(
        self,
        engine: PiperEngine,
        on_progress: Optional[Callable[[int, int], None]] = None,
        on_finished: Optional[Callable[[bool], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.engine = engine
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._on_error = on_error

        self._speed: float = 1.0  # 1.0 = normal, >1 = plus rapide, <1 = plus lent
        self._speed_lock = threading.Lock()

        self._stop_event: Optional[threading.Event] = None
        self._pause_event: Optional[threading.Event] = None
        self._is_playing: bool = False
        self._is_paused: bool = False
        self._state_lock = threading.Lock()

    @property
    def is_playing(self) -> bool:
        with self._state_lock:
            return self._is_playing

    @property
    def is_paused(self) -> bool:
        with self._state_lock:
            return self._is_paused

    def set_speed(self, speed: float) -> None:
        """Définit la vitesse de lecture (0.5x à 2.0x). Appliqué dès la phrase suivante."""
        clamped = max(0.5, min(2.0, float(speed)))
        with self._speed_lock:
            self._speed = clamped

    def _get_length_scale(self) -> float:
        """Convertit la vitesse utilisateur en length_scale Piper (inversement proportionnel)."""
        with self._speed_lock:
            return 1.0 / self._speed

    def play(self, sentences: list[str]) -> None:
        """Démarre la lecture d'une liste de phrases dans deux threads dédiés."""
        self.stop()
        if not sentences:
            return

        stop_event = threading.Event()
        pause_event = threading.Event()
        pause_event.set()  # Non en pause au démarrage

        audio_queue: queue.Queue[Optional[tuple[int, np.ndarray]]] = queue.Queue(
            maxsize=QUEUE_MAXSIZE
        )

        with self._state_lock:
            self._stop_event = stop_event
            self._pause_event = pause_event
            self._is_playing = True
            self._is_paused = False

        producer = threading.Thread(
            target=self._producer_loop,
            args=(sentences, audio_queue, stop_event),
            name="PiperProducer",
            daemon=True,
        )
        consumer = threading.Thread(
            target=self._consumer_loop,
            args=(len(sentences), audio_queue, stop_event, pause_event),
            name="AudioConsumer",
            daemon=True,
        )

        producer.start()
        consumer.start()

    def toggle_pause(self) -> bool:
        """Bascule entre Pause et Reprise. Retourne True si désormais en pause."""
        with self._state_lock:
            if not self._is_playing or self._pause_event is None:
                return False
            if self._is_paused:
                self._is_paused = False
                self._pause_event.set()
            else:
                self._is_paused = True
                self._pause_event.clear()
            return self._is_paused

    def stop(self) -> None:
        """Arrête immédiatement la lecture et la pré-génération sans bloquer l'interface."""
        with self._state_lock:
            if self._stop_event is not None:
                self._stop_event.set()
            if self._pause_event is not None:
                self._pause_event.set()  # Débloque le consommateur s'il était en pause
            self._is_playing = False
            self._is_paused = False

    def _producer_loop(
        self,
        sentences: list[str],
        audio_queue: queue.Queue[Optional[tuple[int, np.ndarray]]],
        stop_event: threading.Event,
    ) -> None:
        try:
            for idx, sentence in enumerate(sentences, start=1):
                if stop_event.is_set():
                    break

                length_scale = self._get_length_scale()
                audio_data = self.engine.synthesize_to_int16(
                    sentence, length_scale=length_scale
                )

                if stop_event.is_set():
                    break

                if audio_data.size == 0:
                    continue

                # Insertion non bloquante vis-à-vis de stop_event
                while not stop_event.is_set():
                    try:
                        audio_queue.put((idx, audio_data), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            if not stop_event.is_set() and self._on_error:
                self._on_error(f"Erreur de synthèse Piper : {exc}")
        finally:
            # Envoie la sentinelle de fin (None) si le consommateur attend encore
            while not stop_event.is_set():
                try:
                    audio_queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def _consumer_loop(
        self,
        total_sentences: int,
        audio_queue: queue.Queue[Optional[tuple[int, np.ndarray]]],
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        stream: Optional[sd.OutputStream] = None
        was_stopped = False

        try:
            stream = sd.OutputStream(
                samplerate=self.engine.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=AUDIO_BLOCK_FRAMES,
            )
            stream.start()

            while not stop_event.is_set():
                try:
                    item = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                if item is None:
                    break

                sentence_idx, audio_data = item
                if self._on_progress and not stop_event.is_set():
                    self._on_progress(sentence_idx, total_sentences)

                # Lecture par petits blocs pour Pause/Stop ultra-réactifs
                pos = 0
                total_samples = audio_data.shape[0]
                while pos < total_samples:
                    if stop_event.is_set():
                        was_stopped = True
                        break

                    # Gestion propre de la pause sans couper la phrase en cours
                    if not pause_event.is_set():
                        stream.stop()
                        while not pause_event.is_set() and not stop_event.is_set():
                            pause_event.wait(timeout=0.05)
                        if stop_event.is_set():
                            was_stopped = True
                            break
                        stream.start()

                    end = min(pos + AUDIO_BLOCK_FRAMES, total_samples)
                    block = audio_data[pos:end].reshape(-1, 1)
                    stream.write(block)
                    pos = end

                if was_stopped:
                    break

            if stop_event.is_set():
                was_stopped = True

        except Exception as exc:
            was_stopped = True
            if not stop_event.is_set() and self._on_error:
                self._on_error(f"Erreur de lecture audio : {exc}")
        finally:
            if stream is not None:
                try:
                    if was_stopped:
                        stream.abort()
                    else:
                        stream.stop()
                    stream.close()
                except Exception:
                    pass

            with self._state_lock:
                # Ne réinitialise l'état que si aucune nouvelle session n'a pris le relais
                if self._stop_event is stop_event:
                    self._is_playing = False
                    self._is_paused = False

            if self._on_finished:
                self._on_finished(was_stopped)


# ---------------------------------------------------------------------------
# 5. Palette & Interface graphique CustomTkinter (minimaliste, style Win 11)
# ---------------------------------------------------------------------------
PALETTE = {
    "bg": ("#F4F6F9", "#0F1117"),
    "surface": ("#FFFFFF", "#181B23"),
    "subtle": ("#ECEFF4", "#232733"),
    "subtle_hover": ("#E1E6EE", "#2D3343"),
    "border": ("#E2E7F0", "#262B38"),
    "text": ("#111827", "#F3F4F6"),
    "text_muted": ("#64748B", "#94A3B8"),
    "text_placeholder": ("#94A3B8", "#64748B"),
    "accent": ("#2563EB", "#3B82F6"),
    "accent_hover": ("#1D4ED8", "#2563EB"),
    "danger_bg": ("#FEE2E2", "#3A1C22"),
    "danger_hover": ("#FECACA", "#4E222A"),
    "danger_text": ("#DC2626", "#F87171"),
    "dot_ready": ("#10B981", "#34D399"),
    "dot_playing": ("#2563EB", "#60A5FA"),
    "dot_paused": ("#F59E0B", "#FBBF24"),
    "dot_error": ("#EF4444", "#F87171"),
    "scrollbar": ("#CBD5E1", "#333A4D"),
    "scrollbar_hover": ("#94A3B8", "#47516B"),
}

SPEED_PRESETS = (1.0, 1.25, 1.5)
PLACEHOLDER_TEXT = "Collez votre texte ici… (Ctrl+V puis Ctrl+Entrée pour lancer la lecture)"


def _format_duration(word_count: int, speed: float) -> str:
    """Estime la durée de lecture en français (~155 mots/min à 1.0×)."""
    if word_count <= 0:
        return ""
    seconds = max(1, int(round((word_count / (155.0 * max(0.5, speed))) * 60.0)))
    minutes, secs = divmod(seconds, 60)
    if minutes == 0:
        return f"~{secs} s"
    if minutes < 60:
        return f"~{minutes} min {secs:02d} s"
    hours, mins = divmod(minutes, 60)
    return f"~{hours} h {mins:02d} min"


class LecteurTTSApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("system")
        ctk.set_default_color_theme("blue")

        self.title("Lecteur Vocal — Piper")
        self.geometry("920x660")
        self.minsize(720, 500)
        self.configure(fg_color=PALETTE["bg"])
        self._apply_window_icon()

        self.engine: Optional[PiperEngine] = None
        self.player: Optional[TTSPlayer] = None
        self._model_ready: bool = False
        self._placeholder_active: bool = False
        self._stats_after_id: Optional[str] = None
        self._preset_buttons: dict[float, ctk.CTkButton] = {}

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Charge le modèle ONNX une seule fois en arrière-plan pour ouvrir la fenêtre immédiatement
        self._load_model_async()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- 1. En-tête épuré ---
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, padx=26, pady=(20, 12), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        title_label = ctk.CTkLabel(
            header,
            text="Lecteur Vocal",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=PALETTE["text"],
            anchor="w",
        )
        title_label.grid(row=0, column=0, sticky="w")

        # Pilule statut / voix
        self.voice_pill = ctk.CTkFrame(
            header,
            fg_color=PALETTE["surface"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=999,
            height=28,
        )
        self.voice_pill.grid(row=0, column=1, padx=(14, 10), sticky="w")

        self.status_dot = ctk.CTkLabel(
            self.voice_pill,
            text="●",
            font=ctk.CTkFont(family="Segoe UI", size=10),
            text_color=PALETTE["dot_paused"],
            width=12,
        )
        self.status_dot.grid(row=0, column=0, padx=(10, 4), pady=3)

        self.model_badge = ctk.CTkLabel(
            self.voice_pill,
            text="Chargement du modèle…",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=PALETTE["text_muted"],
        )
        self.model_badge.grid(row=0, column=1, padx=(0, 12), pady=3)

        # Bouton bascule Sombre / Clair
        self.theme_btn = ctk.CTkButton(
            header,
            text=self._theme_button_label(),
            width=96,
            height=30,
            corner_radius=999,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color=PALETTE["surface"],
            hover_color=PALETTE["subtle_hover"],
            border_width=1,
            border_color=PALETTE["border"],
            text_color=PALETTE["text"],
            command=self._toggle_theme,
        )
        self.theme_btn.grid(row=0, column=2, sticky="e")

        # --- 2. Carte texte principale (centrée sur la lecture) ---
        text_card = ctk.CTkFrame(
            self,
            fg_color=PALETTE["surface"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=14,
        )
        text_card.grid(row=1, column=0, padx=26, pady=(0, 10), sticky="nsew")
        text_card.grid_columnconfigure(0, weight=1)
        text_card.grid_rowconfigure(0, weight=1)

        self.textbox = ctk.CTkTextbox(
            text_card,
            font=ctk.CTkFont(family="Segoe UI", size=15),
            wrap="word",
            fg_color="transparent",
            border_width=0,
            text_color=PALETTE["text"],
            scrollbar_button_color=PALETTE["scrollbar"],
            scrollbar_button_hover_color=PALETTE["scrollbar_hover"],
            padx=18,
            pady=14,
        )
        self.textbox.grid(row=0, column=0, padx=2, pady=(2, 0), sticky="nsew")

        # Interligne plus aéré façon lecteur moderne
        try:
            self.textbox._textbox.configure(spacing1=2, spacing2=4, spacing3=6)
        except Exception:
            pass

        # Séparateur fin + barre méta discrète en bas de la carte texte
        card_divider = ctk.CTkFrame(
            text_card, height=1, fg_color=PALETTE["border"], corner_radius=0
        )
        card_divider.grid(row=1, column=0, padx=14, sticky="ew")

        card_footer = ctk.CTkFrame(text_card, fg_color="transparent")
        card_footer.grid(row=2, column=0, padx=16, pady=6, sticky="ew")
        card_footer.grid_columnconfigure(0, weight=1)

        self.stats_label = ctk.CTkLabel(
            card_footer,
            text="0 mot",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=PALETTE["text_muted"],
            anchor="w",
        )
        self.stats_label.grid(row=0, column=0, sticky="w")

        self.clear_btn = ctk.CTkButton(
            card_footer,
            text="Effacer",
            width=72,
            height=26,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="transparent",
            hover_color=PALETTE["subtle"],
            text_color=PALETTE["text_muted"],
            command=self._on_clear,
        )
        self.clear_btn.grid(row=0, column=1, sticky="e")

        # Placeholder + mise à jour live du compteur de mots
        self._show_placeholder()
        self.textbox.bind("<FocusIn>", self._on_textbox_focus_in)
        self.textbox.bind("<FocusOut>", self._on_textbox_focus_out)
        self.textbox.bind("<KeyRelease>", self._schedule_stats_update)
        self.textbox.bind("<<Paste>>", self._on_textbox_paste)

        # --- 3. Barre de progression ultra-fine ---
        self.progress_bar = ctk.CTkProgressBar(
            self,
            height=4,
            corner_radius=2,
            fg_color=PALETTE["subtle"],
            progress_color=PALETTE["accent"],
        )
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=2, column=0, padx=32, pady=(0, 10), sticky="ew")

        # --- 4. Dock de contrôles flottant ---
        dock = ctk.CTkFrame(
            self,
            fg_color=PALETTE["surface"],
            border_width=1,
            border_color=PALETTE["border"],
            corner_radius=16,
        )
        dock.grid(row=3, column=0, padx=26, pady=(0, 10), sticky="ew")
        dock.grid_columnconfigure(4, weight=1)

        # Contrôles de transport compacts
        self.play_btn = ctk.CTkButton(
            dock,
            text="▶  Lire",
            width=102,
            height=36,
            corner_radius=10,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            text_color="#FFFFFF",
            command=self._on_play,
            state="disabled",
        )
        self.play_btn.grid(row=0, column=0, padx=(14, 6), pady=12)

        self.pause_btn = ctk.CTkButton(
            dock,
            text="⏸  Pause",
            width=108,
            height=36,
            corner_radius=10,
            font=ctk.CTkFont(family="Segoe UI", size=13),
            fg_color=PALETTE["subtle"],
            hover_color=PALETTE["subtle_hover"],
            text_color=PALETTE["text"],
            command=self._on_pause,
            state="disabled",
        )
        self.pause_btn.grid(row=0, column=1, padx=6, pady=12)

        self.stop_btn = ctk.CTkButton(
            dock,
            text="■  Stop",
            width=88,
            height=36,
            corner_radius=10,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color=PALETTE["danger_bg"],
            hover_color=PALETTE["danger_hover"],
            text_color=PALETTE["danger_text"],
            command=self._on_stop,
            state="disabled",
        )
        self.stop_btn.grid(row=0, column=2, padx=(6, 12), pady=12)

        # Séparateur vertical subtil
        v_sep = ctk.CTkFrame(dock, width=1, height=24, fg_color=PALETTE["border"])
        v_sep.grid(row=0, column=3, padx=4, pady=12)

        # Contrôle vitesse : presets rapides + curseur fin
        speed_frame = ctk.CTkFrame(dock, fg_color="transparent")
        speed_frame.grid(row=0, column=4, padx=(10, 14), pady=12, sticky="e")

        for col_idx, preset in enumerate(SPEED_PRESETS):
            label = f"{preset:g}×"
            btn = ctk.CTkButton(
                speed_frame,
                text=label,
                width=46,
                height=28,
                corner_radius=8,
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                command=lambda v=preset: self._apply_speed(v),
            )
            btn.grid(row=0, column=col_idx, padx=3)
            self._preset_buttons[preset] = btn

        self.speed_slider = ctk.CTkSlider(
            speed_frame,
            from_=0.5,
            to=2.0,
            number_of_steps=30,
            width=126,
            height=16,
            button_length=12,
            fg_color=PALETTE["subtle"],
            progress_color=PALETTE["accent"],
            button_color=PALETTE["accent"],
            button_hover_color=PALETTE["accent_hover"],
            command=self._on_speed_change,
        )
        self.speed_slider.set(1.0)
        self.speed_slider.grid(row=0, column=len(SPEED_PRESETS), padx=(12, 8))

        self.speed_value_label = ctk.CTkLabel(
            speed_frame,
            text="1.00×",
            width=44,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=PALETTE["text"],
            anchor="e",
        )
        self.speed_value_label.grid(row=0, column=len(SPEED_PRESETS) + 1)

        self._refresh_preset_styles(1.0)

        # --- 5. Pied de page minimaliste ---
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=4, column=0, padx=28, pady=(0, 14), sticky="ew")
        footer.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            footer,
            text="Initialisation du moteur Piper…",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=PALETTE["text_muted"],
            anchor="w",
        )
        self.status_label.grid(row=0, column=0, sticky="w")

        self.shortcut_hint = ctk.CTkLabel(
            footer,
            text="Ctrl+Entrée : Lire   •   Échap : Stop",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=PALETTE["text_muted"],
            anchor="e",
        )
        self.shortcut_hint.grid(row=0, column=1, sticky="e")

        self.reload_btn = ctk.CTkButton(
            footer,
            text="Recharger le modèle",
            width=148,
            height=28,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color=PALETTE["accent"],
            hover_color=PALETTE["accent_hover"],
            command=self._load_model_async,
        )
        # Affiché uniquement si le modèle est absent ou en erreur

        # Raccourcis clavier
        self.bind("<Control-Return>", lambda _e: self._on_play())
        self.bind("<Escape>", lambda _e: self._on_stop())

    # -----------------------------------------------------------------------
    # Thème Sombre / Clair
    # -----------------------------------------------------------------------
    @staticmethod
    def _theme_button_label() -> str:
        mode = ctk.get_appearance_mode().lower()
        return "☀  Clair" if mode == "dark" else "🌙  Sombre"

    def _toggle_theme(self) -> None:
        current = ctk.get_appearance_mode().lower()
        new_mode = "light" if current == "dark" else "dark"
        ctk.set_appearance_mode(new_mode)
        self.theme_btn.configure(text=self._theme_button_label())

    # -----------------------------------------------------------------------
    # Placeholder & compteur de mots / durée estimée
    # -----------------------------------------------------------------------
    def _show_placeholder(self) -> None:
        self._placeholder_active = True
        self.textbox.delete("1.0", tk.END)
        self.textbox.insert("1.0", PLACEHOLDER_TEXT)
        self.textbox.configure(text_color=PALETTE["text_placeholder"])

    def _clear_placeholder(self) -> None:
        if self._placeholder_active:
            self._placeholder_active = False
            self.textbox.delete("1.0", tk.END)
            self.textbox.configure(text_color=PALETTE["text"])

    def _get_text(self) -> str:
        if self._placeholder_active:
            return ""
        return self.textbox.get("1.0", "end-1c").strip()

    def _on_textbox_focus_in(self, _event: object = None) -> None:
        self._clear_placeholder()

    def _on_textbox_focus_out(self, _event: object = None) -> None:
        if not self.textbox.get("1.0", "end-1c").strip():
            self._show_placeholder()

    def _on_textbox_paste(self, _event: object = None) -> None:
        self._clear_placeholder()
        self._schedule_stats_update()

    def _schedule_stats_update(self, _event: object = None) -> None:
        if self._stats_after_id is not None:
            self.after_cancel(self._stats_after_id)
        self._stats_after_id = self.after(120, self._update_text_stats)

    def _update_text_stats(self) -> None:
        self._stats_after_id = None
        text = self._get_text()
        words = len(text.split()) if text else 0
        if words == 0:
            self.stats_label.configure(text="0 mot")
            return
        speed = round(float(self.speed_slider.get()), 2)
        duration = _format_duration(words, speed)
        word_label = "mot" if words == 1 else "mots"
        self.stats_label.configure(text=f"{words:,} {word_label}  •  {duration}".replace(",", " "))

    # -----------------------------------------------------------------------
    # Presets & curseur de vitesse
    # -----------------------------------------------------------------------
    def _refresh_preset_styles(self, active_speed: float) -> None:
        for preset, btn in self._preset_buttons.items():
            is_active = abs(active_speed - preset) < 0.015
            if is_active:
                btn.configure(
                    fg_color=PALETTE["accent"],
                    hover_color=PALETTE["accent_hover"],
                    text_color="#FFFFFF",
                )
            else:
                btn.configure(
                    fg_color=PALETTE["subtle"],
                    hover_color=PALETTE["subtle_hover"],
                    text_color=PALETTE["text_muted"],
                )

    def _apply_speed(self, speed: float) -> None:
        self.speed_slider.set(speed)
        self._on_speed_change(speed)

    def _on_speed_change(self, value: float) -> None:
        speed = round(float(value), 2)
        self.speed_value_label.configure(text=f"{speed:.2f}×")
        self._refresh_preset_styles(speed)
        if self.player is not None:
            self.player.set_speed(speed)
        self._update_text_stats()

    # -----------------------------------------------------------------------
    # Chargement asynchrone du modèle au démarrage
    # -----------------------------------------------------------------------
    def _load_model_async(self) -> None:
        self._model_ready = False
        self.reload_btn.grid_forget()
        self.shortcut_hint.grid(row=0, column=1, sticky="e")
        self.play_btn.configure(state="disabled")
        self.status_dot.configure(text_color=PALETTE["dot_paused"])
        self.model_badge.configure(
            text="Chargement du modèle…", text_color=PALETTE["text_muted"]
        )
        self.status_label.configure(
            text="Chargement du modèle ONNX en mémoire…",
            text_color=PALETTE["text_muted"],
        )

        threading.Thread(target=self._load_model_worker, daemon=True).start()

    def _load_model_worker(self) -> None:
        onnx_path, json_path = find_model_files(APP_DIR)
        if onnx_path is None or json_path is None:
            self.after(0, self._on_model_missing)
            return

        try:
            engine = PiperEngine(onnx_path, json_path)
            self.after(0, lambda: self._on_model_loaded(engine))
        except Exception as exc:
            err_msg = str(exc)
            self.after(0, lambda: self._on_model_error(err_msg))

    def _on_model_loaded(self, engine: PiperEngine) -> None:
        self.engine = engine
        self.player = TTSPlayer(
            engine=engine,
            on_progress=lambda idx, total: self.after(
                0, lambda: self._update_progress(idx, total)
            ),
            on_finished=lambda stopped: self.after(
                0, lambda: self._on_playback_finished(stopped)
            ),
            on_error=lambda msg: self.after(0, lambda: self._on_runtime_error(msg)),
        )
        self.player.set_speed(self.speed_slider.get())
        self._model_ready = True

        self.status_dot.configure(text_color=PALETTE["dot_ready"])
        self.model_badge.configure(
            text=engine.onnx_path.stem, text_color=PALETTE["text_muted"]
        )
        self.status_label.configure(
            text="Prêt.",
            text_color=PALETTE["text_muted"],
        )
        self.play_btn.configure(state="normal")

    def _on_model_missing(self) -> None:
        self._model_ready = False
        self.status_dot.configure(text_color=PALETTE["dot_error"])
        self.model_badge.configure(
            text="Modèle absent", text_color=PALETTE["danger_text"]
        )
        self.status_label.configure(
            text=f"Fichiers {DEFAULT_MODEL_NAME} et .onnx.json introuvables.",
            text_color=PALETTE["danger_text"],
        )
        self.shortcut_hint.grid_forget()
        self.reload_btn.grid(row=0, column=1, sticky="e")

        if not self._get_text():
            self._clear_placeholder()
            self.textbox.insert("1.0", MISSING_MODEL_GUIDE)
            self._update_text_stats()

    def _on_model_error(self, message: str) -> None:
        self._model_ready = False
        self.status_dot.configure(text_color=PALETTE["dot_error"])
        self.model_badge.configure(
            text="Erreur modèle", text_color=PALETTE["danger_text"]
        )
        self.status_label.configure(
            text=f"Erreur : {message}",
            text_color=PALETTE["danger_text"],
        )
        self.shortcut_hint.grid_forget()
        self.reload_btn.grid(row=0, column=1, sticky="e")

    # -----------------------------------------------------------------------
    # Actions utilisateur
    # -----------------------------------------------------------------------
    def _on_play(self) -> None:
        if not self._model_ready or self.player is None:
            return

        if self.player.is_playing and self.player.is_paused:
            self._on_pause()
            return

        text = self._get_text()
        if not text:
            self.status_label.configure(
                text="Aucun texte à lire. Collez un texte dans la zone ci-dessus.",
                text_color=PALETTE["text_muted"],
            )
            return

        sentences = split_into_sentences(text)
        if not sentences:
            self.status_label.configure(
                text="Le texte ne contient aucun mot prononçable.",
                text_color=PALETTE["text_muted"],
            )
            return

        self.player.set_speed(self.speed_slider.get())
        self.player.play(sentences)

        self.status_dot.configure(text_color=PALETTE["dot_playing"])
        self.progress_bar.set(0.0)
        self.pause_btn.configure(state="normal", text="⏸  Pause")
        self.stop_btn.configure(state="normal")
        self.status_label.configure(
            text=f"Préparation ({len(sentences)} phrase{'s' if len(sentences) > 1 else ''})…",
            text_color=PALETTE["text_muted"],
        )

    def _on_pause(self) -> None:
        if self.player is None or not self.player.is_playing:
            return

        paused = self.player.toggle_pause()
        if paused:
            self.status_dot.configure(text_color=PALETTE["dot_paused"])
            self.pause_btn.configure(text="▶  Reprendre")
            self.status_label.configure(text="En pause.")
        else:
            self.status_dot.configure(text_color=PALETTE["dot_playing"])
            self.pause_btn.configure(text="⏸  Pause")
            self.status_label.configure(text="Reprise de la lecture…")

    def _on_stop(self) -> None:
        if self.player is not None:
            self.player.stop()
        self.pause_btn.configure(state="disabled", text="⏸  Pause")
        self.stop_btn.configure(state="disabled")
        self.progress_bar.set(0.0)
        if self._model_ready:
            self.status_dot.configure(text_color=PALETTE["dot_ready"])
            self.status_label.configure(
                text="Lecture arrêtée.",
                text_color=PALETTE["text_muted"],
            )

    def _on_clear(self) -> None:
        if self.player is not None and self.player.is_playing:
            self._on_stop()
        self._clear_placeholder()
        self.textbox.delete("1.0", tk.END)
        self._update_text_stats()
        self.textbox.focus_set()
        if self._model_ready:
            self.status_label.configure(
                text="Texte effacé.",
                text_color=PALETTE["text_muted"],
            )

    # -----------------------------------------------------------------------
    # Callbacks UI depuis le pipeline audio
    # -----------------------------------------------------------------------
    def _update_progress(self, current: int, total: int) -> None:
        if self.player is not None and self.player.is_playing and not self.player.is_paused:
            self.progress_bar.set(current / max(1, total))
            self.status_label.configure(
                text=f"Lecture : phrase {current} / {total}",
                text_color=PALETTE["text_muted"],
            )

    def _on_playback_finished(self, was_stopped: bool) -> None:
        if self.player is not None and self.player.is_playing:
            return

        self.pause_btn.configure(state="disabled", text="⏸  Pause")
        self.stop_btn.configure(state="disabled")
        self.progress_bar.set(0.0 if was_stopped else 1.0)
        if self._model_ready:
            self.status_dot.configure(text_color=PALETTE["dot_ready"])
            self.status_label.configure(
                text="Lecture arrêtée." if was_stopped else "Lecture terminée.",
                text_color=PALETTE["text_muted"],
            )

    def _on_runtime_error(self, message: str) -> None:
        self.pause_btn.configure(state="disabled", text="⏸  Pause")
        self.stop_btn.configure(state="disabled")
        self.progress_bar.set(0.0)
        self.status_dot.configure(text_color=PALETTE["dot_error"])
        self.status_label.configure(
            text=message,
            text_color=PALETTE["danger_text"],
        )

    def _apply_window_icon(self) -> None:
        """Applique l'icône personnalisée + les propriétés Win11 d'épinglage barre des tâches."""
        if sys.platform != "win32":
            return

        def _configure_win32_taskbar() -> None:
            try:
                if ICON_PATH.is_file():
                    self.iconbitmap(str(ICON_PATH))

                self.update_idletasks()
                hwnd = ctypes.windll.user32.GetParent(self.winfo_id()) or self.winfo_id()
                _apply_win32_window_identity(hwnd)
            except Exception:
                pass

        _configure_win32_taskbar()
        # CustomTkinter réapplique son icône par défaut ~200 ms après l'init sous Windows
        self.after(260, _configure_win32_taskbar)

    def _on_close(self) -> None:
        if self.player is not None:
            self.player.stop()
        self.destroy()


def _apply_win32_window_identity(hwnd: int) -> None:
    """
    Configure l'icône Win32 (WM_SETICON) et les métadonnées AppUserModel (IPropertyStore)
    sur la fenêtre pour que Windows 11 affiche et épingle la bonne icône + commande.
    """
    if sys.platform != "win32" or not hwnd:
        return

    user32 = ctypes.windll.user32
    shell32 = ctypes.windll.shell32

    # 1. Force l'icône 32x32 (barre des tâches / Alt+Tab) et 16x16 (barre de titre) via Win32
    if ICON_PATH.is_file():
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        user32.LoadImageW.restype = ctypes.c_void_p
        user32.LoadImageW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SendMessageW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]

        hicon_big = user32.LoadImageW(None, str(ICON_PATH), IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        hicon_small = user32.LoadImageW(None, str(ICON_PATH), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        if hicon_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
        if hicon_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)

    # 2. Enregistre AppUserModelID + commande/icône de relance sur le HWND pour l'épinglage Win11
    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", GUID), ("pid", ctypes.c_uint32)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", ctypes.c_uint16),
            ("wReserved1", ctypes.c_uint16),
            ("wReserved2", ctypes.c_uint16),
            ("wReserved3", ctypes.c_uint16),
            ("pwszVal", ctypes.c_wchar_p),
            ("pad", ctypes.c_uint64),
        ]

    iid_prop_store = GUID(
        0x886D8EEB, 0x8CF2, 0x4446, (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99)
    )
    app_user_model_fmtid = GUID(
        0x9F4C2855, 0x9F79, 0x4B39, (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3)
    )

    shell32.SHGetPropertyStoreForWindow.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GUID),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHGetPropertyStoreForWindow.restype = ctypes.c_long

    store_ptr = ctypes.c_void_p()
    hr = shell32.SHGetPropertyStoreForWindow(
        hwnd, ctypes.byref(iid_prop_store), ctypes.byref(store_ptr)
    )
    if hr != 0 or not store_ptr.value:
        return

    try:
        vtable = ctypes.cast(store_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        set_value_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(PROPERTYKEY),
            ctypes.POINTER(PROPVARIANT),
        )(vtable[6])
        commit_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtable[7])
        release_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])

        pythonw = APP_DIR / ".venv" / "Scripts" / "pythonw.exe"
        exe_path = pythonw if pythonw.is_file() else Path(sys.executable)
        script_path = Path(__file__).resolve()

        VT_LPWSTR = 31
        props = [
            (5, APP_USER_MODEL_ID),
            (2, f'"{exe_path}" "{script_path}"'),
            (4, "Lecteur Vocal"),
        ]
        if ICON_PATH.is_file():
            props.append((3, f"{ICON_PATH},0"))

        for pid, value in props:
            pkey = PROPERTYKEY(app_user_model_fmtid, pid)
            pv = PROPVARIANT(vt=VT_LPWSTR, pwszVal=value)
            set_value_fn(store_ptr, ctypes.byref(pkey), ctypes.byref(pv))

        commit_fn(store_ptr)
        release_fn(store_ptr)
    except Exception:
        pass


def main() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                APP_USER_MODEL_ID
            )
        except Exception:
            pass

    app = LecteurTTSApp()
    app.mainloop()


if __name__ == "__main__":
    main()
