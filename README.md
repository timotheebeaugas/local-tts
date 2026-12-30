# Lecteur TTS Local (Français — Piper)

Application de bureau Windows 11 ultra-rapide pour lire de longs textes en français grâce au moteur neuronal **Piper TTS**, avec lecture directe depuis la RAM (`sounddevice` + `numpy`, sans fichier temporaire) et interface minimaliste (`CustomTkinter`).

## Installation

Dans un terminal PowerShell à la racine du projet :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Télécharger la voix française (Piper)

Placez les deux fichiers `.onnx` et `.onnx.json` de la voix **Siwis Medium** directement dans ce dossier (ou dans un sous-dossier `models/`) :

- **Méthode rapide (CLI Piper)** :
  ```powershell
  python -m piper.download_voices fr_FR-siwis-medium
  ```

- **Méthode manuelle (Hugging Face)** :  
  Téléchargez les deux fichiers depuis [`rhasspy/piper-voices` — `fr_FR-siwis-medium`](https://huggingface.co/rhasspy/piper-voices/tree/main/fr/fr_FR/siwis/medium) :
  - `fr_FR-siwis-medium.onnx`
  - `fr_FR-siwis-medium.onnx.json`

## Lancer l'application

```powershell
python lecteur.py
```

**Raccourcis clavier** : `Ctrl + Entrée` pour lancer la lecture, `Échap` pour arrêter immédiatement.

## Ajouter au Menu Démarrer & à la Barre des tâches (sans recompiler)

Pour lancer l'application directement depuis Windows 11 **sans fenêtre de terminal** et tout en profitant automatiquement des futures mises à jour de `lecteur.py` (aucun `.exe` à recompiler) :

```powershell
.\.venv\Scripts\python.exe creer_raccourci.py
```

Cela génère l'icône `app_icon.ico` et installe le raccourci **Lecteur Vocal** dans le Menu Démarrer et dans ce dossier. Tu peux ensuite chercher **Lecteur Vocal** dans le Menu Démarrer → clic droit → **Épingler à la barre des tâches**.
