# ShotLab V0.2.3
Close ShotLab, back up C:\ShotLab, and copy the Python files from this package into it. Keep your existing .venv, model, captures and court profile. Launch using Launch.bat. Adaptive detection uses confidence 0.15 and input size 960 during acquisition, otherwise your configured confidence and size 640. Color assistance is restricted to a recent AI-seeded track. Raw video and timestamp CSV are retained; a timed AVI copy is generated on stopping recording, using mean measured FPS (not variable frame timing).

Offline regression: copy the original AVI and its matching recording timestamp CSV to C:\ShotLab\captures. From PowerShell in C:\ShotLab run:

```
.\.venv\Scripts\python.exe offline.py captures\20261207_004619_216400.avi --timestamps captures\20261207_004619_216400.csv --output captures\offline_adaptive.csv
.\.venv\Scripts\python.exe offline.py captures\20261207_004619_216400.avi --timestamps captures\20261207_004619_216400.csv --baseline --output captures\offline_fixed.csv
```

The fixed mode disables adaptive detection and color assistance, but uses the updated tracker, so it is not an exact V0.2.2 baseline. Use --confidence and --imgsz to vary settings. Offline mode processes every recorded frame sequentially and uses original host timestamps, not AVI playback FPS. Upload both output CSVs. Windows and GPU execution have not been tested here. Independent AI/optical workers remain deferred. No physical accuracy claims.
