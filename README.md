# ROBO-SPIDER Acoustic Processing Simulation

## Files
- `acoustic_simulation.py`: Main script implementing ambulance detection logic.
- `requirements.txt`: Python dependencies.
- `data/`: Place input WAV files here.
- `outputs/`: Generated plots are saved here.

## Setup
```powershell
pip install -r requirements.txt
```

## Input WAV files
Place files with these default names:
- `data/street_noise.wav`
- `data/ambulance_siren.wav`

If files are missing, the script runs in synthetic demo mode.

## Run
```powershell
python acoustic_simulation.py
```

## Useful options
```powershell
python acoustic_simulation.py --noise-ratio 0.7 --min-band-energy-db -40 --contrast-threshold-db 10 --consecutive-frames 12
python acoustic_simulation.py --noise data/my_noise.wav --siren data/my_siren.wav
python acoustic_simulation.py --animate --beep-on-detect
```

## Realtime-style animation mode
- `--animate`: Opens a looping realtime-style monitor with waveform cursor, spectrogram cursor, and LED alert indicator.
- `--beep-on-detect`: Plays a short beep when siren detection turns ON (Windows).
- `--no-show-animation`: Debug mode to skip opening the UI window.

## City Traffic Simulation (Pygame)
A standalone city simulator is available in `city_simulation.py`.

Features:
- Four traffic lights (2x2 intersections) with timed cycles.
- Moving vehicles that stop at red/yellow and continue on green.
- Random ambulance events with traffic-light priority override.
- Ambulance control modes (`idle`, `preempting`, `active`, `recovery`).
- Pedestrian agents with signal-aware crossing behavior.
- Robot camera LED night behavior (`off`, `dim`, `bright`, `pulse`).
- Real-time gas and noise generation with intermittent gas hotspot events.
- Edge packet simulation with queue, latency, and drop tracking.
- Left/right dashboards plus recent event feed.
- Optional JSONL telemetry logging for replay and analysis.

Run with defaults:
```powershell
python city_simulation.py
```

Useful options:
```powershell
python city_simulation.py --gas-threshold 70 --noise-threshold 80 --seed 7
python city_simulation.py --fps 60
python city_simulation.py --headless --max-seconds 10
python city_simulation.py --telemetry-file outputs/city_telemetry.jsonl
python city_simulation.py --no-pedestrians
python city_simulation.py --no-edge-pipeline
python city_simulation.py --car-spawn-rate 3.5 --pedestrian-spawn-rate 0.9
python city_simulation.py --manual-time-mode --start-hour 22 --day-cycle-seconds 150
```

Default alert thresholds:
- Gas alert: `> 70`
- Noise alert: `> 80 dB`

Controls:
- `Left` / `Right`: manually spawn ambulance on horizontal lanes.
- `Up` / `Down`: manually spawn ambulance on vertical lanes.
- `A`: manual ambulance spawn on any available lane.
- `Q` / `W`: increase / decrease car spawn frequency.
- `E` / `R`: increase / decrease pedestrian spawn frequency.
- `[` / `]`: decrease / increase hour (enters manual time mode).
- `T`: toggle auto/manual time mode.
- `D` / `N`: quick day / night hour presets.
- `Z` / `X`: speed up / slow down day-night cycle in auto mode.
- `0`: reset runtime controls to defaults.
- `Esc` or window close to quit.
