#!/bin/zsh
# Pull the PC's voice sample sets (Drive tts/ab-voices/ab-20261017.tar) into work/ab/voices-20261017 and register every
# system in work/ab/registry.json for the blind A/B page, then rebuild work/ab/systems.json.
cd /Users/arif/Desktop/Projects/AzCall
D=work/ab/voices-20261017; mkdir -p $D
rclone copyto gdrive:AzCall-backup/tts/ab-voices/ab-20261017.tar /tmp/ab-voices.tar 2>&1 | grep -v NOTICE
tar -xf /tmp/ab-voices.tar -C $D --strip-components 1 && rm /tmp/ab-voices.tar
python3 - <<PY
import json; from pathlib import Path
reg_p = Path("work/ab/registry.json"); reg = json.loads(reg_p.read_text())
for sysdir in sorted(Path("$D").iterdir()):
    if sysdir.is_dir():
        reg[sysdir.name] = {k: str(sysdir / k) for k in ("t", "d", "l") if (sysdir / k).is_dir()}
        print(sysdir.name, {k: len(list((sysdir / k).glob("*.wav"))) for k in ("t", "d", "l")})
reg_p.write_text(json.dumps(reg, indent=1))
PY
python3 tools/voice-recorder/build_ab.py | tail -3
