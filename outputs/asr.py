import json
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

base = next(Path("work").glob("sherpa-onnx-sense*"))
rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=str(base / "model.int8.onnx"),
    tokens=str(base / "tokens.txt"),
    num_threads=3,
    use_itn=True,
)
out = {}
for p in sorted(Path("work/data").glob("*.wav")):
    with wave.open(str(p)) as wav:
        s = rec.create_stream()
        s.accept_waveform(
            16000,
            np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
                "float32"
            )
            / 32768,
        )
        rec.decode_stream(s)
        out[p.stem] = s.result.text.strip()
Path("work/asr.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
print(list(out.items())[:4])
