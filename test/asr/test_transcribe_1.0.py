from studylens.asr.transcriber import transcribe_audio
from studylens.paths import PROJECT_ROOT

audio_path = PROJECT_ROOT / "data/output/audio/JSONLoader.wav"
output_path = PROJECT_ROOT / "data/output/transcripts/JSONLoader.txt"

transcription = transcribe_audio(audio_path, output_path)

print(transcription)
