import librosa
import noisereduce as nr

def preprocess_audio(path):
    audio, sr = librosa.load(path, sr=16000)
    audio = nr.reduce_noise(y=audio, sr=sr)
    audio, _ = librosa.effects.trim(audio)
    return audio, sr
