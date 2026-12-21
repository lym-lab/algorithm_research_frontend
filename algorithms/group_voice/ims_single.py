# Uses the authors' 2022 Hugging Face demo modules without importing their Gradio launcher.
import os,sys,torch
sys.path.insert(0,os.getcwd())
from pathlib import Path
from scipy.io import wavfile
from demo_inference.demo_tts import DemoTTS
from demo_inference.demo_asr import DemoASR
from demo_inference.demo_anonymization import DemoAnonymizer
device='cuda' if torch.cuda.is_available() else 'cpu'
sr,x=wavfile.read(sys.argv[1]);x=x.astype('float32')/32768
tts=DemoTTS(model_paths=Path('models/tts'),model_tag='Libri100',device=device)
asr=DemoASR(model_path=Path('models/asr'),model_tag='phones',device=device)
anon=DemoAnonymizer(model_path=Path('models/anonymization'),model_tag='pool',device=device)
with torch.no_grad():
    phones=asr.recognize_speech(x,sr)
    speaker=anon.anonymize_embedding(x,sr)
    y=tts.read_text(transcription=phones,speaker_embedding=speaker,text_is_phonemes=True)
    wavfile.write(sys.argv[2],48000,(y.cpu().numpy().reshape(-1).clip(-1,1)*32767).astype('int16'))
