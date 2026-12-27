import soundfile
import torch

from ..InferenceInterfaces.InferenceArchitectures.InferenceFastSpeech2 import FastSpeech2
from ..InferenceInterfaces.InferenceArchitectures.InferenceHiFiGAN import HiFiGANGenerator
from ..Preprocessing.ArticulatoryCombinedTextFrontend import ArticulatoryCombinedTextFrontend
from ..Preprocessing.ArticulatoryCombinedTextFrontend import get_language_id


class AnonFastSpeech2(torch.nn.Module):

    def __init__(self,
                 path_to_hifigan_model,
                 path_to_fastspeech_model,
                 path_to_embed_model=None,
                 device="cpu",
                 language="en",
                 noise_reduce=False):
        super().__init__()
        self.device = device
        self.text2phone = ArticulatoryCombinedTextFrontend(
            language=language,
            add_silence_to_end=True
        )

        checkpoint = torch.load(
            path_to_fastspeech_model,
            map_location="cpu"
        )

        self.phone2mel = FastSpeech2(
            weights=checkpoint["model"],
            lang_embs=None
        ).to(torch.device(device))

        self.mel2wav = HiFiGANGenerator(
            path_to_weights=path_to_hifigan_model
        ).to(torch.device(device))

        self.default_utterance_embedding = checkpoint["default_emb"].to(self.device)

        self.phone2mel.eval()
        self.mel2wav.eval()

        # 该 checkpoint 为英文单语模型；不传语言 ID，避免构造不存在的语言嵌入层。
        self.lang_id = None
        self.to(torch.device(device))

    def forward(self,
                text,
                view=False,
                duration_scaling_factor=1.0,
                pitch_variance_scale=1.0,
                energy_variance_scale=1.0,
                durations=None,
                pitch=None,
                energy=None,
                text_is_phonemes=False):
        with torch.no_grad():
            phones = self.text2phone.string_to_tensor(
                text,
                input_phonemes=text_is_phonemes
            ).to(torch.device(self.device))

            mel, durations, pitch, energy = self.phone2mel(
                phones,
                return_duration_pitch_energy=True,
                utterance_embedding=self.default_utterance_embedding,
                durations=durations,
                pitch=pitch,
                energy=energy,
                lang_id=self.lang_id
            )

            mel = mel.transpose(0, 1)
            wave = self.mel2wav(mel)

        return wave

    def anonymize_to_file(self,
                          text,
                          text_is_phonemes,
                          target_speaker_embedding,
                          path_to_result_file):
        assert text.strip() != ""
        assert path_to_result_file.endswith(".wav")

        self.default_utterance_embedding = target_speaker_embedding.to(self.device)
        wav = self(
            text=text,
            text_is_phonemes=text_is_phonemes
        )
        soundfile.write(
            file=path_to_result_file,
            data=wav.cpu().numpy(),
            samplerate=48000
        )
