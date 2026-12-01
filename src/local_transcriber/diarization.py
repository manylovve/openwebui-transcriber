import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sherpa_onnx

from .media import RATE


def speech_windows(turns, sample_count):
    speaker_numbers = {}
    boundaries = defaultdict(Counter)
    for turn in turns:
        start = max(0, round(turn.start * RATE))
        end = min(sample_count, round(turn.end * RATE))
        if start >= end:
            continue
        speaker = speaker_numbers.setdefault(turn.speaker, len(speaker_numbers) + 1)
        boundaries[start][speaker] += 1
        boundaries[end][speaker] -= 1

    windows = []
    active = Counter()
    previous = 0
    for offset, changes in sorted(boundaries.items()):
        speakers = tuple(sorted(active))
        if speakers:
            if windows and windows[-1][1:] == (previous, speakers):
                windows[-1] = (windows[-1][0], offset, speakers)
            else:
                windows.append((previous, offset, speakers))
        active.update(changes)
        active = +active
        previous = offset
    return windows


def speaker_label(speakers):
    if len(speakers) == 1:
        return f"Спикер {speakers[0]}"
    return f"Спикеры {', '.join(map(str, speakers))} (перекрытие голосов)"


class Diarization:
    def __init__(self):
        segmentation = Path(os.environ["DIARIZATION_SEGMENTATION"])
        embedding = Path(os.environ["DIARIZATION_EMBEDDING"])
        if not segmentation.is_file() or not embedding.is_file():
            raise RuntimeError("Diarization model files are required")
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(segmentation)
                ),
                num_threads=2,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding), num_threads=2
            ),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.65),
            min_duration_on=0.2,
            min_duration_off=0.35,
        )
        if not config.validate():
            raise RuntimeError("Invalid diarization configuration")
        self.diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)

    def speech(self, samples):
        if not len(samples) or (samples.min() > -32 and samples.max() < 32):
            return []
        normalized = samples.astype(np.float32)
        normalized /= 32768
        result = self.diarizer.process(normalized)
        return list(result.sort_by_start_time())
