import numpy as np
import pytest
import torch
from pyannote.database import registry
from scipy.io import wavfile

from pyannote.audio.core.plda import PLDA
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.audio.models.segmentation import PyanNet
from pyannote.audio.pipelines import SpeakerDiarization


@pytest.fixture()
def segmentation_model():
    torch.manual_seed(0)
    model = PyanNet()
    model.specifications = Specifications(
        problem=Problem.MONO_LABEL_CLASSIFICATION,
        resolution=Resolution.FRAME,
        duration=5.0,
        classes=["speaker#1", "speaker#2", "speaker#3"],
        powerset_max_classes=2,
        permutation_invariant=True,
    )
    model.build()
    model.eval()
    return model


@pytest.fixture()
def plda(tmp_path):
    """Identity PLDA (only needed to instantiate the pipeline)"""
    dimension = 4
    np.savez(
        tmp_path / "xvec_transform.npz",
        mean1=np.zeros(dimension),
        mean2=np.zeros(dimension),
        lda=np.eye(dimension),
    )
    np.savez(
        tmp_path / "plda.npz",
        mu=np.zeros(dimension),
        tr=np.eye(dimension),
        psi=np.ones(dimension),
    )
    return PLDA(
        tmp_path / "xvec_transform.npz",
        tmp_path / "plda.npz",
        lda_dimension=dimension,
    )


def test_oracle_clustering_does_not_need_embeddings(segmentation_model, plda):
    """
    Make sure SpeakerDiarization with OracleClustering runs end to end even though
    no speaker embedding model is loaded in that case.
    """

    protocol = registry.get_protocol("Debug.SpeakerDiarization.Debug")
    reference = next(protocol.development())
    sample_rate, waveform = wavfile.read(f"tests/data/{reference['uri']}.wav")
    file = {
        "uri": reference["uri"],
        "waveform": torch.from_numpy(waveform).unsqueeze(0),
        "sample_rate": sample_rate,
        "annotation": reference["annotation"],
    }

    pipeline = SpeakerDiarization(
        segmentation=segmentation_model,
        plda=plda,
        clustering="OracleClustering",
    ).instantiate({"segmentation": {"min_duration_off": 0.0}})

    output = pipeline(file)

    assert output.speaker_embeddings is None
    assert set(output.speaker_diarization.labels()) <= set(file["annotation"].labels())
