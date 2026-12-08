import numpy as np
from pyannote.core import Annotation, Segment, SlidingWindow, SlidingWindowFeature

from pyannote.audio.pipelines.clustering import (
    AgglomerativeClustering,
    OracleClustering,
    VBxClustering,
)
from pyannote.audio.pipelines.utils import oracle_segmentation


def test_agglomerative_clustering_num_cluster():
    """
    Make sure AgglomerativeClustering doesn't "over-merge" clusters when initial
    clustering already matches target num_clusters, cf
    https://github.com/pyannote/pyannote-audio/issues/1525
    """

    # 2 embeddings different enough
    embeddings = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 1.0, 2.0]])

    # clustering with params that should yield 1 cluster per embedding
    clustering = AgglomerativeClustering().instantiate(
        {
            "method": "centroid",
            "min_cluster_size": 0,
            "threshold": 0.0,
        }
    )

    # request 2 clusters
    clusters = clustering.cluster(
        embeddings=embeddings, min_clusters=2, max_clusters=2, num_clusters=2
    )
    assert np.array_equal(clusters, np.array([0, 1]))


class IdentityPLDA:
    """Minimal stand-in for PLDA (identity transform into PLDA space)"""

    def __init__(self, dimension: int):
        self.phi = np.ones(dimension)

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        return embeddings


def test_vbx_clustering_more_clusters_than_embeddings():
    """
    Make sure VBxClustering does not crash when more clusters are requested
    than there are embeddings to cluster (e.g. `num_speakers` larger than
    what a short file can provide) and caps the number of clusters instead.
    """

    num_chunks, num_frames, num_speakers, dimension = 3, 10, 1, 4

    # 3 (orthogonal) embeddings
    embeddings = np.eye(dimension)[:num_chunks, np.newaxis, :]
    segmentations = SlidingWindowFeature(
        np.ones((num_chunks, num_frames, num_speakers)),
        SlidingWindow(start=0.0, duration=10.0, step=1.0),
    )

    clustering = VBxClustering(plda=IdentityPLDA(dimension)).instantiate(
        {"threshold": 0.6, "Fa": 0.07, "Fb": 0.8}
    )

    # request 5 clusters
    hard_clusters, soft_clusters, centroids = clustering(
        embeddings,
        segmentations=segmentations,
        num_clusters=5,
        min_clusters=5,
        max_clusters=5,
    )

    assert centroids.shape == (num_chunks, dimension)
    assert soft_clusters.shape == (num_chunks, num_speakers, num_chunks)
    assert np.array_equal(np.sort(hard_clusters.ravel()), np.arange(num_chunks))


def test_oracle_clustering_covers_last_chunk():
    """
    Make sure oracle segmentation produces the same chunks as `Inference`, including
    its last (padded) chunk, so that OracleClustering also clusters speakers of the
    final part of files whose duration is not aligned with the sliding window.
    """

    window = SlidingWindow(start=0.0, duration=10.0, step=1.0)
    frames = SlidingWindow(start=0.0, duration=0.02, step=0.02)

    annotation = Annotation(uri="file")
    annotation[Segment(0.0, 20.0)] = "A"
    annotation[Segment(24.0, 25.5)] = "B"

    # `Inference` would slide 16 complete chunks over this 25.5s file,
    # and a 17th (padded) chunk covering the last 0.5s
    file = {"uri": "file", "annotation": annotation, "duration": 25.5}
    oracle = oracle_segmentation(file, window, frames=frames)
    num_chunks, _, num_speakers = oracle.data.shape
    assert num_chunks == 17
    assert num_speakers == 2

    # speaker B is active at the very end of the last chunk...
    last_chunk = window[num_chunks - 1]
    assert np.all(oracle.data[-1, frames.closest_frame(25.0 - last_chunk.start), 1])
    # ... and nothing is active beyond the end of the file
    assert not np.any(oracle.data[-1, frames.closest_frame(26.0 - last_chunk.start) :])

    # OracleClustering assigns speaker B of the last chunk to cluster #1
    segmentations = SlidingWindowFeature(oracle.data[:, :, ::-1].copy(), window)
    hard_clusters, _, _ = OracleClustering()(
        segmentations=segmentations, file=file, frames=frames
    )
    assert hard_clusters.shape == (17, 2)
    assert hard_clusters[-1, 0] == 1

    # files shorter than one chunk lead to one (padded) chunk
    file = {
        "uri": "file",
        "annotation": annotation.crop(Segment(0, 8.0)),
        "duration": 8.0,
    }
    oracle = oracle_segmentation(file, window, frames=frames)
    assert oracle.data.shape[0] == 1
