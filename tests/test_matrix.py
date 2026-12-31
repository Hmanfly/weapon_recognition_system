import numpy as np
from matplotlib.figure import Figure

from src.evaluation.metrics import plot_matrix


def test_large_matrix_marks_only_errors(tmp_path, monkeypatch):
    matrix = np.eye(38, dtype=int) * 150
    matrix[0, 11], matrix[13, 0], matrix[33, 17] = 4, 12, 1
    original = matrix.copy()
    annotations = {}

    def capture(figure, *args, **kwargs):
        for text in figure.axes[0].texts:
            annotations[text.get_position()] = text.get_text()

    monkeypatch.setattr(Figure, "savefig", capture)
    plot_matrix(matrix, list(map(str, range(38))), tmp_path / "test.png")
    assert annotations == {(11, 0): "4", (0, 13): "12", (17, 33): "1"}
    np.testing.assert_array_equal(matrix, original)
