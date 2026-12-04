import numpy as np
import pytest

from kerneloom.contracts import ContractError, write_json
from kerneloom.tasks import classification


def fixture(tmp_path):
    ref = [{"scores": np.array([[3.0, 1.0, 0.0], [0.0, 2.0, 1.0]])}]
    cand = [{"scores": np.array([[3.0, 1.0, 0.0], [2.0, 0.0, 1.0]])}]
    samples = [{"id": "a", "condition": "walk"}]
    path = tmp_path / "labels.json"
    write_json(path, {"version": 1, "labels": {"a": [0, 1]}})
    return ref, cand, samples, path


def test_classification_batch_confusion_and_absent_class(tmp_path):
    result = classification(*fixture(tmp_path), "scores")
    assert result["reference"]["accuracy"] == 1
    assert result["candidate"]["accuracy"] == 0.5
    assert result["candidate"]["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 0]]
    assert result["candidate"]["macro_f1"] == pytest.approx(2 / 9)
    assert result["accuracy_delta"] == -0.5
    assert result["by_condition"]["walk"]["candidate"]["examples"] == 2


@pytest.mark.parametrize(
    "labels", [{"wrong": [0, 1]}, {"a": [0]}, {"a": [True, 1]}, {"a": [0, 3]}, {"a": [0, -1]}]
)
def test_labels_cannot_silently_misalign(tmp_path, labels):
    ref, cand, samples, path = fixture(tmp_path)
    write_json(path, {"version": 1, "labels": labels})
    with pytest.raises(ContractError):
        classification(ref, cand, samples, path, "scores")


def test_scores_must_be_explicit_finite_class_matrix(tmp_path):
    args = fixture(tmp_path)
    with pytest.raises(ContractError, match="not found"):
        classification(*args, "embedding")
    args[1][0]["scores"][0, 0] = np.nan
    with pytest.raises(ContractError, match="finite"):
        classification(*args, "scores")


def test_dense_classification_output_budget_prevents_quadratic_allocation(tmp_path):
    path = tmp_path / "labels.json"
    write_json(path, {"version": 1, "labels": {"a": [0]}})
    scores = [{"scores": np.zeros((1, 10000), dtype="f4")}]
    with pytest.raises(ContractError, match="output budget"):
        classification(scores, scores, [{"id": "a", "condition": "normal"}], path, "scores")


def test_empty_classification_batch_rejected(tmp_path):
    path = tmp_path / "labels.json"
    write_json(path, {"version": 1, "labels": {"a": []}})
    scores = [{"scores": np.zeros((0, 3), dtype="f4")}]
    with pytest.raises(ContractError, match="classification requires"):
        classification(scores, scores, [{"id": "a", "condition": "normal"}], path, "scores")
