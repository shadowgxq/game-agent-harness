"""Only synthetic minimap coordinates. No access to a live desktop."""
import pytest

from scripts.maple_manual_check import TaskStop, assess


def sample(dx):
    return [(t, 52 + (dx if t > 300 else 0), 91) for t in range(0, 1400, 25)]


def test_right_arrow_requires_persistent_displacement():
    assert assess(sample(5), 250, 750)["right_visible"]
    assert not assess(sample(0), 250, 750)["right_visible"]
    assert not assess(sample(-3), 250, 750)["right_visible"]
    points = sample(4)
    points[-1] = (1375, 52, 91)
    assert not assess(points, 250, 750)["right_visible"]


def test_manual_sample_rejects_unstable_or_incomplete_evidence():
    with pytest.raises(TaskStop, match="unstable_baseline"):
        assess(sample(3), 400, 750)
    with pytest.raises(TaskStop, match="insufficient_feedback"):
        assess(sample(3), 250, 1150)
    points = sample(4)
    points[-1] = (1375, 56, 100)
    with pytest.raises(TaskStop, match="platform_changed"):
        assess(points, 250, 750)
