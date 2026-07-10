import numpy as np

from scripts.diagnose_policy_kl import policy_kl_stats


def test_policy_kl_stats_reports_agreement_and_label_nll():
    teacher = np.array([
        [3.0, 1.0, -2.0],
        [0.0, 4.0, 1.0],
    ], dtype=np.float32)
    student = np.array([
        [2.5, 0.5, -1.0],
        [0.0, 0.5, 3.5],
    ], dtype=np.float32)
    masks = np.array([
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ], dtype=np.float32)
    actions = np.array([0, 1], dtype=np.int64)

    stats = policy_kl_stats(teacher, student, masks, top_k=2, actions=actions)

    assert stats["rows"] == 2.0
    assert stats["label_rows"] == 2.0
    assert stats["top1_agreement"] == 0.5
    assert stats["teacher_top1_in_student_top2"] == 1.0
    assert stats["student_top1_in_teacher_top2"] == 1.0
    assert stats["kl_teacher_student"] > 0.0
    assert stats["kl_student_teacher"] > 0.0
    assert stats["js_divergence"] > 0.0
    assert stats["teacher_label_nll"] < stats["student_label_nll"]
    assert stats["teacher_label_probability"] > stats["student_label_probability"]
    assert stats["teacher_label_top2"] == 1.0
    assert stats["student_label_top2"] == 1.0


def test_policy_kl_stats_ignores_rows_without_legal_actions():
    teacher = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    student = np.array([[0.0, 1.0], [1.5, 0.5]], dtype=np.float32)
    masks = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

    stats = policy_kl_stats(teacher, student, masks, top_k=1)

    assert stats["rows"] == 1.0
