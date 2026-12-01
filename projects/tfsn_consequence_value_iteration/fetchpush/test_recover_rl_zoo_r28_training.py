from __future__ import annotations

import unittest

from .recover_rl_zoo_r28_training import _constant_schedule_audit


class _ConstantSchedule:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, _progress_remaining: float) -> float:
        return self.value


class _LinearSchedule:
    def __call__(self, progress_remaining: float) -> float:
        return progress_remaining


class R28TrainingRecoveryTests(unittest.TestCase):
    def test_constant_schedule_is_recorded_as_its_numeric_value(self):
        report = _constant_schedule_audit(_ConstantSchedule(0.001), 0.001)
        self.assertEqual(report["constant_value"], 0.001)
        self.assertEqual(report["values"], [0.001, 0.001, 0.001])

    def test_scalar_learning_rate_is_supported(self):
        report = _constant_schedule_audit(0.001, 0.001)
        self.assertEqual(report["constant_value"], 0.001)

    def test_nonconstant_or_wrong_schedule_is_rejected(self):
        with self.assertRaises(RuntimeError):
            _constant_schedule_audit(_LinearSchedule(), 0.001)


if __name__ == "__main__":
    unittest.main()
