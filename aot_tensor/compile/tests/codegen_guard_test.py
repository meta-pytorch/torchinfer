# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Specialization guards that ``gen_tuner_meta_py``/``gen_tuner_meta_cpp`` render."""

import unittest

from aot_tensor.compile.tests import codegen_test
from aot_tensor.compile.triton.codegen import gen_tuner_meta_cpp, gen_tuner_meta_py


class SpecializationGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fixtures = codegen_test.CompilerTest("_create_mock_tuned_func")

    def test_empty_specialization_guard_is_always_true(self) -> None:
        """An autotuner keyed on no arguments has one cache entry with an
        empty key; its guard renders as an always-true condition, not as
        ``if :`` / ``if ()``."""
        func = self.fixtures._create_mock_tuned_func()
        func.cache = {(): next(iter(func.cache.values()))}
        func.key_idx = []
        unit = self.fixtures._create_mock_unit()

        py = gen_tuner_meta_py(func, tuner_fallback=False, unit=unit, backend="cuda")
        cpp = gen_tuner_meta_cpp(
            func, tuner_fallback=False, constant_types=unit.constant_types
        )

        self.assertIn("if True: return (64, 32, 32, 8,", py)
        self.assertNotIn("if :", py)
        self.assertIn("if (true) return std::make_tuple(64, 32, 32, 8, 2, 5);", cpp)
        self.assertNotIn("if ()", cpp)

    def test_keyed_specialization_guards_render_unchanged(self) -> None:
        func = self.fixtures._create_mock_tuned_func()
        unit = self.fixtures._create_mock_unit()

        py = gen_tuner_meta_py(func, tuner_fallback=False, unit=unit, backend="cuda")
        cpp = gen_tuner_meta_cpp(
            func, tuner_fallback=False, constant_types=unit.constant_types
        )

        self.assertIn("if N == 256 and K == 1024: return (64, 32, 32, 8,", py)
        self.assertNotIn("True", py.split("def _addmm_fwd_meta(")[1])
        self.assertIn(
            "if (N == 256 && K == 1024) return std::make_tuple(64, 32, 32, 8, 2, 5);",
            cpp,
        )
        self.assertNotIn("if (true)", cpp)
