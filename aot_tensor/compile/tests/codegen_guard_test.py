# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Specialization guards rendered by ``gen_tuner_meta_py``."""

import unittest

from aot_tensor.compile.tests import codegen_test
from aot_tensor.compile.triton.codegen import gen_tuner_meta_py


class SpecializationGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fixtures = codegen_test.CompilerTest("_create_mock_tuned_func")

    def test_empty_specialization_guard_is_always_true(self) -> None:
        """An autotuner keyed on no arguments has one cache entry with an
        empty key; its guard renders as an always-true condition, not as
        ``if :``."""
        func = self.fixtures._create_mock_tuned_func()
        func.cache = {(): next(iter(func.cache.values()))}
        func.key_idx = []
        unit = self.fixtures._create_mock_unit()

        py = gen_tuner_meta_py(func, tuner_fallback=False, unit=unit, backend="cuda")

        self.assertIn("if True: return (64, 32, 32, 8,", py)
        self.assertNotIn("if :", py)

    def test_keyed_specialization_guards_render_unchanged(self) -> None:
        func = self.fixtures._create_mock_tuned_func()
        unit = self.fixtures._create_mock_unit()

        py = gen_tuner_meta_py(func, tuner_fallback=False, unit=unit, backend="cuda")

        self.assertIn("if N == 256 and K == 1024: return (64, 32, 32, 8,", py)
        self.assertNotIn("True", py.split("def _addmm_fwd_meta(")[1])
