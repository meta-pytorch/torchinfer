# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Folding kernel-foundry target queries into constants for the compiled target."""

import ast
import unittest
from typing import Any

from aot_tensor.compile.triton.adapter import TritonAOTOperatorTransform
from prime_perf_optimizer.kernel_foundry.configs import envelope
from triton.backends.compiler import GPUTarget


def _transform(target: GPUTarget, globals_: dict[str, Any]) -> Any:
    # Only the target-folding state is needed; skip kernel introspection.
    transform = object.__new__(TritonAOTOperatorTransform)
    ast.NodeTransformer.__init__(transform)
    transform.gpu_target = target
    transform._runtime_target_globals = globals_
    return transform


def _fold(source: str, target: GPUTarget, globals_: dict[str, Any]) -> ast.expr:
    module = ast.parse(source)
    assign = module.body[0]
    assert isinstance(assign, ast.Assign)
    _transform(target, globals_).visit(assign)
    return assign.value


_MI350 = GPUTarget("hip", "gfx950", 64)
_MI300 = GPUTarget("hip", "gfx942", 64)
_H100 = GPUTarget("cuda", 90, 32)
_REAL = {"get_target_envelope": envelope.get_target_envelope}


def _constant(node: ast.expr) -> object:
    assert isinstance(node, ast.Constant), ast.dump(node)
    return node.value


class TargetFoldTest(unittest.TestCase):
    def test_vendor_compare_folds_for_the_compiled_target(self) -> None:
        source = 'is_hip = get_target_envelope().vendor == "amd"'
        self.assertIs(_constant(_fold(source, _MI350, _REAL)), True)
        self.assertIs(_constant(_fold(source, _H100, _REAL)), False)
        negated = 'not_hip = get_target_envelope().vendor != "amd"'
        self.assertIs(_constant(_fold(negated, _MI350, _REAL)), False)
        self.assertIs(_constant(_fold(negated, _H100, _REAL)), True)

    def test_gfx950_key_compare_folds(self) -> None:
        source = 'is_950 = get_target_envelope().key == "gfx950"'
        self.assertIs(_constant(_fold(source, _MI350, _REAL)), True)
        self.assertIs(_constant(_fold(source, _MI300, _REAL)), False)
        self.assertIs(_constant(_fold(source, _H100, _REAL)), False)

    def test_nested_compare_in_a_call_folds(self) -> None:
        folded = _fold(
            'out = launch(x, get_target_envelope().key == "gfx950")', _MI350, _REAL
        )
        assert isinstance(folded, ast.Call)
        self.assertIs(_constant(folded.args[1]), True)

    def test_torch_package_alias_is_recognized(self) -> None:
        def get_target_envelope() -> None:
            return None

        get_target_envelope.__module__ = (
            "<torch_package_0>.prime_perf_optimizer.kernel_foundry.configs.envelope"
        )
        source = 'is_hip = get_target_envelope().vendor == "amd"'
        aliased = {"get_target_envelope": get_target_envelope}
        self.assertIs(_constant(_fold(source, _MI350, aliased)), True)

    def test_unrelated_helpers_and_shapes_are_untouched(self) -> None:
        def get_target_envelope() -> None:
            return None

        local = {"get_target_envelope": get_target_envelope}
        source = 'is_hip = get_target_envelope().vendor == "amd"'
        self.assertIsInstance(_fold(source, _MI350, local), ast.Compare)
        for other in (
            'v = get_target_envelope().vendor == "nv"',
            'v = get_target_envelope().arch == "gfx950"',
            'v = get_target_envelope(True).vendor == "amd"',
            'v = env.vendor == "amd"',
        ):
            self.assertIsInstance(_fold(other, _MI350, _REAL), ast.Compare, other)
