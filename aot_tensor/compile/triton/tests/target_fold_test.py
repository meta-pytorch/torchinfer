# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""``TritonCompileConfig.compare_folder``: launcher comparisons the compile
target answers become constants in the generated wrapper."""

import ast
import importlib
import tempfile
import unittest
from collections.abc import Mapping
from typing import Any
from unittest.mock import patch

import triton
import triton.language as tl
from aot_tensor.compile.adapter_base import CompileContext
from aot_tensor.compile.triton.adapter import (
    TritonAdapter,
    TritonAOTOperatorTransform,
    TritonCompileConfig,
)
from aot_tensor.constants import DEFAULT_OP_NAMESPACE_PREFIX
from aot_tensor.types import TritonAOT
from triton.backends.compiler import GPUTarget

_ADAPTER = "aot_tensor.compile.triton.adapter"
_MI350 = GPUTarget("hip", "gfx950", 64)
_H100 = GPUTarget("cuda", 90, 32)


@triton.jit
def _kernel(x_ptr, BLOCK: tl.constexpr) -> None:
    pass


def _is_hip(
    node: ast.Compare, launcher_globals: Mapping[str, Any], target: GPUTarget
) -> bool | None:
    """Folds only ``on_hip() == True``; ``on_hip`` must be the launcher's own."""
    left = node.left
    if (
        isinstance(left, ast.Call)
        and isinstance(left.func, ast.Name)
        and launcher_globals.get(left.func.id) is _on_hip
    ):
        return target.backend == "hip"
    return None


def _on_hip() -> bool:
    return False


def _fold(
    source: str,
    target: GPUTarget,
    folder: Any = _is_hip,
    launcher_globals: Mapping[str, Any] | None = None,
) -> ast.expr:
    assign = ast.parse(source).body[0]
    assert isinstance(assign, ast.Assign)
    TritonAOTOperatorTransform(
        _kernel,
        op_namespace=DEFAULT_OP_NAMESPACE_PREFIX,
        gpu_target=target,
        launcher_globals={"on_hip": _on_hip}
        if launcher_globals is None
        else launcher_globals,
        compare_folder=folder,
    ).visit(assign)
    return assign.value


def _constant(node: ast.expr) -> object:
    assert isinstance(node, ast.Constant), ast.dump(node)
    return node.value


class CompareFolderTest(unittest.TestCase):
    def test_the_folder_answers_for_the_compiled_target(self) -> None:
        source = "hip = on_hip() == True"
        self.assertIs(_constant(_fold(source, _MI350)), True)
        self.assertIs(_constant(_fold(source, _H100)), False)

    def test_a_comparison_nested_in_a_call_folds(self) -> None:
        folded = _fold("out = launch(x, on_hip() == True)", _MI350)
        assert isinstance(folded, ast.Call)
        self.assertIs(_constant(folded.args[1]), True)

    def test_a_none_answer_keeps_the_comparison(self) -> None:
        self.assertIsInstance(_fold("v = n == 3", _MI350), ast.Compare)
        # Same name, another callable: the folder declines.
        other = {"on_hip": lambda: True}
        self.assertIsInstance(
            _fold("hip = on_hip() == True", _MI350, launcher_globals=other),
            ast.Compare,
        )

    def test_without_a_folder_nothing_folds(self) -> None:
        self.assertIsNone(TritonCompileConfig().compare_folder)
        self.assertIsInstance(
            _fold("hip = on_hip() == True", _MI350, folder=None), ast.Compare
        )


class AdapterThreadsTheFolderTest(unittest.TestCase):
    def test_the_wrapper_transform_gets_the_compiled_target_and_folder(self) -> None:
        adapter = TritonAdapter()
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch(f"{_ADAPTER}.get_kernel_specs", return_value={}),
        ):
            adapter.compile_and_build(
                CompileContext(
                    tmpdir,
                    importlib.import_module,
                    [TritonCompileConfig(gpu_target=_MI350, compare_folder=_is_hip)],
                )
            )

        def launcher() -> None:
            pass

        with (
            patch(f"{_ADAPTER}.get_kernel_specs", return_value={}),
            patch(f"{_ADAPTER}.generate_wrapper_files_skeleton") as skeleton,
        ):
            adapter.generate_wrapper_files(
                launcher, TritonAOT(_kernel, {}), "/unused", None
            )
        transform = skeleton.call_args.kwargs["transformer"]
        self.assertIs(transform.gpu_target, _MI350)
        self.assertIs(transform._compare_folder, _is_hip)
        self.assertIs(transform._launcher_globals, launcher.__globals__)
