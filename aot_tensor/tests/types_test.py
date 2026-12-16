# Copyright (c) Meta Platforms, Inc. and affiliates.


import sys
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import call, MagicMock, patch

from aot_tensor.arg_specs.common import ConstexprArg, ScalarArg
from aot_tensor.arg_specs.cute import CuTeTensorArg
from aot_tensor.arg_specs.fly import FlyArgSpec, FlyTensorArg
from aot_tensor.autotune.autotune import Tuner
from aot_tensor.compile.aott_compile import enable_spec_collection
from aot_tensor.compile.compile_state import get_aott_compile_state
from aot_tensor.compile.cutedsl import eager as cutedsl_eager
from aot_tensor.compile.eager_call import bind_call

# Patched in test_call_runs_jit.
# @dep=//aot_tensor/compile/cutedsl:adapter
from aot_tensor.compile.tests.mocks import MockAutotuner
from aot_tensor.types import (
    _default_cutedsl_op_name,
    AnnotationHint,
    CuTeAOT,
    cutedsl_aot,
    FlyAOT,
    flydsl_aot,
    get_all_triton_aot_instances,
    get_flydsl_aot_dir_name,
    reset_all_triton_aot_autotune_cache,
    triton_aot,
    TritonAOT,
)
from parameterized import parameterized


class _FakeCudaDriver:
    def get_current_target(self) -> SimpleNamespace:
        return SimpleNamespace(backend="cuda")


class _FakeHipDriver:
    def get_current_target(self) -> SimpleNamespace:
        return SimpleNamespace(backend="hip")


# One driver class per backend, as in Triton.
_FAKE_DRIVERS: dict[str, type[Any]] = {"cuda": _FakeCudaDriver, "hip": _FakeHipDriver}


class _MarkerResetTest(unittest.TestCase):
    """Base for tests that build markers or toggle collection: clear both marker
    classes' instance lists and reset the AOTTCompileState singleton before and
    after each test so cases don't leak state into one another."""

    def setUp(self) -> None:
        TritonAOT._instances.clear()
        CuTeAOT._instances.clear()
        FlyAOT._instances.clear()
        get_aott_compile_state().reset()

    def tearDown(self) -> None:
        TritonAOT._instances.clear()
        CuTeAOT._instances.clear()
        FlyAOT._instances.clear()
        get_aott_compile_state().reset()


class AnnotationHintTest(unittest.TestCase):
    """Tests for AnnotationHint validation."""

    @parameterized.expand(
        [
            ("scalar_div16", "i32", 16),
            ("scalar_div8", "i32", 8),
            ("scalar_eq1", "i32", 1),
            ("ptr_align16", "*fp32", 16),
            ("float_div16", "fp32", 16),
        ]
    )
    def test_valid_hints_accepted(self, _name: str, dtype: str, hint: int) -> None:
        ann = AnnotationHint(dtype, hint)
        self.assertEqual(ann.dtype, dtype)
        self.assertEqual(ann.hint, hint)

    @parameterized.expand(
        [
            ("hint_4", "i32", 4, r"invalid annotation hint"),
            ("hint_32", "i32", 32, r"invalid annotation hint"),
            ("hint_0", "i32", 0, r"invalid annotation hint"),
            ("hint_7", "fp32", 7, r"invalid annotation hint"),
            ("ptr_align_1", "*fp32", 1, r"invalid pointer alignment"),
            ("ptr_align_8", "*bf16", 8, r"invalid pointer alignment"),
        ]
    )
    def test_invalid_hint_rejected(
        self, _name: str, dtype: str, hint: int, error: str
    ) -> None:
        """Bad hint values and bad pointer alignments are rejected."""
        with self.assertRaisesRegex(RuntimeError, error):
            AnnotationHint(dtype, hint)

    def test_to_tuple(self) -> None:
        """to_tuple() produces a plain tuple for raw spec format."""
        ann = AnnotationHint("i32", 16)
        t = ann.to_tuple()
        self.assertIsInstance(t, tuple)
        self.assertNotIsInstance(t, AnnotationHint)
        self.assertEqual(t, ("i32", 16))

    def test_raw_tuple_converted_by_triton_aot(self) -> None:
        """TritonAOT.__init__ converts raw tuples to AnnotationHint."""
        fn = MagicMock()
        inst = TritonAOT(fn, {"N": ("i32", 16)})
        self.assertIsInstance(inst.annotations["N"], AnnotationHint)

    def test_invalid_raw_tuple_rejected_by_triton_aot(self) -> None:
        """TritonAOT.__init__ rejects invalid raw tuples via normalization."""
        fn = MagicMock()
        with self.assertRaisesRegex(RuntimeError, r"invalid pointer alignment"):
            TritonAOT(fn, {"X": ("*fp32", 1)})


class AOTTMarkerMetaTest(_MarkerResetTest):
    """Unit tests for AOTTMarkerMeta metaclass and get_all_triton_aot_instances."""

    def test_new_class_starts_with_empty_instances(self) -> None:
        self.assertEqual(TritonAOT.get_instances(), [])

    def test_single_instance_tracked(self) -> None:
        fn = MagicMock()
        inst = TritonAOT(fn, {})
        instances = TritonAOT.get_instances()
        self.assertEqual(len(instances), 1)
        self.assertIs(instances[0], inst)

    def test_multiple_instances_tracked_in_order(self) -> None:
        fn1 = MagicMock()
        fn2 = MagicMock()
        inst1 = TritonAOT(fn1, {})
        inst2 = TritonAOT(fn2, {"x": "i32"})
        instances = TritonAOT.get_instances()
        self.assertEqual(len(instances), 2)
        self.assertIs(instances[0], inst1)
        self.assertIs(instances[1], inst2)

    def test_get_all_triton_aot_instances_returns_same_list(self) -> None:
        fn = MagicMock()
        inst = TritonAOT(fn, {})
        result = get_all_triton_aot_instances()
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], inst)

    def test_instance_preserves_fn_and_annotations(self) -> None:
        fn = MagicMock()
        annotations = {"x": "i32", "y": "fp32"}
        inst = TritonAOT(fn, annotations)
        self.assertIs(inst.fn, fn)
        self.assertEqual(inst.annotations, annotations)


class ResetAllTritonAOTAutotuneCacheTest(_MarkerResetTest):
    """Tests for reset_all_triton_aot_autotune_cache."""

    def _make_autotuner_mock(self) -> Any:
        """Wrap ``MockAutotuner`` with a fake ``.fn`` so the production code
        path ``... f"{autotune_fn.fn.__name__}" ...`` works."""
        mock = MockAutotuner(
            cache={"key1": "val1", "key2": "val2"},
            configs=[MagicMock()],
            arg_names=["a", "b"],
        )
        mock.fn = MagicMock()
        mock.fn.__name__ = "mock_kernel"
        return mock

    def _make_jit_mock(self) -> Any:
        """Synthetic JITFunction-shaped fake (does NOT pass ``is_autotuner``)."""
        cls = type("JITFunction", (), {})
        cls.__module__ = "triton.runtime.jit"
        mock = object.__new__(cls)
        mock.cache = {"should": "remain"}
        return mock

    def _enable_compile(self) -> None:
        """Turn on AOT spec collection (registers the marker collectors)."""
        enable_spec_collection()

    def test_returns_false_when_compile_not_enabled(self) -> None:
        result = reset_all_triton_aot_autotune_cache()
        self.assertFalse(result)

    def test_returns_false_when_no_autotuner_instances(self) -> None:
        self._enable_compile()
        TritonAOT(self._make_jit_mock(), {})

        result = reset_all_triton_aot_autotune_cache()
        self.assertFalse(result)

    @parameterized.expand(
        [
            ("single_autotuner", 1, 0),
            ("multiple_autotuners", 2, 0),
            ("mixed_autotuner_and_jit", 1, 1),
        ]
    )
    def test_clears_autotuner_caches(
        self,
        _name: str,
        num_autotuners: int,
        num_jit: int,
    ) -> None:
        """Autotuner caches are cleared; non-autotuner caches are preserved."""
        self._enable_compile()
        autotuners = [self._make_autotuner_mock() for _ in range(num_autotuners)]
        jit_fns = [self._make_jit_mock() for _ in range(num_jit)]
        for m in autotuners + jit_fns:
            TritonAOT(m, {})

        result = reset_all_triton_aot_autotune_cache()

        self.assertTrue(result)
        for at in autotuners:
            self.assertEqual(len(at.cache), 0)
        for jit in jit_fns:
            self.assertGreater(len(jit.cache), 0)


class TritonAOTCallTest(_MarkerResetTest):
    """TritonAOT.run dispatch: forwards each call to the registered spec
    collector (and only when one is registered), then runs the wrapped kernel,
    unless the launch changes a declared compile option. Uses a stand-in
    collector -- the real one is registered by ``enable_spec_collection``; its
    lazy-import path is covered e2e for CuTeDSL in ``CuTeAOTTest`` and its
    handling of compile options in adapter_test's ``CompileOptionsLaunchTest``."""

    @parameterized.expand([("registered", True), ("cleared", False)])
    def test_run_forwards_to_collector_only_when_registered(
        self, _name: str, registered: bool
    ) -> None:
        fn = MagicMock()
        fn.run.return_value = "OUT"
        marker = TritonAOT(fn, {})
        collector = MagicMock(return_value=None)
        if registered:
            TritonAOT.set_spec_collector(collector)

        self.assertEqual(marker.run(7), "OUT")

        # The wrapped kernel always runs; the collector fires once, with the
        # marker passed exactly once -- call(marker, 7), not (marker, marker, 7)
        # -- which guards the self-double-bind of reading via the instance.
        fn.run.assert_called_once_with(7)
        expected = [call(marker, 7)] if registered else []
        self.assertEqual(collector.call_args_list, expected)

    @parameterized.expand(
        [
            (
                "cuda",
                {"enable_fp_fusion", "enable_reflect_ftz"},
                {"enable_fp_fusion": False, "enable_reflect_ftz": False},
            ),
            ("hip", {"enable_fp_fusion"}, {"enable_fp_fusion": False}),
        ]
    )
    def test_run_passes_the_compile_options_the_backend_defines(
        self, _name: str, defined: set[str], expected: dict[str, bool]
    ) -> None:
        fn = MagicMock()
        options = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
        marker = TritonAOT(fn, {}, compile_options=options)
        collector = MagicMock(return_value=None)
        TritonAOT.set_spec_collector(collector)
        backend = MagicMock()
        backend.parse_options.return_value.__dict__ = dict.fromkeys(defined)

        with (
            patch("aot_tensor.types.driver"),
            patch("aot_tensor.types.make_backend", return_value=backend),
        ):
            marker.run(7, grid=(1,))
            marker.run(8, grid=(1,), enable_fp_fusion=False)

        self.assertEqual(marker.compile_options, options)
        # Neither the declared options nor a launch that repeats one reach the
        # collector; the JIT gets each defined option once.
        self.assertEqual(
            collector.call_args_list,
            [call(marker, 7, grid=(1,)), call(marker, 8, grid=(1,))],
        )
        self.assertEqual(
            fn.run.call_args_list,
            [call(7, grid=(1,), **expected), call(8, grid=(1,), **expected)],
        )
        backend.parse_options.assert_called_once()

    @parameterized.expand([("registered", True), ("cleared", False)])
    def test_run_refuses_a_launch_that_changes_a_compile_option(
        self, _name: str, registered: bool
    ) -> None:
        fn = MagicMock()
        marker = TritonAOT(fn, {}, compile_options={"enable_fp_fusion": False})
        collector = MagicMock(return_value=None)
        if registered:
            TritonAOT.set_spec_collector(collector)

        with self.assertRaisesRegex(
            RuntimeError,
            r"launch sets enable_fp_fusion=True but compile_options declare "
            r"enable_fp_fusion=False",
        ):
            marker.run(7, grid=(1,), enable_fp_fusion=True)

        # The JIT run would round differently from the AOT cubin, so it never
        # starts, collecting or not.
        collector.assert_not_called()
        fn.run.assert_not_called()

    def test_backend_options_follow_the_active_driver(self) -> None:
        fn = MagicMock()
        marker = TritonAOT(
            fn,
            {},
            compile_options={"enable_fp_fusion": False, "enable_reflect_ftz": False},
        )
        defined = {
            "cuda": {"enable_fp_fusion", "enable_reflect_ftz"},
            "hip": {"enable_fp_fusion"},
        }

        def make_backend(target: Any) -> MagicMock:
            backend = MagicMock()
            backend.parse_options.return_value.__dict__ = dict.fromkeys(
                defined[target.backend]
            )
            return backend

        with (
            patch("aot_tensor.types.driver") as config,
            patch("aot_tensor.types.make_backend", side_effect=make_backend) as make,
        ):
            for name in ("cuda", "hip", "cuda", "hip"):
                # A new driver on every switch, as set_active_to_gpu() makes.
                config.active = _FAKE_DRIVERS[name]()
                marker.run(7)

        cuda = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
        hip = {"enable_fp_fusion": False}
        self.assertEqual(
            fn.run.call_args_list,
            [call(7, **cuda), call(7, **hip), call(7, **cuda), call(7, **hip)],
        )
        # One backend per driver class, however many drivers and launches.
        self.assertEqual(make.call_count, 2)

    @parameterized.expand(
        [
            ("num_warps", {"num_warps": 8}),
            ("arch", {"arch": "sm80"}),
            ("warp_size", {"warp_size": 64}),
            ("launch_cooperative_grid", {"launch_cooperative_grid": True}),
            ("launch_pdl", {"launch_pdl": True}),
            ("instrumentation_mode", {"instrumentation_mode": "gsan"}),
            # The JIT derives sanitize_overflow from it; the AOT compile does not.
            ("debug", {"debug": True}),
            ("enable_fp_fussion", {"enable_fp_fussion": False}),
        ]
    )
    def test_compile_options_outside_the_supported_ones_are_refused(
        self, key: str, unsupported: dict[str, Any]
    ) -> None:
        options = {"enable_fp_fusion": False, **unsupported}
        with self.assertRaisesRegex(
            RuntimeError,
            rf"cannot set \['{key}'\]; only \['enable_fp_fusion', "
            r"'enable_reflect_ftz'\]",
        ):
            triton_aot({}, compile_options=options)(MagicMock())
        self.assertEqual(TritonAOT.get_instances(), [])

    def test_compile_options_are_read_only(self) -> None:
        options = {"enable_fp_fusion": False}
        marker = TritonAOT(MagicMock(), {}, compile_options=options)
        options["enable_fp_fusion"] = True

        with self.assertRaises(TypeError):
            cast(dict[str, Any], marker.compile_options)["enable_fp_fusion"] = True
        self.assertEqual(marker.compile_options, {"enable_fp_fusion": False})


class DefaultCuTeDSLOpNameTest(unittest.TestCase):
    """Op name derives from the kernel: _cutedsl_<jit_fn name or class name>."""

    def test_function_kernel_uses_name(self) -> None:
        def vector_add_kernel() -> None:
            pass

        self.assertEqual(
            _default_cutedsl_op_name(vector_add_kernel),
            "_cutedsl_vector_add_kernel",
        )

    def test_callable_instance_uses_class_name(self) -> None:
        class VectorAddKernel:
            def __call__(self) -> None:
                pass

        self.assertEqual(
            _default_cutedsl_op_name(VectorAddKernel()),
            "_cutedsl_VectorAddKernel",
        )


class CuTeAOTTest(_MarkerResetTest):
    """CuTeAOT construction (via cutedsl_aot) and __call__ dispatch."""

    def test_cutedsl_aot_builds_op(self) -> None:
        def vector_add_kernel() -> None:
            pass

        op = cutedsl_aot(jit_fn=vector_add_kernel, arg_specs=[CuTeTensorArg("x")])
        self.assertIsInstance(op, CuTeAOT)
        self.assertEqual(op.name, "_cutedsl_vector_add_kernel")
        self.assertEqual(op.module_basename, "types_test")
        self.assertIs(op.jit_fn, vector_add_kernel)
        self.assertIs(op, CuTeAOT.get_instances()[-1])

    def test_invalid_op_name_rejected(self) -> None:
        # A lambda's __name__ is "<lambda>", so the derived op name is not alnum.
        with self.assertRaisesRegex(RuntimeError, "invalid op name"):
            cutedsl_aot(jit_fn=lambda: None, arg_specs=[])

    @parameterized.expand([("enabled", True), ("disabled", False)])
    def test_call_runs_jit(self, _name: str, enabled: bool) -> None:
        def vector_add_kernel() -> None:
            pass

        op = cutedsl_aot(jit_fn=vector_add_kernel, arg_specs=[ScalarArg("n", "i32")])
        if enabled:
            enable_spec_collection()
        # __call__ imports cutlass.cute and injects cute.compile into the runner;
        # mock it via sys.modules so this CPU test needs no real (GPU-only) cutlass.
        # ``import cutlass.cute as cute`` binds ``cute = cutlass_mock.cute``, so
        # the injected fn is ``cutlass_mock.cute.compile``.
        cutlass_mock = MagicMock()
        cutlass_mock.cute.compile.return_value.return_value = "OUT"
        with (
            patch.dict(
                sys.modules,
                {"cutlass": cutlass_mock, "cutlass.cute": cutlass_mock.cute},
            ),
            # build_cute_call_args reads the CUDA stream; the rest runs as is.
            patch.object(
                cutedsl_eager, "build_cute_call_args", return_value=(5, "stream")
            ),
            patch("aot_tensor.compile.cutedsl.adapter.collect") as collect,
        ):
            self.assertEqual(op(5), "OUT")

        # collection fires once (with the op + args) only when AOT compile is enabled
        expected_calls = [call(op, n=5)] if enabled else []
        self.assertEqual(collect.call_args_list, expected_calls)

    @parameterized.expand([("collecting", True), ("eager", False)])
    def test_bind_call_times_configs_only_while_collecting(
        self, _name: str, collecting: bool
    ) -> None:
        def kernel() -> None:
            pass

        op = cutedsl_aot(
            jit_fn=kernel,
            arg_specs=[ScalarArg("n", "i32"), ConstexprArg("BM", int)],
            tuner=Tuner(key=["n"], configs=[{"BM": 1}, {"BM": 2}]),
        )
        if collecting:
            enable_spec_collection()
        launcher = MagicMock()
        with (
            # BM=2 is faster.
            patch(
                "aot_tensor.compile.eager_call.time_configs", return_value=[2.0, 1.0]
            ) as time,
            patch("aot_tensor.compile.cutedsl.adapter.collect") as collect,
        ):
            values = bind_call(op, launcher, 4096)

        if collecting:
            time.assert_called_once_with(launcher, {"n": 4096}, [{"BM": 1}, {"BM": 2}])
            self.assertEqual(values, {"n": 4096, "BM": 2})
            self.assertEqual(collect.call_args_list, [call(op, n=4096, BM=2)])
        else:
            # Untimed, a call takes the first valid config.
            time.assert_not_called()
            self.assertEqual(values, {"n": 4096, "BM": 1})
            collect.assert_not_called()


class FlyAOTTest(_MarkerResetTest):
    def test_name_and_dir_come_from_the_wrapped_function(self) -> None:
        def vec_launch() -> None:
            pass

        op = flydsl_aot(SimpleNamespace(func=vec_launch), [FlyTensorArg("x")])
        self.assertEqual(op.name, "_flydsl_vec_launch")
        self.assertEqual(op.module_basename, "types_test")
        self.assertEqual(
            get_flydsl_aot_dir_name(op), "flydsl_types_test__flydsl_vec_launch"
        )
        self.assertIs(op, FlyAOT.get_instances()[-1])

    def test_mutates_args_defaults_to_every_tensor(self) -> None:
        def launch() -> None:
            pass

        specs: list[FlyArgSpec] = [
            FlyTensorArg("out"),
            FlyTensorArg("w"),
            ScalarArg("n", "i32"),
        ]
        jit_fn = SimpleNamespace(func=launch)
        self.assertEqual(flydsl_aot(jit_fn, specs).mutated, {"out", "w"})
        self.assertEqual(flydsl_aot(jit_fn, specs, ("out",)).mutated, {"out"})
        with self.assertRaisesRegex(RuntimeError, r"\['n'\] are not tensor args"):
            flydsl_aot(jit_fn, specs, ("out", "n"))
