# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import importlib.util
from argparse import Namespace
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.ssm.utils import _split_tensor_factory
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import parse_args
from megatron.training.checkpointing import checkpoint_provider, load_checkpoint, save_checkpoint
from megatron.training.ckpt import nvrx_checkpointing
from tests.unit_tests.dist_checkpointing import (
    TempNamedDir,
    init_basic_mock_args,
    init_checkpointing_mock_args,
)
from tests.unit_tests.test_utilities import Utils, sync_checkpoint_config

requires_nvrx = pytest.mark.skipif(
    importlib.util.find_spec("nvrx_checkpointing") is None,
    reason="nvrx_checkpointing is not installed",
)


class TestCheckpointProvider:
    def test_the_environment_variable_selects_the_provider(self, monkeypatch):
        monkeypatch.setenv("MEGATRON_CKPT_PROVIDER", "dist")
        assert checkpoint_provider(SimpleNamespace(ckpt_provider=None)) == "dist"

    def test_the_argument_overrides_the_environment_variable(self, monkeypatch):
        monkeypatch.setenv("MEGATRON_CKPT_PROVIDER", "dist")
        assert checkpoint_provider(SimpleNamespace(ckpt_provider="nvrx")) == "nvrx"

    @pytest.mark.parametrize("installed, provider", [(True, "nvrx"), (False, "dist")])
    def test_the_default_is_nvrx_if_it_is_installed(self, monkeypatch, installed, provider):
        monkeypatch.delenv("MEGATRON_CKPT_PROVIDER", raising=False)
        with mock.patch.object(
            importlib.util, "find_spec", return_value=object() if installed else None
        ):
            assert checkpoint_provider(SimpleNamespace(ckpt_provider=None)) == provider

    def test_an_unknown_provider_is_rejected(self, monkeypatch):
        monkeypatch.setenv("MEGATRON_CKPT_PROVIDER", "native")
        with pytest.raises(ValueError, match="native"):
            checkpoint_provider(SimpleNamespace(ckpt_provider=None))

    @pytest.mark.parametrize(
        "provider, ckpt_format, non_persistent_ckpt_type, saved_by_dist",
        [
            ("dist", "torch_dist", None, True),
            ("nvrx", "torch", None, True),
            ("nvrx", "torch_dist", "local", True),
            ("nvrx", "torch_dist", "global", False),
            ("nvrx", "torch_dcp", None, False),
        ],
    )
    def test_checkpoints_that_nvrx_does_not_save_are_saved_by_dist(
        self, monkeypatch, provider, ckpt_format, non_persistent_ckpt_type, saved_by_dist
    ):
        checkpoint = SimpleNamespace(
            ckpt_provider=provider,
            ckpt_format=ckpt_format,
            non_persistent_ckpt_type=non_persistent_ckpt_type,
            async_save=False,
        )
        config = SimpleNamespace(checkpoint=checkpoint, train=None)
        monkeypatch.setattr("megatron.training.checkpointing.get_run_config", lambda: config)
        with (
            mock.patch("megatron.training.ckpt.dist_checkpointing.save") as dist_save,
            mock.patch.object(nvrx_checkpointing, "_save") as nvrx_save,
        ):
            save_checkpoint(
                1, [], None, None, 0, non_persistent_ckpt=bool(non_persistent_ckpt_type)
            )
        assert dist_save.called == saved_by_dist
        assert nvrx_save.called != saved_by_dist


def _state_dict(step, extra=False, rng_length=None):
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    dp_rank = parallel_state.get_data_parallel_rank()
    weight = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    model = {
        "weight": ShardedTensor.from_rank_offsets(
            "model.weight", weight + 100 * tp_rank + step, (0, tp_rank, tp_size), replica_id=dp_rank
        )
    }
    if extra:
        model["bias"] = ShardedTensor.from_rank_offsets(
            "model.bias", torch.full((4,), float(step), device="cuda"), replica_id=Utils.rank
        )
    rng_state = list(range(step if rng_length is None else rng_length))
    return {
        "model": model,
        "rng_state": ShardedObject("rng_state", rng_state, (Utils.world_size,), (Utils.rank,)),
        "iteration": step,
    }


def _loaded(checkpoint_dir, extra=False):
    template = _state_dict(0, extra)
    for value in template["model"].values():
        value.data = torch.empty_like(value.data)
    return load(template, checkpoint_dir)


def _assert_saved(checkpoint_dir, step, extra=False, rng_length=None):
    loaded = _loaded(checkpoint_dir, extra)
    expected = _state_dict(step, extra, rng_length)
    for key, value in expected["model"].items():
        assert torch.equal(loaded["model"][key], value.data)
    assert loaded["rng_state"] == expected["rng_state"].data
    assert loaded["iteration"] == step


def _packed(encoding, rows, cols, seed):
    """A bf16 weight packed as MXFP8 or row-scaled NVFP4 from random bytes, with its values.

    No Transformer Engine kernel runs, so GPUs without MXFP8 or NVFP4 support can save it too.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def random_bytes(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=generator
        )

    def padded(scales):
        shape = (-(-rows // 128) * 128, -(-scales.shape[1] // 4) * 4)
        result = torch.zeros(shape, dtype=torch.uint8, device="cuda")
        result[:rows, : scales.shape[1]] = scales
        return result

    if encoding == "mxfp8":
        mxfp8_tensor = pytest.importorskip("transformer_engine.pytorch.tensor.mxfp8_tensor")
        codes = random_bytes((rows, cols))
        codes[(codes & 0x7F) == 0x7F] = 0
        scales = random_bytes((rows, cols // 32), 120, 134)
        tensor = mxfp8_tensor.MXFP8Tensor(
            shape=(rows, cols),
            dtype=torch.bfloat16,
            rowwise_data=codes,
            rowwise_scale_inv=padded(scales),
            columnwise_data=None,
            columnwise_scale_inv=None,
            fp8_dtype=mxfp8_tensor.tex.DType.kFloat8E4M3,
            quantizer=None,
            with_gemm_swizzled_scales=False,
        )
        values = codes.view(torch.float8_e4m3fn).float()
        values *= torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
    else:
        nvfp4_tensor = pytest.importorskip("transformer_engine.pytorch.tensor.nvfp4_tensor")
        codes = random_bytes((rows, cols // 2))
        scales = random_bytes((rows, cols // 16), 48, 72)
        amax = torch.rand(rows, device="cuda", generator=generator) * 8 + 1
        tensor = nvfp4_tensor.NVFP4Tensor(
            shape=(rows, cols),
            dtype=torch.bfloat16,
            rowwise_data=codes,
            rowwise_scale_inv=padded(scales),
            columnwise_data=None,
            columnwise_scale_inv=None,
            amax_rowwise=amax,
            amax_columnwise=None,
            fp4_dtype=nvfp4_tensor.tex.DType.kFloat4E2M1,
            quantizer=None,
            with_gemm_swizzled_scales=False,
            row_scaled_nvfp4=True,
        )
        e2m1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
        nibbles = torch.stack((codes & 0xF, codes >> 4), dim=-1).reshape(rows, cols).long()
        block_scales = scales.view(torch.float8_e4m3fn).float() * amax[:, None]
        block_scales *= 1 / torch.tensor(6 * 448.0, device="cuda")
        values = torch.tensor(e2m1, device="cuda")[nibbles] * block_scales.repeat_interleave(16, 1)
    return tensor, values.bfloat16()


class _Block(MegatronModule):
    """A SwiGLU MLP and a Mamba-style input projection, saved through their checkpoint factories."""

    def __init__(self, in_proj, fc1=None, fc2=None):
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=256,
            num_attention_heads=1,
            gated_linear_unit=True,
            add_bias_linear=False,
            bias_activation_fusion=False,
            use_cpu_initialization=True,
            params_dtype=torch.bfloat16,
        )
        super().__init__(config=config)
        self.mlp = MLP(config, get_submodules(get_gpt_layer_local_submodules().mlp)).cuda()
        for linear, weight in ((self.mlp.linear_fc1, fc1), (self.mlp.linear_fc2, fc2)):
            if weight is not None:
                linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.in_proj = torch.nn.Parameter(in_proj, requires_grad=False)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        state = self.mlp.sharded_state_dict(f"{prefix}mlp.", sharded_offsets, metadata)
        in_proj = ShardedTensor.from_rank_offsets(
            f"{prefix}in_proj",
            self.in_proj,
            (
                0,
                parallel_state.get_tensor_model_parallel_rank(),
                parallel_state.get_tensor_model_parallel_world_size(),
            ),
            replica_id=parallel_state.get_data_parallel_rank(),
        )
        state[f"{prefix}in_proj"] = _split_tensor_factory(in_proj, [128, 256], ["z", "x"], 0)
        return state


@requires_nvrx
class TestNvrxSave:
    def setup_method(self, method):
        Utils.initialize_model_parallel(2, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_saves_store_the_values_of_each_save(self, tmp_path_dist_ckpt):
        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_values") as checkpoint_dir:
            for step in (1, 2):
                nvrx_checkpointing.save_state_dict_checkpoint(
                    _state_dict(step), checkpoint_dir / str(step)
                )
            for step in (1, 2):
                _assert_saved(checkpoint_dir / str(step), step)

    def test_a_state_keeps_its_registration_while_its_structure_is_unchanged(
        self, tmp_path_dist_ckpt
    ):
        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_registered") as checkpoint_dir:
            nvrx_checkpointing.save_state_dict_checkpoint(_state_dict(1), checkpoint_dir / "1")
            session_id = nvrx_checkpointing._writer.root.session_id
            # Objects, unlike tensors, may change size.
            nvrx_checkpointing.save_state_dict_checkpoint(
                _state_dict(2, rng_length=64), checkpoint_dir / "2"
            )
            assert nvrx_checkpointing._writer.root.session_id == session_id
            _assert_saved(checkpoint_dir / "2", 2, rng_length=64)

    def test_a_state_with_another_structure_is_registered_anew(self, tmp_path_dist_ckpt):
        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_restructured") as checkpoint_dir:
            nvrx_checkpointing.save_state_dict_checkpoint(_state_dict(1), checkpoint_dir / "1")
            session_id = nvrx_checkpointing._writer.root.session_id
            nvrx_checkpointing.save_state_dict_checkpoint(
                _state_dict(2, extra=True), checkpoint_dir / "2"
            )
            assert nvrx_checkpointing._writer.root.session_id != session_id
            _assert_saved(checkpoint_dir / "2", 2, extra=True)

    def test_async_saves_are_finalized_once_durable(self, tmp_path_dist_ckpt):
        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_async") as checkpoint_dir:
            request = nvrx_checkpointing.save_state_dict_checkpoint(
                _state_dict(1), checkpoint_dir, async_save=True
            )
            finalized = []
            request.add_finalize_fn(lambda: finalized.append(True))
            assert nvrx_checkpointing.has_pending_save()
            nvrx_checkpointing.maybe_finalize_async_save(blocking=True)
            assert finalized == [True] and not nvrx_checkpointing.has_pending_save()
            _assert_saved(checkpoint_dir, 1)

    def test_lists_of_sharded_tensors_and_lists_are_saved(self, tmp_path_dist_ckpt):
        # Like the fp32 params of a mixed-precision optimizer, where SwiGLU builds [w, v] lists.
        def state(value):
            halves = [
                ShardedTensor.from_rank_offsets(
                    "fc1",
                    torch.full((2, 4), value + half, device="cuda"),
                    (0, half, 2),
                    replica_id=Utils.rank,
                )
                for half in range(2)
            ]
            proj = ShardedTensor.from_rank_offsets(
                "proj", torch.full((4,), value, device="cuda"), replica_id=Utils.rank
            )
            return {"optimizer": {0: {"fp32_from_fp16_params": [[proj, halves]]}}}

        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_nested_lists") as checkpoint_dir:
            nvrx_checkpointing.save_state_dict_checkpoint(state(1.0), checkpoint_dir)
            loaded = load(state(0.0), checkpoint_dir)["optimizer"][0]["fp32_from_fp16_params"]
            assert torch.equal(loaded[0][0], torch.full((4,), 1.0, device="cuda"))
            assert torch.equal(loaded[0][1][1], torch.full((2, 4), 2.0, device="cuda"))

    def test_torch_dcp_loads_the_dcp_formats(self, tmp_path_dist_ckpt):
        def state(value):
            return {
                "model": {"layer.weight": torch.full((4,), value, device="cuda")},
                "args": Namespace(lr=value),
                "iteration": int(value),
                "optimizer": {
                    "state": {0: {"exp_avg": torch.full((2,), value, device="cuda")}},
                    "param_groups": [{"lr": value, "betas": (0.9, value), "params": [0]}],
                },
                "rng_state": [
                    {"random": (3, (1, int(value)), None), "torch": torch.full((3,), value)}
                ],
                "empty": [],
                "unset": None,
            }

        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_dcp", sync=True) as checkpoint_dir:
            nvrx_checkpointing.save_state_dict_checkpoint(
                state(1.0), checkpoint_dir, ckpt_format="torch_dcp"
            )
            loaded = state(0.0)
            torch.distributed.checkpoint.load(loaded, checkpoint_id=checkpoint_dir)
        expected = state(1.0)
        assert loaded.pop("args") == expected.pop("args")
        torch.testing.assert_close(loaded, expected)

    def test_quantized_tensors_that_are_not_kept_packed_are_saved_dequantized(
        self, tmp_path_dist_ckpt
    ):
        blockwise = pytest.importorskip("transformer_engine.pytorch.tensor.float8_blockwise_tensor")
        supported, reason = pytest.importorskip(
            "transformer_engine.pytorch.fp8"
        ).check_fp8_block_scaling_support()
        if not supported:
            pytest.skip(reason)
        quantizer = blockwise.Float8BlockQuantizer(
            fp8_dtype=blockwise.tex.DType.kFloat8E4M3, rowwise=True, columnwise=False
        )
        generator = torch.Generator(device="cuda").manual_seed(0)
        values = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, generator=generator)
        weight = quantizer(values)

        def state(data):
            return {"w": ShardedTensor.from_rank_offsets("w", data, replica_id=Utils.rank)}

        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_blockwise") as checkpoint_dir:
            nvrx_checkpointing.save_state_dict_checkpoint(state(weight), checkpoint_dir)
            loaded = load(state(torch.empty_like(weight.dequantize())), checkpoint_dir)["w"]
            assert torch.equal(loaded, weight.dequantize())

    @staticmethod
    def _saved_and_loaded(checkpoint_dir, in_proj, **mlp_weights):
        args = parse_args(ignore_unknown_args=True)
        args.save_tokenizer_assets = False
        init_basic_mock_args(args, 2, 1)
        init_checkpointing_mock_args(args, checkpoint_dir)
        args.no_save_rng = args.no_load_rng = True
        args.ckpt_provider = "nvrx"
        sync_checkpoint_config(args)
        with (
            mock.patch("megatron.training.checkpointing.get_args", new=lambda: args),
            mock.patch.object(type(in_proj), "dequantize", side_effect=AssertionError),
        ):
            save_checkpoint(1, [_Block(in_proj, **mlp_weights)], None, None, 0)
        loaded = _Block(torch.zeros(384, 64, dtype=torch.bfloat16, device="cuda"))
        with mock.patch("megatron.training.checkpointing.get_args", new=lambda: args):
            load_checkpoint([loaded], None, None)
        return loaded

    def test_mxfp8_weights_are_saved_packed_as_their_values(self, tmp_path_dist_ckpt, run_config):
        seed = 3 * parallel_state.get_tensor_model_parallel_rank()
        fc1, fc1_values = _packed("mxfp8", 256, 64, seed)
        fc2, fc2_values = _packed("mxfp8", 64, 128, seed + 1)
        in_proj, in_proj_values = _packed("mxfp8", 384, 64, seed + 2)
        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_mxfp8", sync=True) as checkpoint_dir:
            loaded = self._saved_and_loaded(checkpoint_dir, in_proj, fc1=fc1, fc2=fc2)
        assert torch.equal(loaded.mlp.linear_fc1.weight, fc1_values)
        assert torch.equal(loaded.mlp.linear_fc2.weight, fc2_values)
        assert torch.equal(loaded.in_proj, in_proj_values)

    def test_row_scaled_nvfp4_weights_are_saved_packed_as_their_values(
        self, tmp_path_dist_ckpt, run_config
    ):
        in_proj, values = _packed("nvfp4", 384, 64, parallel_state.get_tensor_model_parallel_rank())
        with TempNamedDir(tmp_path_dist_ckpt / "nvrx_nvfp4", sync=True) as checkpoint_dir:
            loaded = self._saved_and_loaded(checkpoint_dir, in_proj)
        assert torch.equal(loaded.in_proj, values)
