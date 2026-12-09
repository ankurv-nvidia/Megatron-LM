# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Portions of this file are ported from nvrx_checkpointing
# (https://github.com/ankurv-nvidia/nvrx_checkpointing, megatron/save.py), licensed under the
# Apache License, Version 2.0.

"""Saves of training checkpoints through nvrx_checkpointing: the nvrx checkpoint provider.

`save` writes a checkpoint through the nvrx_checkpointing engine. It does not save legacy torch and
local non-persistent checkpoints, the checkpoints of frozen layers and asynchronous saves of
distillation logits: it raises UnsupportedCheckpoint for them before saving anything.
"""

import copy
import io
import itertools
import os
import shutil
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from typing import Callable, List, Optional

import torch
from torch.distributed.tensor import DTensor

from megatron.core import mpu
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
from megatron.core.dist_checkpointing.state_dict_utils import save_preprocess
from megatron.core.dist_checkpointing.utils import _clean_metadata_for_serialization
from megatron.core.dist_checkpointing.validation import save_integrity_manifest
from megatron.core.msc_utils import maybe_msc
from megatron.core.nvrx_checkpointing.quantized_tensors import (
    keep_quantized_tensors,
    packed_or_dequantized,
)
from megatron.core.post_training.modelopt.checkpointing import save_sharded_modelopt_state
from megatron.training import checkpointing, ft_integration
from megatron.training.checkpointing import (
    _NON_PERSISTENT_CKPT_SUBDIR,
    _TRACKER_PREFIX,
    _async_delete_checkpoint_impl,
    _otel_managed_span,
    _should_delete_previous_checkpoint,
    apply_peft_adapter_filter_to_state_dict,
    cleanup_old_non_persistent_checkpoint,
    ensure_directory_exists,
    get_checkpoint_name,
    get_checkpoint_tracker_filename,
    preprocess_fsdp_dtensor_state_dict,
    save_tokenizer_assets,
)
from megatron.training.ckpt.glu_checkpointing import prepare_glu_checkpoint_for_save
from megatron.training.global_vars import get_tokenizer
from megatron.training.one_logger_utils import on_save_checkpoint_start, on_save_checkpoint_success
from megatron.training.utils import append_to_progress_log, is_last_rank, print_rank_0
from megatron.training.utils.checkpoint_utils import (
    get_checkpoint_run_config_filename,
    get_checkpoint_train_state_filename,
)

_DCP_FORMATS = ('torch_dcp', 'fsdp_dtensor')
_COMMON_STATE_KEY = 'common_state/shard_0_1'
_CONTENT_METADATA_KEY = 'content_metadata'


class UnsupportedCheckpoint(Exception):
    """Raised by `save` for a checkpoint that the nvrx provider does not save."""


class _PendingSave:
    """An asynchronous save, durable once `future` completed, and the functions finalizing it."""

    def __init__(self, future: Future):
        self.future = future
        self.finalize_fns: List[Callable[[], None]] = []

    def add_finalize_fn(self, fn: Callable[[], None]) -> None:
        """Appends a function to run once the checkpoint is durable on every rank."""
        self.finalize_fns.append(fn)


class _Writer:
    """The registration of the checkpoint state in nvrx_checkpointing, and its snapshots."""

    def __init__(self, session_id: int, structure: tuple):
        from nvrx_checkpointing import checkpoint
        from nvrx_checkpointing.peers import detect_peers

        peers, rank, world_size = detect_peers()
        self.root = checkpoint.model_state.create_root(
            session_id, rank, world_size, **peers.checkpoint_args()
        )
        self.structure = structure
        self.snapshot_id = 0


_writer: Optional[_Writer] = None
_session_ids = itertools.count()
_pending: Optional[_PendingSave] = None
_executor: Optional[ThreadPoolExecutor] = None


def _on_any_rank(flag: bool) -> bool:
    if not torch.distributed.is_initialized():
        return flag
    device = 'cuda' if torch.distributed.get_backend() == 'nccl' else 'cpu'
    flag = torch.tensor([int(flag)], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(flag.item())


def _structure(value) -> tuple:
    """What a registration keeps of `value` across saves: its keys, types and tensor layouts."""
    if isinstance(value, dict):
        return tuple((key, _structure(item)) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return (type(value).__name__,) + tuple(_structure(item) for item in value)
    if isinstance(value, ShardedTensor):
        flattened_range = value.flattened_range
        if flattened_range is not None:
            flattened_range = (flattened_range.start, flattened_range.stop)
        return (
            'ShardedTensor',
            value.key,
            value.global_shape,
            value.global_offset,
            value.axis_fragmentations,
            value.prepend_axis_num,
            value.replica_id,
            flattened_range,
            _structure(value.data),
        )
    if isinstance(value, ShardedObject):
        return (
            'ShardedObject',
            value.key,
            value.global_shape,
            value.global_offset,
            value.replica_id,
        )
    if isinstance(value, DTensor):
        return (
            'DTensor',
            tuple(value.shape),
            value.dtype,
            tuple(value.placements),
            tuple(value.device_mesh.shape),
            tuple(value.to_local().shape),
        )
    if isinstance(value, torch.Tensor):
        return (type(value).__name__, tuple(value.shape), value.dtype)
    return (type(value).__name__,)


def _dcp_terminal(value) -> bool:
    """Whether torch.distributed.checkpoint saves `value` whole, as its _traverse module decides."""
    if isinstance(value, Mapping):
        return False
    if not isinstance(value, list):
        return True
    return not any(isinstance(item, torch.Tensor) or not _dcp_terminal(item) for item in value)


def _serialized_like_dcp(value):
    """`value` with the bytes that torch.distributed.checkpoint writes for its non-tensor leaves.

    nvrx_checkpointing would store their fields, which torch.distributed.checkpoint does not load.
    """
    if isinstance(value, Mapping):
        return {key: _serialized_like_dcp(item) for key, item in value.items()}
    if not _dcp_terminal(value):
        return [_serialized_like_dcp(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def _registered_writer(state: dict) -> _Writer:
    """The writer whose registration holds `state`, registering it anew if it changed. Collective.

    A registration keeps the keys, types and tensor layouts of a state; values of other types,
    like the common state, may change size between saves.
    """
    global _writer
    structure = _structure(state)
    if _on_any_rank(_writer is None or _writer.structure != structure):
        _writer = None
        _writer = _Writer(next(_session_ids), structure)
        _writer.root.register_state_dict(state)
        _writer.root.finalize_registry()
        _writer.root.wait_for_async_completion()
    else:
        _writer.root.register_state_dict(state)
    return _writer


def save_state_dict_checkpoint(
    state_dict: dict,
    checkpoint_dir: str,
    async_save: bool = False,
    ckpt_format: str = 'torch_dist',
    content_metadata: Optional[dict] = None,
    validate_access_integrity: bool = False,
    preprocess_common_before_consistancy_check: Optional[Callable] = None,
    verify_integrity: bool = False,
) -> Optional[_PendingSave]:
    """Saves `state_dict` to `checkpoint_dir` through nvrx_checkpointing. Collective.

    Megatron sharded state dicts are written in the torch_dist layout, the state dicts of the
    torch_dcp and fsdp_dtensor formats in the torch.distributed.checkpoint layout, which their
    loaders read. Quantized tensors in the formats that nvrx_checkpointing reads are saved
    packed, and dequantized on the host while they are written.

    Returns:
        The pending save of an asynchronous save, finalized by `maybe_finalize_async_save` once
        the checkpoint is durable on every rank. None for a synchronous save, which returns once
        the checkpoint is durable.
    """
    global _pending, _executor
    from nvrx_checkpointing import checkpoint

    maybe_finalize_async_save(blocking=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if ckpt_format in _DCP_FORMATS:
        state = _serialized_like_dcp(state_dict)
    else:
        if content_metadata is not None:
            state_dict = {**state_dict, _CONTENT_METADATA_KEY: content_metadata}
        # Factories, like the SwiGLU split, slice quantized parameters only now.
        with keep_quantized_tensors():
            state, common = save_preprocess(
                state_dict, validate_access_integrity, preprocess_common_before_consistancy_check
            )
        for value in nested_values(state):
            if isinstance(value, ShardedTensor):
                value.data = packed_or_dequantized(value.data)
        if rank == 0:
            buffer = io.BytesIO()
            torch.save([common], buffer)
            state[_COMMON_STATE_KEY] = buffer.getvalue()

    writer = _registered_writer(state)
    writer.snapshot_id += 1
    writer.root.startedAt = time.time_ns()
    writer.root.save_async(writer.snapshot_id, str(checkpoint_dir))
    writer.root.wait_for_async_completion()
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='nvrx-ckpt-finalize')
    _pending = request = _PendingSave(
        _executor.submit(
            checkpoint.wait_for_ckpt_finalize, writer.root.session_id, writer.snapshot_id
        )
    )
    if verify_integrity and rank == 0:
        request.add_finalize_fn(lambda: save_integrity_manifest(str(checkpoint_dir)))
    if async_save:
        return request
    maybe_finalize_async_save(blocking=True)
    return None


def maybe_finalize_async_save(blocking: bool = False, terminate: bool = False) -> None:
    """Finalizes the pending asynchronous save once it is durable on every rank.

    Args:
        blocking (bool, optional): if True, waits for the pending save. Otherwise finalizes it
            only if it is durable on every rank, which is collective. Defaults to False.
        terminate (bool, optional): if True, afterwards stops the thread that waits for saves.
            Defaults to False.
    """
    global _pending, _executor
    request = _pending
    if request is not None and (blocking or not _on_any_rank(not request.future.done())):
        _pending = None
        try:
            request.future.result()
        except Exception as error:
            from nvrx_checkpointing.ckpt_diag import diagnose_checkpoint_server_failure

            diagnose_checkpoint_server_failure(error)
            raise RuntimeError('nvrx_checkpointing failed to save a checkpoint') from error
        for finalize_fn in request.finalize_fns:
            finalize_fn()
    if terminate and _executor is not None:
        _executor.shutdown(wait=True)
        _executor = None


def has_pending_save() -> bool:
    """Whether an asynchronous save awaits finalization. Consistent across ranks."""
    return _pending is not None


def reset() -> None:
    """Drops the pending save without finalizing it, and the registered checkpoint state."""
    global _writer, _pending, _executor
    _pending = None
    if _executor is not None:
        _executor.shutdown(wait=False, cancel_futures=True)
        _executor = None
    _writer = None


def _unsupported_reason(checkpoint, ckpt_format: str, non_persistent_ckpt: bool) -> Optional[str]:
    """Why the nvrx provider does not save this checkpoint, if it does not."""
    if ckpt_format == 'torch':
        return 'legacy torch checkpoints'
    if non_persistent_ckpt and checkpoint.non_persistent_ckpt_type != 'global':
        return f'{checkpoint.non_persistent_ckpt_type} non-persistent checkpoints'
    cfg = checkpointing.get_run_config()
    if getattr(getattr(cfg, 'train', None), 'freeze_all_layers', False):
        return 'the checkpoints of frozen layers'
    if checkpoint.async_save:
        from megatron.training.distillation import get_logits_saver

        if get_logits_saver() is not None:
            return 'asynchronous saves of distillation logits'
    return None


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def save(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpointing_context=None,
    pipeline_rank=None,
    expert_rank=None,
    tensor_rank=None,
    pipeline_parallel=None,
    expert_parallel=None,
    non_persistent_ckpt=False,
    train_data_iterator=None,
    preprocess_common_state_dict_fn=None,
    release=False,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    pp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_group: Optional[torch.distributed.ProcessGroup] = None,
    dp_gtp_remat_group: Optional[torch.distributed.ProcessGroup] = None,
    expt_dp_group: Optional[torch.distributed.ProcessGroup] = None,
    rng_state_key_prefix: str = '',
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    on_saved: Optional[Callable[[], None]] = None,
    *,
    save: Optional[str] = None,
    ckpt_format: Optional[str] = None,
    verify_integrity: Optional[bool] = None,
    adapter_key_filter: Optional[Callable[[str], bool]] = None,
):
    """Save a model, optimizer and optionally dataloader checkpoint through nvrx_checkpointing.

    The arguments are those of megatron.training.ckpt.dist_checkpointing.save. pipeline_rank,
    expert_rank, tensor_rank, pipeline_parallel, expert_parallel and expt_dp_group are unused.

    Raises:
        UnsupportedCheckpoint: if the nvrx provider does not save this checkpoint.
    """
    checkpoint = checkpointing.get_run_config().checkpoint
    save_format = checkpoint.ckpt_format if ckpt_format is None else ckpt_format
    reason = _unsupported_reason(checkpoint, save_format, non_persistent_ckpt)
    if reason is not None:
        raise UnsupportedCheckpoint(reason)
    return _save(
        iteration,
        model,
        optimizer,
        opt_param_scheduler,
        num_floating_point_operations_so_far,
        checkpointing_context=checkpointing_context,
        non_persistent_ckpt=non_persistent_ckpt,
        train_data_iterator=train_data_iterator,
        preprocess_common_state_dict_fn=preprocess_common_state_dict_fn,
        release=release,
        tp_group=tp_group,
        pp_group=pp_group,
        dp_cp_group=dp_cp_group,
        dp_group=dp_group,
        dp_gtp_remat_group=dp_gtp_remat_group,
        rng_state_key_prefix=rng_state_key_prefix,
        cp_group=cp_group,
        on_saved=on_saved,
        save=save,
        ckpt_format=save_format,
        verify_integrity=verify_integrity,
        adapter_key_filter=adapter_key_filter,
    )


def _save(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    *,
    checkpointing_context,
    non_persistent_ckpt,
    train_data_iterator,
    preprocess_common_state_dict_fn,
    release,
    tp_group,
    pp_group,
    dp_cp_group,
    dp_group,
    dp_gtp_remat_group,
    rng_state_key_prefix,
    cp_group,
    on_saved,
    save,
    ckpt_format,
    verify_integrity,
    adapter_key_filter,
):
    """Saves a checkpoint in a distributed format through nvrx_checkpointing."""
    args = checkpointing.get_args()
    cfg = checkpointing.get_run_config()
    checkpoint = cfg.checkpoint
    save_root = checkpoint.save if save is None else save
    verify_integrity = checkpoint.verify_integrity if verify_integrity is None else verify_integrity
    save_policy = dict(save=save_root, ckpt_format=ckpt_format, verify_integrity=verify_integrity)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    if has_pending_save():
        print_rank_0(
            'WARNING: Starting a checkpoint save before previous has finished. '
            'Consider increasing the checkpoint interval.'
        )
    maybe_finalize_async_save(blocking=True)

    productive_metrics = on_save_checkpoint_start(checkpoint.async_save)
    ft_integration.on_checkpointing_start()
    model = checkpointing.unwrap_model(model)

    save_dir = save_root
    if non_persistent_ckpt:
        save_dir = checkpoint.non_persistent_global_ckpt_dir or os.path.join(
            save_dir, _NON_PERSISTENT_CKPT_SUBDIR
        )
        cleanup_old_non_persistent_checkpoint(
            save_dir, leave_ckpt_num=1, do_async=checkpoint.async_save
        )
    print_rank_0(
        f'[{_timestamp()}] saving checkpoint at iteration {iteration:7d} to {save_dir} '
        f'in {ckpt_format} format'
    )

    if tp_group is None and pp_group is None:
        tp_group = mpu.get_tensor_model_parallel_group()
        pp_group = mpu.get_pipeline_model_parallel_group()
    rng_state = None
    if checkpoint.save_rng:
        rng_state = checkpointing.get_rng_state(
            ckpt_format,
            tp_group,
            pp_group,
            dp_cp_group=dp_cp_group,
            dp_group=dp_group,
            key_prefix=rng_state_key_prefix,
        )
    rerun_state = checkpointing.get_rerun_state_machine().state_dict(
        data_iterator=train_data_iterator, ckpt_format=ckpt_format
    )
    checkpoint_name = get_checkpoint_name(
        save_dir, iteration, release=release, return_base_dir=True
    )

    train_state_dict = None
    train_state = checkpointing.get_train_state()
    if train_state is not None:
        checkpoint_train_state = copy.deepcopy(train_state)
        checkpoint_train_state.iteration = iteration
        checkpoint_train_state.release = release
        checkpoint_train_state.num_floating_point_operations_so_far = (
            num_floating_point_operations_so_far
        )
        train_state_dict = checkpoint_train_state.state_dict()

    metadata = checkpointing._build_sharded_state_dict_metadata(
        dp_cp_group=dp_cp_group, ckpt_format=ckpt_format
    )
    if hasattr(cfg, "optimizer") and cfg.optimizer.use_distributed_optimizer:
        print_rank_0(
            'Storing distributed optimizer sharded state of type'
            f' {metadata["distrib_optim_sharding_type"]}'
        )
    with (
        _otel_managed_span(
            'checkpoint', 'megatron.checkpoint.save.state_dict', is_goodput_span=True
        ),
        keep_quantized_tensors(),
    ):
        state_dict = checkpointing.generate_state_dict(
            args,
            model,
            optimizer,
            opt_param_scheduler,
            rng_state,
            iteration=iteration,
            optim_sd_kwargs=dict(metadata=metadata),
            model_sd_kwargs=dict(metadata=metadata),
            rerun_state=rerun_state,
            ckpt_format=ckpt_format,
            save=save_root,
            verify_integrity=verify_integrity,
        )
        if adapter_key_filter is not None:
            state_dict = apply_peft_adapter_filter_to_state_dict(state_dict, adapter_key_filter)
    model_config = cfg.model.transformer if cfg.model is not None else args
    checkpointing.validate_glu_checkpoint_backend(model_config, ckpt_format=ckpt_format)
    state_dict = prepare_glu_checkpoint_for_save(state_dict, model_config)
    state_dict['num_floating_point_operations_so_far'] = num_floating_point_operations_so_far
    if ckpt_format == 'fsdp_dtensor':
        state_dict = preprocess_fsdp_dtensor_state_dict(cfg.model.transformer, state_dict, model[0])
    if rank == 0:
        ensure_directory_exists(checkpoint_name, check_parent=False)

    # The dataloader state lands before the checkpoint is durable, so no tracker names an
    # iteration without it. It shards on the full data-distribution axis (dp x gtp_remat).
    checkpointing.maybe_save_dataloader_state(
        train_data_iterator,
        iteration,
        getattr(args, 'dataloader_save', None),
        tp_group=tp_group,
        pp_group=pp_group,
        dp_group=dp_gtp_remat_group,
        cp_group=cp_group,
    )

    load_strategy = (checkpointing_context or {}).get('load_strategy')
    if getattr(load_strategy, 'cached_global_metadata', None) is not None:
        getattr(load_strategy, 'base_strategy', load_strategy).cached_global_metadata = None
    validate_access_integrity = checkpoint.ckpt_load_validate_sharding_integrity and (
        _writer is None or not checkpoint.ckpt_assume_constant_structure
    )
    with _otel_managed_span(
        'checkpoint', 'megatron.checkpoint.save.io_write', is_goodput_span=True
    ):
        request = save_state_dict_checkpoint(
            state_dict,
            checkpoint_name,
            async_save=checkpoint.async_save,
            ckpt_format=ckpt_format,
            content_metadata=_clean_metadata_for_serialization(metadata),
            validate_access_integrity=validate_access_integrity,
            preprocess_common_before_consistancy_check=preprocess_common_state_dict_fn,
            verify_integrity=verify_integrity,
        )
    del state_dict
    if ckpt_format == 'torch_dist' and checkpointing.has_nvidia_modelopt:
        save_sharded_modelopt_state(model, checkpoint_name, (ckpt_format, 1))

    finalize_fns = []
    if rank == 0:

        def iter_finalize_fn():
            cfg = checkpointing.get_run_config()
            tracker_filename = get_checkpoint_tracker_filename(save_dir)
            prev_iteration = 0
            save_retain_interval = checkpoint.save_retain_interval
            if save_retain_interval is not None and maybe_msc.os.path.exists(tracker_filename):
                with maybe_msc.open(tracker_filename, 'r') as f:
                    prev_iteration = int(f.read().strip())
            cfg.to_yaml(get_checkpoint_run_config_filename(checkpoint_name), checkpoint=save_policy)
            if train_state_dict is not None:
                train_state_local_filename = get_checkpoint_train_state_filename(checkpoint_name)
                train_state_global_filename = get_checkpoint_train_state_filename(
                    save_dir, prefix=_TRACKER_PREFIX
                )
                if checkpointing.MultiStorageClientFeature.is_enabled():
                    msc = checkpointing.MultiStorageClientFeature.import_package()
                    msc.torch.save(train_state_dict, train_state_local_filename)
                    msc.torch.save(train_state_dict, train_state_global_filename)
                else:
                    torch.save(train_state_dict, train_state_local_filename)
                    shutil.copy(train_state_local_filename, train_state_global_filename)
            if checkpoint.save_tokenizer_assets and ckpt_format == 'torch_dist' and iteration > 0:
                save_tokenizer_assets(get_tokenizer(), cfg.tokenizer, checkpoint_name)
            if cfg.logger.log_progress and checkpoint.async_save:
                append_to_progress_log(
                    save_root, f'Saved async checkpoint\tIteration: {iteration}', barrier=False
                )
            with maybe_msc.open(tracker_filename, 'w') as f:
                f.write('release' if release else str(iteration))
            print_rank_0(
                f'  [{_timestamp()}] successfully saved checkpoint from iteration '
                f'{int(iteration):7d} to {save_root}'
            )
            if save_retain_interval is not None and _should_delete_previous_checkpoint(
                prev_iteration, iteration, save_retain_interval
            ):
                prev_checkpoint_name = get_checkpoint_name(
                    save_root, iteration=prev_iteration, return_base_dir=True
                )
                if os.path.islink(prev_checkpoint_name):
                    print_rank_0(
                        f'  skipping deleting checkpoint from iteration {prev_iteration:7d} '
                        f'at {save_root} since it is a symbolic link'
                    )
                else:
                    threading.Thread(
                        target=_async_delete_checkpoint_impl,
                        args=(save_root, prev_iteration, cfg.logger.log_progress),
                    ).start()

        finalize_fns.append(iter_finalize_fn)
    if not torch.distributed.is_initialized() or is_last_rank():
        finalize_fns.append(
            lambda: on_save_checkpoint_success(productive_metrics, checkpoint.async_save)
        )

    if request is not None:
        for finalize_fn in finalize_fns:
            request.add_finalize_fn(finalize_fn)
        if on_saved is not None:
            request.add_finalize_fn(on_saved)
        print_rank_0(
            f'  [{_timestamp()}] scheduled an async checkpoint save at iteration '
            f'{iteration:7d} to {save_dir}'
        )
    else:
        for finalize_fn in finalize_fns:
            finalize_fn()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if on_saved is not None:
            on_saved()
    ft_integration.on_checkpointing_end(is_async_finalization=False)
