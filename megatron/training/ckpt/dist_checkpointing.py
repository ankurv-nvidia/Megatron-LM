# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Saves of training checkpoints through dist_checkpointing: the deprecated dist checkpoint provider.

megatron.training.checkpointing.save_checkpoint delegates to `save` when the dist provider is
selected, and for the checkpoints that the nvrx provider does not save: legacy torch and local
non-persistent checkpoints, the checkpoints of frozen layers and asynchronous saves of distillation
logits. This module is Megatron's save path as it was before nvrx_checkpointing, and is removed with
the dist provider. The functions that tests patch in megatron.training.checkpointing are called
through that module.
"""

import copy
import os
import shutil
import threading
from datetime import datetime
from time import time
from typing import Callable, Optional

import torch

from megatron.core import dist_checkpointing, mpu
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelSaveStrategyWrapper,
)
from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy
from megatron.core.dist_checkpointing.utils import _clean_metadata_for_serialization
from megatron.core.msc_utils import maybe_msc
from megatron.core.post_training.modelopt.checkpointing import (
    save_modelopt_state,
    save_sharded_modelopt_state,
)
from megatron.training import checkpointing, ft_integration
from megatron.training.async_utils import (
    get_save_and_finalize_callbacks,
    is_empty_async_queue,
    schedule_async_save,
)
from megatron.training.checkpointing import (
    _NON_PERSISTENT_CKPT_SUBDIR,
    _TRACKER_PREFIX,
    CheckpointType,
    _async_delete_checkpoint_impl,
    _otel_managed_span,
    _should_delete_previous_checkpoint,
    apply_peft_adapter_filter_to_state_dict,
    cleanup_old_non_persistent_checkpoint,
    ensure_directory_exists,
    get_checkpoint_name,
    get_checkpoint_tracker_filename,
    get_distributed_optimizer_checkpoint_name,
    logger,
    preprocess_fsdp_dtensor_state_dict,
    save_tokenizer_assets,
)
from megatron.training.ckpt.glu_checkpointing import prepare_glu_checkpoint_for_save
from megatron.training.global_vars import get_tokenizer
from megatron.training.one_logger_utils import on_save_checkpoint_start, on_save_checkpoint_success
from megatron.training.utils import append_to_progress_log, is_last_rank, print_rank_0, warn_rank_0
from megatron.training.utils.checkpoint_utils import get_checkpoint_train_state_filename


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
    """Save a model, optimizer and optionally dataloader checkpoint.

    Checkpointing context is used to persist some checkpointing state
    throughout a single job. Must be initialized externally (not used if None).

    If non_persistent_ckpt is True,
    the checkpoint will be saved with special functionality for removing old checkpoints.
    There are several types of non-persistent checkpoints:
    "global" - Saved as a standard checkpoint (e.g., on Lustre) with old checkpoints being removed.
    "local" - Each rank saves a portion of the checkpoint locally (e.g., on SSD/ramdisk).

    Dataloader checkpoint is only saved if the dataloader supports it. Currently this applies only
    to the Megatron Energon dataloader (multimodal) and not the built-in Megatron dataloader (text-only).

    Args:
        dp_cp_group: Data parallel + context parallel group (default: None, falls back to mpu API)
        dp_group: Data parallel replicate group, for RNG state and checkpoint replicas
            (default: None, falls back to mpu API)
        dp_gtp_remat_group: Full data-distribution group (dp x gtp_remat), for indexing the
            per-rank dataloader state (default: None, falls back to mpu API)
        expt_dp_group: Expert data parallel group (default: None, falls back to mpu API)
        cp_group: Context-parallel group for dataloader saving. Falls back to the MPU group
            when available. Callers using CP without global MPU initialization must pass it.
        on_saved: Called once the checkpoint is durable: after the barrier of a synchronous
            save, as a finalize function of an asynchronous one.
        save, ckpt_format, verify_integrity: The directory, format and integrity check of this
            save where they differ from the run's checkpoint section (checkpoint conversion saves
            in another format and directory). Everything else (the async worker and its knobs,
            the local checkpoint manager and its directories, replication) is run-wide and
            follows the section, which is not written.
    """
    start_ckpt = time()
    args = checkpointing.get_args()
    cfg = checkpointing.get_run_config()
    checkpoint = cfg.checkpoint
    # The values of this save; ``ckpt_format`` below is the format actually written. The run
    # config persisted with the checkpoint carries them in its checkpoint section, so the saved
    # metadata describes the file it sits next to (a converted checkpoint records the format it
    # was written in); the registered section is not written.
    save_root = checkpoint.save if save is None else save
    save_format = checkpoint.ckpt_format if ckpt_format is None else ckpt_format
    verify_integrity = checkpoint.verify_integrity if verify_integrity is None else verify_integrity
    save_policy = dict(save=save_root, ckpt_format=save_format, verify_integrity=verify_integrity)

    if checkpoint.async_save and not is_empty_async_queue():
        print_rank_0(
            'WARNING: Starting a checkpoint save before previous has finished. Consider increasing the checkpoint interval.'
        )

    # Prepare E2E metrics at start of save checkpoint
    productive_metrics = on_save_checkpoint_start(checkpoint.async_save)

    # Monitor for the checkpointing timeout (no-op if FT is not enabled)
    ft_integration.on_checkpointing_start()

    # Only rank zero of the data parallel writes to the disk.
    model = checkpointing.unwrap_model(model)

    # --freeze-all-layers: weights are frozen, so skip the weight write and its finalizers; dump
    # progress is recorded separately via the post-logits finalize (see the async block below).
    skip_weight_ckpt = getattr(getattr(cfg, "train", None), "freeze_all_layers", False)

    # Handle non_persistent_ckpt flag. Besides overwriting the save directory and the checkpoint
    # type, non-persistent global ckpt requires no additional logic
    ckpt_type = CheckpointType.GLOBAL if save_format != 'torch' else CheckpointType.LEGACY
    save_dir = save_root
    if non_persistent_ckpt:
        if checkpoint.non_persistent_ckpt_type == 'global':
            ckpt_type = CheckpointType.GLOBAL
            save_dir = (
                checkpoint.non_persistent_global_ckpt_dir
                if checkpoint.non_persistent_global_ckpt_dir
                else os.path.join(save_dir, _NON_PERSISTENT_CKPT_SUBDIR)
            )
            # TODO Can we ensure the previous checkpoint is saved? We don't want to allow two saves in parallel.
            cleanup_old_non_persistent_checkpoint(
                save_dir, leave_ckpt_num=1, do_async=checkpoint.async_save
            )
        elif checkpoint.non_persistent_ckpt_type == 'local':
            ckpt_type = CheckpointType.LOCAL
            save_dir = checkpointing_context['local_checkpoint_manager'].local_ckpt_dir
        else:
            raise NotImplementedError(
                f'Please use local or global non-persistent checkpoints (got: {checkpoint.non_persistent_ckpt_type})'
            )

    ckpt_format = save_format if ckpt_type == CheckpointType.GLOBAL else 'torch'
    print_rank_0(
        f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] saving checkpoint '
        f'at iteration {iteration:7d} to {save_dir} in {ckpt_format} format'
    )

    # Collect rng state across data parallel ranks.
    if tp_group is None and pp_group is None:
        tp_group = mpu.get_tensor_model_parallel_group()
        pp_group = mpu.get_pipeline_model_parallel_group()

    rng_state = None
    if checkpoint.save_rng:
        rng_state = checkpointing.get_rng_state(
            save_format,
            tp_group,
            pp_group,
            dp_cp_group=dp_cp_group,
            dp_group=dp_group,
            key_prefix=rng_state_key_prefix,
        )

    # Collect rerun state across all ranks
    rerun_state_machine = checkpointing.get_rerun_state_machine()
    rerun_state = rerun_state_machine.state_dict(
        data_iterator=train_data_iterator, ckpt_format=save_format
    )

    # Checkpoint name.
    return_base_dir = ckpt_type != CheckpointType.LEGACY
    checkpoint_name = get_checkpoint_name(
        save_dir,
        iteration,
        release=release,
        pipeline_parallel=pipeline_parallel,
        tensor_rank=tensor_rank,
        pipeline_rank=pipeline_rank,
        expert_parallel=expert_parallel,
        expert_rank=expert_rank,
        return_base_dir=return_base_dir,
    )

    # Save distributed optimizer's custom parameter state.
    can_save_optim = optimizer is not None and hasattr(cfg, "optimizer")
    if (
        can_save_optim
        and cfg.optimizer.use_distributed_optimizer
        and checkpoint.save_optim
        and ckpt_type == CheckpointType.LEGACY
    ):
        optim_checkpoint_name = get_distributed_optimizer_checkpoint_name(checkpoint_name)
        ensure_directory_exists(optim_checkpoint_name)
        if not optimizer.is_stub_optimizer:
            optimizer.save_parameter_state(optim_checkpoint_name)

    async_save_request = None
    if checkpoint.async_save:
        if ckpt_type == CheckpointType.LEGACY:
            raise NotImplementedError(
                'Async checkpoint save not implemented for legacy checkpoints'
            )
        elif ckpt_type == CheckpointType.GLOBAL and save_format not in [
            'torch_dist',
            'torch_dcp',
            'fsdp_dtensor',
        ]:
            raise NotImplementedError(
                f'Async checkpoint save not implemented for {save_format} distributed checkpoint format'
            )

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    dp_rank = 0
    expt_dp_rank = 0
    if torch.distributed.is_initialized():
        dp_rank = checkpointing.get_pg_rank(dp_group) if dp_group is not None else mpu.get_data_parallel_rank()
        expt_dp_rank = (
            checkpointing.get_pg_rank(expt_dp_group)
            if expt_dp_group is not None
            else mpu.get_expert_data_parallel_rank()
        )

    train_state = checkpointing.get_train_state()
    train_state_dict = None
    if train_state is not None:
        # Snapshot before dispatching any save; serialization types belong to TrainState.
        checkpoint_train_state = copy.deepcopy(train_state)
        checkpoint_train_state.iteration = iteration
        checkpoint_train_state.release = release
        checkpoint_train_state.num_floating_point_operations_so_far = num_floating_point_operations_so_far
        train_state_dict = checkpoint_train_state.state_dict()

    # Collect args, model, RNG.
    # For LEGACY checkpoints, every unique (tp_rank, ep_rank) shard must be written by
    # exactly one rank. Neither dp_rank==0 nor edp_rank==0 alone covers all shards when
    # the dense and expert parallelism layouts disagree (e.g. TP > EP*ETP); the union
    # does, with at most one rank per (tp_rank, ep_rank) inside any DP group.
    if not skip_weight_ckpt and (
        not torch.distributed.is_initialized()
        or ckpt_type != CheckpointType.LEGACY
        or dp_rank == 0
        or expt_dp_rank == 0
    ):
        if ckpt_type != CheckpointType.LEGACY:
            sharded_sd_metadata = checkpointing._build_sharded_state_dict_metadata(
                dp_cp_group=dp_cp_group, ckpt_format=save_format
            )
            if hasattr(cfg, "optimizer") and cfg.optimizer.use_distributed_optimizer:
                print_rank_0(
                    f'Storing distributed optimizer sharded state of type'
                    f' {sharded_sd_metadata["distrib_optim_sharding_type"]}'
                )
        else:
            sharded_sd_metadata = None
        with _otel_managed_span('checkpoint', 'megatron.checkpoint.save.state_dict', is_goodput_span=True):
            state_dict = checkpointing.generate_state_dict(
                args,
                model,
                optimizer,
                opt_param_scheduler,
                rng_state,
                iteration=iteration,
                optim_sd_kwargs=dict(metadata=sharded_sd_metadata),
                model_sd_kwargs=dict(metadata=sharded_sd_metadata),
                rerun_state=rerun_state,
                ckpt_format=save_format,
                save=save_root,
                verify_integrity=verify_integrity,
            )
            if adapter_key_filter is not None:
                # Adapter-only checkpoint: keep only the adapter weights (plus router expert bias).
                state_dict = apply_peft_adapter_filter_to_state_dict(state_dict, adapter_key_filter)

        model_config = cfg.model.transformer if cfg.model is not None else args
        checkpointing.validate_glu_checkpoint_backend(model_config, ckpt_format=ckpt_format)
        state_dict = prepare_glu_checkpoint_for_save(state_dict, model_config)
        state_dict['num_floating_point_operations_so_far'] = num_floating_point_operations_so_far
        if ckpt_type == CheckpointType.GLOBAL and ckpt_format == 'torch_dist':
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                # TODO Handle non-empty directories (e.g., after a crash during saving).
                ensure_directory_exists(checkpoint_name, check_parent=False)
            if checkpointing_context is not None and 'save_strategy' in checkpointing_context:
                save_strategy = checkpointing_context['save_strategy']
                # Already saved once before - don't need to rerun sharding validation
                validate_sharding_integrity = not checkpoint.ckpt_assume_constant_structure
            else:
                validate_sharding_integrity = True
                save_strategy = TorchDistSaveShardedStrategy(
                    cpu_shm_mode=checkpoint.async_ckpt_use_cpu_shm
                )
                # Writers per rank. Independent of ckpt_assume_constant_structure.
                if checkpoint.async_save:
                    save_strategy.thread_count = checkpoint.dist_ckpt_workers
                elif checkpoint.dist_ckpt_workers != 1:
                    # We don't allow per-rank parallel save for sync save
                    logger.warning(
                        'Per-rank parallel save is not supported for sync save. '
                        'Setting checkpoint.dist_ckpt_workers to 1'
                    )
                    save_strategy.thread_count = 1
                if checkpoint.ckpt_assume_constant_structure and save_format == 'torch_dist':
                    save_strategy.use_cached_ckpt_structure = checkpoint.ckpt_assume_constant_structure
                    if (
                        checkpointing_context is not None
                        and 'load_strategy' in checkpointing_context
                    ):
                        load_strategy = checkpointing_context['load_strategy']
                        cached_global_metadata = getattr(
                            load_strategy, 'cached_global_metadata', None
                        )
                        if cached_global_metadata is not None:
                            # Only the async save reuses the loaded metadata. Move the reference
                            # out of the load strategy (the wrapped one, for a fully parallel
                            # load) so that the metadata is freed once the save has used it.
                            getattr(
                                load_strategy, 'base_strategy', load_strategy
                            ).cached_global_metadata = None
                            if checkpoint.async_save:
                                logger.debug(
                                    'Plugging in the read metadata from the load strategy...'
                                )
                                save_strategy.cached_global_metadata = cached_global_metadata
                        else:
                            logger.debug(
                                'Failed to plug in the read metadata from the load strategy...'
                            )

                if checkpoint.fully_parallel_save:
                    if checkpoint.ckpt_fully_parallel_save_process_group == 'dp':
                        process_group = (
                            dp_cp_group
                            if dp_cp_group is not None
                            else mpu.get_data_parallel_group(with_context_parallel=True)
                        )
                    elif checkpoint.ckpt_fully_parallel_save_process_group == 'ep_dp':
                        process_group = (
                            expt_dp_group
                            if expt_dp_group is not None
                            else mpu.get_expert_data_parallel_group()
                        )
                    save_strategy = FullyParallelSaveStrategyWrapper(
                        save_strategy,
                        process_group,
                        checkpoint.ckpt_assume_constant_structure,
                        validate_access_integrity=checkpoint.ckpt_load_validate_sharding_integrity,
                        pg_cache_path=checkpoint.ckpt_pg_tensors_cache_path,
                        pg_cache_create=checkpoint.ckpt_pg_tensors_cache_create,
                    )
            # Allow opting out of save-side sharding validation entirely (even on
            # the first save) via --no-ckpt-load-validate-sharding-integrity. This
            # skips the world-wide determine_global_metadata all_gather_object.
            if not checkpoint.ckpt_load_validate_sharding_integrity:
                validate_sharding_integrity = False
            # Store save strategy for future checkpoint saves
            if checkpointing_context is not None:
                checkpointing_context['save_strategy'] = save_strategy
            end_ckpt = time()
            logger.debug(
                f'rank: {rank}, takes {end_ckpt - start_ckpt} to prepare state dict for ckpt '
            )
            with _otel_managed_span('checkpoint', 'megatron.checkpoint.save.io_write', is_goodput_span=True):
                async_save_request = dist_checkpointing.save(
                    state_dict,
                    checkpoint_name,
                    save_strategy,
                    async_sharded_save=checkpoint.async_save,
                    validate_access_integrity=validate_sharding_integrity,
                    preprocess_common_before_consistancy_check=preprocess_common_state_dict_fn,
                    content_metadata=_clean_metadata_for_serialization(sharded_sd_metadata),
                    verify_integrity=verify_integrity,
                )
            # [ModelOpt]: save sharded modelopt_state
            if checkpointing.has_nvidia_modelopt:
                save_sharded_modelopt_state(model, checkpoint_name, (save_format, 1))
        elif ckpt_type == CheckpointType.GLOBAL and ckpt_format in ['torch_dcp', 'fsdp_dtensor']:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                # TODO Handle non-empty directories (e.g., after a crash during saving).
                ensure_directory_exists(checkpoint_name, check_parent=False)

            if ckpt_format == 'fsdp_dtensor':
                state_dict = preprocess_fsdp_dtensor_state_dict(cfg.model.transformer, state_dict, model[0])

            if checkpoint.async_save:
                from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import (
                    FileSystemWriterAsync,
                )
                from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
                    save_state_dict_async_plan,
                )

                planner = torch.distributed.checkpoint.DefaultSavePlanner()
                coordinator_rank = 0
                fs_storage_writer = FileSystemWriterAsync(
                    checkpoint_name,
                    thread_count=checkpoint.dist_ckpt_workers,
                    use_msc=checkpointing.MultiStorageClientFeature.is_enabled(),
                    use_cpu_shm_for_gpu_tensors=checkpoint.async_ckpt_use_cpu_shm,
                )

                pending_save = save_state_dict_async_plan(
                    state_dict,
                    fs_storage_writer,
                    None,
                    coordinator_rank,
                    planner=planner,
                    enable_cache=checkpoint.ckpt_assume_constant_structure,
                )
                async_save_request = get_save_and_finalize_callbacks(
                    fs_storage_writer, pending_save
                )
            else:
                fs_storage_writer = torch.distributed.checkpoint.FileSystemWriter(checkpoint_name)
                torch.distributed.checkpoint.save(
                    state_dict=state_dict, storage_writer=fs_storage_writer
                )
        else:
            # [ModelOpt]: Inject modelopt_state into state_dict
            if checkpointing.has_nvidia_modelopt:
                if ckpt_type == CheckpointType.LOCAL:
                    print_rank_0('WARNING: Local checkpointing does not support nvidia_modelopt.')
                else:
                    save_modelopt_state(model, state_dict)

            end_ckpt = time()
            logger.debug(
                f'rank: {rank}, takes {end_ckpt - start_ckpt} to prepare state dict for ckpt '
            )
            if ckpt_type == CheckpointType.LOCAL:
                # Local checkpoints have no YAML sidecar; persist the full run config here.
                state_dict['run_config'] = checkpointing.get_run_config().to_dict(checkpoint=save_policy)
                try:
                    from megatron.core.dist_checkpointing.tensor_aware_state_dict import (
                        MCoreTensorAwareStateDict,
                    )
                except ModuleNotFoundError:
                    raise RuntimeError(
                        "The 'nvidia_resiliency_ext' module is required for local "
                        'checkpointing but was not found. Please ensure it is installed.'
                    )
                if (sharded_sd_metadata or {}).get('distrib_optim_sharding_type') in [
                    'fully_reshardable',
                    'dp_zero_gather_scatter',
                ]:
                    # Note: Currently full reshardabilty is not supported when local checkpoints are used.
                    raise RuntimeError(
                        f"Local checkpointing does not support optimizer sharding type '{sharded_sd_metadata['distrib_optim_sharding_type']}'. "
                        "Don't use '--dist-ckpt-optim-fully-reshardable' when saving local checkpoints."
                    )
                if train_state_dict is not None:
                    state_dict['train_state_metadata'] = train_state_dict
                algo = checkpoint.non_persistent_local_ckpt_algo
                cached_metadata = None
                if (
                    checkpoint.ckpt_assume_constant_structure
                    and 'local_checkpoint_cache' in checkpointing_context
                ):
                    cached_metadata = checkpointing_context['local_checkpoint_cache']
                state_dict_for_save, cacheable_metadata = MCoreTensorAwareStateDict.from_state_dict(
                    state_dict,
                    algo=algo,
                    cached_metadata=cached_metadata,
                    parallelization_group=(
                        dp_cp_group
                        if dp_cp_group is not None
                        else mpu.get_data_parallel_group(with_context_parallel=True)
                    ),
                )
                async_save_request = checkpointing_context['local_checkpoint_manager'].save(
                    state_dict_for_save, iteration, is_async=bool(checkpoint.async_save)
                )
                checkpointing_context['local_checkpoint_cache'] = cacheable_metadata
            else:
                assert ckpt_type == CheckpointType.LEGACY
                # Save.
                ensure_directory_exists(checkpoint_name)
                torch.save(state_dict, checkpoint_name)

    # Save dataloader state if the external dataloader supports it. This runs after the
    # checkpoint write: the dataloader state lands in the same iteration directory, and
    # dist_checkpointing.save treats a non-empty directory as a partial checkpoint left by a
    # crash. The dataloader shards on the full data-distribution axis, so gtp_remat peers hold
    # distinct micro-batches and need distinct state files: pass dp x gtp_remat here, not the
    # replicate dp_group.
    checkpointing.maybe_save_dataloader_state(
        train_data_iterator,
        iteration,
        getattr(args, 'dataloader_save', None),
        tp_group=tp_group,
        pp_group=pp_group,
        dp_group=dp_gtp_remat_group,
        cp_group=cp_group,
    )

    start_misc = time()
    if ckpt_type != CheckpointType.LOCAL:
        if not checkpoint.async_save:
            assert async_save_request is None
            # Wait so everyone is done (necessary)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

    # And update the latest iteration
    if not skip_weight_ckpt and (
        not torch.distributed.is_initialized()
        or torch.distributed.get_rank() == 0
    ):
        tracker_filename = get_checkpoint_tracker_filename(save_dir)

        if ckpt_type == CheckpointType.LOCAL:

            def iter_finalize_fn():
                cfg = checkpointing.get_run_config()
                print_rank_0(
                    f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] successfully '
                    f'saved local checkpoint from iteration {iteration:7d}'
                )
                if cfg.logger.log_progress and checkpoint.async_save:
                    append_to_progress_log(
                        save_root,
                        f'Saved async local checkpoint\tIteration: {iteration}',
                        barrier=False,
                    )

        else:

            def _rank_and_size(explicit_rank, group, mpu_rank_fn, mpu_size_fn):
                rank = (
                    explicit_rank
                    if explicit_rank is not None
                    else checkpointing.get_pg_rank(group) if group is not None else mpu_rank_fn()
                )
                size = checkpointing.get_pg_size(group) if group is not None else mpu_size_fn()
                return rank + 1, size

            tensor_mp_rank, tp_size_to_print = _rank_and_size(
                tensor_rank,
                tp_group,
                mpu.get_tensor_model_parallel_rank,
                mpu.get_tensor_model_parallel_world_size,
            )
            pipeline_mp_rank, pp_size_to_print = _rank_and_size(
                pipeline_rank,
                pp_group,
                mpu.get_pipeline_model_parallel_rank,
                mpu.get_pipeline_model_parallel_world_size,
            )
            gtp_remat_rank = mpu.get_gtp_weight_remat_rank() + 1
            gtp_remat_size_to_print = mpu.get_gtp_weight_remat_world_size()

            def iter_finalize_fn():
                cfg = checkpointing.get_run_config()
                prev_iteration = 0
                save_retain_interval = checkpoint.save_retain_interval
                if save_retain_interval is not None:
                    if maybe_msc.os.path.exists(tracker_filename):
                        with maybe_msc.open(tracker_filename, 'r') as f:
                            prev_iteration = int(f.read().strip())
                # Save run_config.yaml
                checkpoint_name = get_checkpoint_name(
                    save_dir,
                    release=release,
                    iteration=iteration,
                    return_base_dir=True,
                )
                from megatron.training.utils.checkpoint_utils import (
                    get_checkpoint_run_config_filename,
                )

                run_config_filename = get_checkpoint_run_config_filename(checkpoint_name)

                # NOTE(@maanug-nv): this try-except is a temporary safeguard for
                # unit tests that do not create a config container.
                # in the future, run_config.to_yaml() should always run.
                try:
                    run_config = checkpointing.get_run_config()
                except AssertionError as e:
                    if str(e) != 'run config is not initialized.':
                        raise
                    warn_rank_0(f'WARNING: {e} Skipping save of run_config.yaml to checkpoint.')
                else:
                    run_config.to_yaml(run_config_filename, checkpoint=save_policy)

                train_state_local_filename = get_checkpoint_train_state_filename(checkpoint_name)
                train_state_global_filename = get_checkpoint_train_state_filename(save_dir, prefix=_TRACKER_PREFIX)

                if train_state_dict is not None:
                    if checkpointing.MultiStorageClientFeature.is_enabled():
                        msc = checkpointing.MultiStorageClientFeature.import_package()
                        msc.torch.save(train_state_dict, train_state_local_filename)
                    else:
                        torch.save(train_state_dict, train_state_local_filename)

                if (
                    checkpoint.save_tokenizer_assets
                    and save_format == 'torch_dist'
                    and iteration > 0
                ):
                    save_tokenizer_assets(get_tokenizer(), cfg.tokenizer, checkpoint_name)
                if cfg.logger.log_progress and checkpoint.async_save:
                    append_to_progress_log(
                        save_root, f'Saved async checkpoint\tIteration: {iteration}', barrier=False
                    )

                if train_state_dict is not None:
                    if checkpointing.MultiStorageClientFeature.is_enabled():
                        msc = checkpointing.MultiStorageClientFeature.import_package()
                        msc.torch.save(train_state_dict, train_state_global_filename)
                    else:
                        shutil.copy(train_state_local_filename, train_state_global_filename)

                with maybe_msc.open(tracker_filename, 'w') as f:
                    f.write('release' if release else str(iteration))

                print_rank_0(
                    f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] successfully saved '
                    f'checkpoint from iteration {int(iteration):7d} to {save_root} '
                    f'[ t {tensor_mp_rank}/{tp_size_to_print}, '
                    f'gtp_remat {gtp_remat_rank}/{gtp_remat_size_to_print}, '
                    f'p {pipeline_mp_rank}/{pp_size_to_print} ]'
                )

                if save_retain_interval is not None:
                    if _should_delete_previous_checkpoint(
                        prev_iteration, iteration, save_retain_interval
                    ):
                        checkpoint_name = get_checkpoint_name(
                            save_root, iteration=prev_iteration, return_base_dir=True
                        )
                        # Don't delete if `checkpoint_name` is a symbolic link.
                        if os.path.islink(
                            checkpoint_name
                        ):  # TODO: Make this work with MSC remote paths?
                            print_rank_0(
                                f'  skipping deleting checkpoint from iteration {prev_iteration:7d} '
                                f'at {save_root} since it is a symbolic link'
                            )
                        else:
                            th = threading.Thread(
                                target=_async_delete_checkpoint_impl,
                                args=(save_root, prev_iteration, cfg.logger.log_progress),
                            )
                            th.start()

        if checkpoint.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(iter_finalize_fn)
        else:
            iter_finalize_fn()

    # Additional callback for one_logger (last rank)
    if not skip_weight_ckpt and (
        not torch.distributed.is_initialized() or is_last_rank()
    ):

        def onelogger_finalize_fn():
            on_save_checkpoint_success(productive_metrics, checkpoint.async_save)

        if checkpoint.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(onelogger_finalize_fn)
        else:
            onelogger_finalize_fn()

    if checkpoint.async_save:
        # Schedule logits flush AFTER the checkpoint request so the persistent
        # worker processes checkpoint preload first (unblocking the main
        # thread), then writes logits in the background.  Finalize_fns are
        # moved from the checkpoint request to the logits request so that
        # "success" callbacks only fire after both writes are confirmed.
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest

        from megatron.training.distillation import get_logits_saver

        logits_saver = get_logits_saver()
        if logits_saver is not None:
            # In frozen-dump mode there is no checkpoint request (async_save_request is None); the
            # logits request then owns its own finalize_fns.
            if async_save_request is not None:
                logits_finalize_fns = async_save_request.finalize_fns.copy()
                async_save_request.finalize_fns.clear()
            else:
                logits_finalize_fns = []
            # Record run progress AFTER the logits tar is confirmed written, so a resumed job
            # never skips or replays a window. Written by the TP0/CP0/DP0 owner on the last
            # pipeline stage -- deliberately *not* is_last_rank(), which has no guaranteed
            # relationship to TP/CP ownership (tp_rank == tp_size - 1 there, by default, when
            # tp_size > 1) and would attach this to a rank whose take_pending_data() is always
            # empty, defeating the "AFTER the write" guarantee whenever tp_size > 1.
            if skip_weight_ckpt and (
                not torch.distributed.is_initialized()
                or (
                    logits_saver.tp_rank == 0
                    and logits_saver.cp_rank == 0
                    and logits_saver.dp_rank == 0
                )
            ):

                def progress_finalize_fn():
                    tracker_filename = get_checkpoint_tracker_filename(save_root)
                    with maybe_msc.open(tracker_filename, 'w') as f:
                        f.write(str(iteration))
                    print(f"  recorded logits-dump progress: iteration "
                          f"{iteration} to {tracker_filename}", flush=True)

                logits_finalize_fns.append(progress_finalize_fn)
            async_logits_request = AsyncRequest(
                async_fn=logits_saver._write_batched_tar,
                async_fn_args=logits_saver.take_pending_data(),
                finalize_fns=logits_finalize_fns,
            )

        if on_saved is not None and async_save_request is not None:
            async_save_request.add_finalize_fn(on_saved)
        if async_save_request is not None:
            schedule_async_save(async_save_request)
        if logits_saver is not None:
            schedule_async_save(async_logits_request)
        print_rank_0(
            f'  [{datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")}] scheduled '
            f'an async checkpoint save at iteration {iteration:7d} to {save_dir}'
        )

    end_misc = time()
    logger.debug(f'rank: {rank}, takes {end_misc - start_misc} to finalize ckpt save ')

    if not checkpoint.async_save:
        # Add a barrier so that all ranks wait for finalization to complete
        # before returning from this function.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if on_saved is not None:
            on_saved()

    ft_integration.on_checkpointing_end(is_async_finalization=False)
