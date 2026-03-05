# Copyright (c) 2025. All rights reserved.

"""Utilities for GPU memory profiling experiments on RTX 4090.

This module provides tools for monitoring and analyzing GPU memory usage
during Megatron-LM training, including:
  - Point-in-time memory probes with synchronized output across ranks.
  - Hook-based memory tracking at the first and last decoder layer boundaries.
  - Background report generation:
      * Detailed per-hook Excel reports (allocator summary, active blocks,
        live GC tensors, inactive block distribution).
      * Lightweight CSV summary logs for quick inspection.

Typical usage in training.py:

    from megatron.training.exp_on_4090_utils import memory_probe, MemoryAnalyzer

    memory_probe("After initialization")

    analyzer = MemoryAnalyzer(args, num_microbatches)
    analyzer.register_hooks(model)
    # ... training loop ...
    analyzer.cleanup()
"""

import csv
import datetime
import gc
import os
import queue
import threading
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed

# ---------------------------------------------------------------------------
# Optional heavy dependencies – gracefully degrade when unavailable.
# ---------------------------------------------------------------------------
try:
    import pandas as pd

    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False

try:
    import pynvml

    pynvml.nvmlInit()
    _PYNVML_AVAILABLE = True
except (ImportError, Exception):
    _PYNVML_AVAILABLE = False


# ===========================================================================
# Standalone helpers
# ===========================================================================


def memory_probe(label: str) -> None:
    """Print a point-in-time GPU memory snapshot on Rank 0 with barrier sync.

    This is useful for understanding memory consumption at specific
    milestones (e.g. after model init, after optimizer init, etc.).

    Args:
        label: A human-readable label describing the probe point.
    """
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    if torch.distributed.get_rank() == 0:
        snapshot = torch.cuda.memory_snapshot()
        active_total_mb = 0.0
        inactive_total_mb = 0.0

        for segment in snapshot:
            for block in segment["blocks"]:
                size_mb = block["size"] / (1024 * 1024)
                if block["state"] == "active_allocated":
                    active_total_mb += size_mb
                elif block["state"] == "inactive":
                    inactive_total_mb += size_mb

        print(f"\n{'=' * 80}")
        print(f"|| MEMORY PROBE at: {label} (Rank 0)")
        print(f"|| --> Active Allocated Memory: {active_total_mb:.2f} MB")
        print(f"|| --> Inactive Cached Memory:  {inactive_total_mb:.2f} MB")
        print(f"{'=' * 80}\n", flush=True)
        time.sleep(1)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def get_real_gpu_memory_usage_mb(device_id: Optional[int] = None) -> float:
    """Query real GPU memory usage in MB via NVML (nvidia-smi equivalent).

    Returns -1.0 if NVML is not available or the query fails.
    """
    if not _PYNVML_AVAILABLE:
        return -1.0
    if device_id is None:
        device_id = torch.cuda.current_device()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return mem_info.used / (1024 ** 2)
    except pynvml.NVMLError as e:
        print(f"Warning: Could not get memory info for device {device_id}: {e}")
        return -1.0


# ===========================================================================
# MemoryAnalyzer – hook-based profiling with background report writers
# ===========================================================================


class MemoryAnalyzer:
    """GPU memory analyzer using model hooks and background writer threads.

    Registers forward / backward hooks on the **first** and **last** decoder
    layers and asynchronously writes two kinds of reports:

    1. **Detailed Excel reports** – full allocator snapshot, active block
       distribution, live GC tensor inventory, and inactive block histogram
       for selected training steps.
    2. **CSV summary log** – lightweight per-hook row with high-level memory
       counters for selected training steps.

    Args:
        args: Megatron training arguments (needs ``curr_iteration``,
            ``pipeline_model_parallel_size``, ``tensorboard_dir``).
        num_microbatches: Number of micro-batches per training step.
        detailed_report_steps: Steps at which to produce detailed Excel
            reports.  Defaults to ``[6, 10]``.
        rough_log_steps: Steps at which to produce CSV summary rows.
            Defaults to ``[0, 1, 2]``.

    Example::

        analyzer = MemoryAnalyzer(args, get_num_microbatches())
        analyzer.register_hooks(model)
        # ... run training loop ...
        analyzer.cleanup()
    """

    DEFAULT_DETAILED_REPORT_STEPS: List[int] = [6, 10]
    DEFAULT_ROUGH_LOG_STEPS: List[int] = [0, 1, 2]

    def __init__(
        self,
        args,
        num_microbatches: int,
        detailed_report_steps: Optional[List[int]] = None,
        rough_log_steps: Optional[List[int]] = None,
    ):
        self._args = args
        self._num_microbatches = num_microbatches
        self._pp_size = args.pipeline_model_parallel_size
        self._tensorboard_dir = getattr(args, "tensorboard_dir", None)

        self._detailed_report_steps = (
            detailed_report_steps
            if detailed_report_steps is not None
            else self.DEFAULT_DETAILED_REPORT_STEPS
        )
        self._rough_log_steps = (
            rough_log_steps
            if rough_log_steps is not None
            else self.DEFAULT_ROUGH_LOG_STEPS
        )

        # Per-iteration state tracking
        self._last_iteration_processed: int = -1
        self._hooks_fired_in_iteration: Dict[Tuple, int] = {}
        self._rough_log_trigger_idx: int = 0

        # Queues for producer (hooks) → consumer (writer threads) communication
        self._detailed_data_queue: queue.Queue = queue.Queue()
        self._rough_log_queue: queue.Queue = queue.Queue()

        # Background writer threads (Rank 0 only)
        self._excel_writer_thread: Optional[threading.Thread] = None
        self._csv_writer_thread: Optional[threading.Thread] = None

        # Hook handles for later removal
        self._hook_handles: list = []

        # Start writers on Rank 0
        if torch.distributed.get_rank() == 0:
            self._start_background_threads()

    # ------------------------------------------------------------------
    # Background thread management
    # ------------------------------------------------------------------

    def _start_background_threads(self) -> None:
        print(
            "\n[MemoryAnalyzer] Starting background writer threads ...",
            flush=True,
        )
        self._excel_writer_thread = threading.Thread(
            target=self._excel_writer_loop, daemon=True, name="mem-excel-writer"
        )
        self._excel_writer_thread.start()

        self._csv_writer_thread = threading.Thread(
            target=self._csv_writer_loop, daemon=True, name="mem-csv-writer"
        )
        self._csv_writer_thread.start()

    # ------------------------------------------------------------------
    # Hook callback (runs in the main training thread)
    # ------------------------------------------------------------------

    def _hook_callback(self, hook_type: str, module, *args_ignored) -> None:
        """Non-blocking hook that enqueues memory snapshots for background processing."""
        try:
            current_iter = self._args.curr_iteration
        except AttributeError:
            current_iter = -1

        is_detailed = current_iter in self._detailed_report_steps
        is_rough = current_iter in self._rough_log_steps

        if not is_detailed and not is_rough:
            return

        if torch.distributed.get_rank() != 0:
            return

        # Track iteration transitions and hook fire counts
        if current_iter != self._last_iteration_processed:
            self._hooks_fired_in_iteration.clear()
            self._last_iteration_processed = current_iter
            self._rough_log_trigger_idx = 0
        else:
            self._rough_log_trigger_idx += 1

        event_key = (current_iter, hook_type)
        self._hooks_fired_in_iteration[event_key] = (
            self._hooks_fired_in_iteration.get(event_key, 0) + 1
        )

        # --- Mode 1: Rough CSV log ---
        if is_rough:
            self._collect_rough_log(current_iter, hook_type)

        # --- Mode 2: Detailed Excel report ---
        if is_detailed:
            self._collect_detailed_report(current_iter, hook_type, event_key)

    # ------------------------------------------------------------------
    # Data collection helpers (called from hook callback on Rank 0)
    # ------------------------------------------------------------------

    def _collect_rough_log(self, current_iter: int, hook_type: str) -> None:
        """Collect lightweight memory counters and enqueue for CSV writer."""
        micro_batch_idx = self._rough_log_trigger_idx // 6 + 1

        state_totals: Counter = Counter()
        snapshot = torch.cuda.memory_snapshot()
        real_used_mem_mb = get_real_gpu_memory_usage_mb()

        for segment in snapshot:
            for block in segment["blocks"]:
                state_totals[block["state"]] += block["size"] / (1024 ** 2)

        log_data = {
            "step": current_iter,
            "hook_type": hook_type,
            "trigger_num": micro_batch_idx,
            "point_name": f"step {current_iter}--batch {micro_batch_idx}--{hook_type}",
            "allocated_mem_gb": round(
                torch.cuda.memory_allocated() / (1024 ** 3), 3
            ),
            "reserved_mem_gb": round(
                torch.cuda.memory_reserved() / (1024 ** 3), 3
            ),
            "smi_used_mem_gb": round(real_used_mem_mb / 1024, 3),
        }
        for state, total_mb in state_totals.items():
            log_data[state] = round(total_mb / 1024, 3)

        self._rough_log_queue.put(log_data)

    def _collect_detailed_report(
        self, current_iter: int, hook_type: str, event_key: Tuple
    ) -> None:
        """Capture a full memory snapshot + GC tensor inventory and enqueue for Excel writer."""
        num_mb = self._num_microbatches
        fire_count = self._hooks_fired_in_iteration[event_key]

        # Determine which micro-batch this hook fire corresponds to and
        # whether to skip based on pipeline-parallel vs non-PP mode.
        if self._pp_size == 1:
            micro_batch_idx = self._filter_non_pp(
                current_iter, hook_type, fire_count, num_mb
            )
        else:
            micro_batch_idx = self._filter_pp(
                current_iter, hook_type, fire_count, num_mb
            )

        if micro_batch_idx is None:
            return  # This fire should be skipped

        # Rename hook_type for activation recomputation passes
        if self._pp_size == 1:
            if "Forward" in hook_type and fire_count in [2, num_mb, num_mb * 2]:
                hook_type = "Backward_Re" + hook_type
        else:
            if "Forward" in hook_type and fire_count == 2 * num_mb:
                hook_type = "Backward_Re" + hook_type

        # --- Capture GC tensor inventory ---
        gc_tensor_info: Dict = defaultdict(lambda: {"count": 0, "dtype": None})
        for obj in gc.get_objects():
            if isinstance(obj, torch.Tensor) and obj.is_cuda and obj.nelement() > 0:
                shape = obj.shape
                gc_tensor_info[shape]["count"] += 1
                if gc_tensor_info[shape]["dtype"] is None:
                    gc_tensor_info[shape]["dtype"] = obj.dtype

        gc_report_data = []
        for shape, info in gc_tensor_info.items():
            count = info["count"]
            element_size = 2  # fallback for float16
            try:
                element_size = torch.tensor([], dtype=info["dtype"]).element_size()
            except Exception:
                pass
            size_mb = shape.numel() * element_size / (1024 * 1024)
            gc_report_data.append(
                {
                    "Shape": str(shape),
                    "Count": count,
                    "Single Size (MB)": size_mb,
                    "Total Group Mem (MB)": count * size_mb,
                }
            )

        snapshot = torch.cuda.memory_snapshot()
        real_used_mem_mb = get_real_gpu_memory_usage_mb()

        self._detailed_data_queue.put(
            (
                current_iter,
                micro_batch_idx,
                hook_type,
                snapshot,
                gc_report_data,
                real_used_mem_mb,
                self._tensorboard_dir,
            )
        )

    # ------------------------------------------------------------------
    # Filtering logic: decide whether to record this particular hook fire
    # ------------------------------------------------------------------

    def _filter_non_pp(
        self,
        current_iter: int,
        hook_type: str,
        fire_count: int,
        num_mb: int,
    ) -> Optional[int]:
        """Return micro-batch index for non-pipeline-parallel mode, or None to skip."""
        first_step = self._detailed_report_steps[0]
        last_step = (
            self._detailed_report_steps[1]
            if len(self._detailed_report_steps) > 1
            else first_step
        )

        if current_iter == first_step:
            # Record the first micro-batch: fw (fire 1, 2) and bw (fire 1)
            if "Backward" in hook_type and fire_count > 1:
                return None
            if "Forward" in hook_type and fire_count not in [1, 2]:
                return None
            return 1

        if current_iter == last_step:
            # Record the last micro-batch
            if "Backward" in hook_type and fire_count != num_mb:
                return None
            if "Forward" in hook_type and fire_count not in [
                num_mb * 2 - 1,
                num_mb * 2,
            ]:
                return None
            return num_mb

        return 1  # fallback

    def _filter_pp(
        self,
        current_iter: int,
        hook_type: str,
        fire_count: int,
        num_mb: int,
    ) -> Optional[int]:
        """Return micro-batch index for pipeline-parallel mode, or None to skip."""
        if "Backward" in hook_type and fire_count not in [1, num_mb]:
            return None
        if "Forward" in hook_type and fire_count not in [1, num_mb * 2]:
            return None

        if "Backward" in hook_type:
            return fire_count
        if "Forward" in hook_type and fire_count == 1:
            return 1
        if "Forward" in hook_type and fire_count == 2 * num_mb:
            return num_mb
        return 1  # fallback

    # ------------------------------------------------------------------
    # Background writer: Detailed Excel reports
    # ------------------------------------------------------------------

    def _excel_writer_loop(self) -> None:
        """Consumer thread – writes detailed Excel reports from the queue."""
        while True:
            try:
                item = self._detailed_data_queue.get()
                if item is None:
                    print(
                        "[MemoryAnalyzer][Excel] Received exit signal. Shutting down.",
                        flush=True,
                    )
                    break

                (
                    iter_idx,
                    micro_batch_idx,
                    hook_type,
                    snapshot,
                    gc_report_data,
                    real_used_mem_mb,
                    tensorboard_dir,
                ) = item

                # Determine output directory
                if tensorboard_dir is None:
                    report_dir = os.path.join(os.getcwd(), "data", "memory_reports")
                else:
                    report_dir = os.path.join(tensorboard_dir, "memory_reports")
                os.makedirs(report_dir, exist_ok=True)

                file_name = f"iter_{iter_idx}_mb_{micro_batch_idx}_{hook_type}.xlsx"
                file_path = os.path.join(report_dir, file_name)

                print(
                    f"\n[MemoryAnalyzer][Excel] Processing report for "
                    f"micro_batch {micro_batch_idx} ({hook_type}) ...",
                    flush=True,
                )
                print(
                    f"[MemoryAnalyzer][Excel] Saving to: {file_path}", flush=True
                )

                # Aggregate snapshot data
                state_totals: Counter = Counter()
                active_block_counts: Counter = Counter()
                inactive_blocks_dist: Counter = Counter()

                for segment in snapshot:
                    for block in segment["blocks"]:
                        size_mb = block["size"] / (1024 * 1024)
                        state = block["state"]
                        state_totals[state] += size_mb
                        if state == "active_allocated":
                            active_block_counts[block["size"]] += 1
                        if state == "inactive":
                            if size_mb < 1:
                                inactive_blocks_dist["<1MB"] += 1
                            elif size_mb < 10:
                                inactive_blocks_dist["1-10MB"] += 1
                            elif size_mb < 100:
                                inactive_blocks_dist["10-100MB"] += 1
                            else:
                                inactive_blocks_dist[">100MB"] += 1

                state_totals["real_GPU_usage"] = real_used_mem_mb

                # Build DataFrames and write Excel
                if not _PANDAS_AVAILABLE:
                    print(
                        "[MemoryAnalyzer][Excel] pandas not available, skipping.",
                        flush=True,
                    )
                    continue

                df_summary = pd.DataFrame(
                    [
                        {"State": k, "Total Memory (MB)": v}
                        for k, v in state_totals.items()
                    ]
                )
                df_active = pd.DataFrame(
                    [
                        {
                            "Block Size (MB)": k / (1024 * 1024),
                            "Count": v,
                            "Total Group Mem (MB)": k * v / (1024 * 1024),
                        }
                        for k, v in active_block_counts.items()
                    ]
                )
                if not df_active.empty:
                    df_active = df_active.sort_values(
                        by="Total Group Mem (MB)", ascending=False
                    )
                df_gc = pd.DataFrame(gc_report_data)
                if not df_gc.empty:
                    df_gc = df_gc.sort_values(
                        by="Single Size (MB)", ascending=False
                    )
                df_inactive = pd.DataFrame(
                    [
                        {"Block Size Range": k, "Count of Blocks": v}
                        for k, v in sorted(inactive_blocks_dist.items())
                    ]
                )

                try:
                    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
                        df_summary.to_excel(
                            writer, sheet_name="1_Allocator_Summary", index=False
                        )
                        df_active.to_excel(
                            writer, sheet_name="2_Active_Blocks", index=False
                        )
                        df_gc.to_excel(
                            writer, sheet_name="3_Live_GC_Tensors", index=False
                        )
                        df_inactive.to_excel(
                            writer, sheet_name="4_Inactive_Blocks_Dist", index=False
                        )
                    print(
                        f"[MemoryAnalyzer][Excel] Successfully saved: {file_path}",
                        flush=True,
                    )
                except Exception as e:
                    print(
                        f"[MemoryAnalyzer][Excel] Write error: {e}", flush=True
                    )

            except Exception as e:
                print(
                    f"[MemoryAnalyzer][Excel] Unexpected error: {e}", flush=True
                )

    # ------------------------------------------------------------------
    # Background writer: CSV summary log
    # ------------------------------------------------------------------

    _CSV_FIELDNAMES = [
        "step",
        "hook_type",
        "trigger_num",
        "point_name",
        "allocated_mem_gb",
        "reserved_mem_gb",
        "active_allocated",
        "active_pending_free",
        "inactive",
        "smi_used_mem_gb",
    ]

    def _csv_writer_loop(self) -> None:
        """Consumer thread – appends summary rows to a CSV file."""
        if self._tensorboard_dir is None:
            report_dir = os.path.join(os.getcwd(), "memory_reports")
        else:
            report_dir = os.path.join(self._tensorboard_dir, "memory_reports")
        os.makedirs(report_dir, exist_ok=True)

        csv_file_path = os.path.join(report_dir, "memory_trace_log.csv")

        with open(csv_file_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=self._CSV_FIELDNAMES, restval=0.0
            )
            if f.tell() == 0:
                writer.writeheader()

            while True:
                try:
                    item = self._rough_log_queue.get()
                    if item is None:
                        print(
                            "[MemoryAnalyzer][CSV] Received exit signal. Shutting down.",
                            flush=True,
                        )
                        break
                    writer.writerow(item)
                    f.flush()
                except Exception as e:
                    print(
                        f"[MemoryAnalyzer][CSV] Unexpected error: {e}",
                        flush=True,
                    )

    # ------------------------------------------------------------------
    # Hook registration
    # ------------------------------------------------------------------

    def register_hooks(self, model) -> bool:
        """Register forward/backward hooks on the first and last decoder layers.

        Hooks are named ``Forward_L1_End`` / ``Backward_L1_End`` for the first
        layer and ``Forward_LN_End`` / ``Backward_LN_End`` for the last layer,
        where *N* is the actual layer count.

        Args:
            model: The wrapped model list (``model[0].module.module`` should
                expose a ``decoder.layers`` attribute).

        Returns:
            ``True`` if all four hooks were registered successfully.
        """
        try:
            final_model = model[0].module.module
            first_layer = final_model.decoder.layers[0]
            last_layer = final_model.decoder.layers[-1]
            num_layers = len(final_model.decoder.layers)

            fwd_first_name = "Forward_L1_End"
            fwd_last_name = f"Forward_L{num_layers}_End"
            bwd_last_name = f"Backward_L{num_layers}_End"
            bwd_first_name = "Backward_L1_End"

            self._hook_handles.extend(
                [
                    first_layer.register_forward_hook(
                        lambda m, i, o, _n=fwd_first_name: self._hook_callback(
                            _n, m, i, o
                        )
                    ),
                    last_layer.register_forward_hook(
                        lambda m, i, o, _n=fwd_last_name: self._hook_callback(
                            _n, m, i, o
                        )
                    ),
                    last_layer.register_full_backward_hook(
                        lambda m, gi, go, _n=bwd_last_name: self._hook_callback(
                            _n, m, gi, go
                        )
                    ),
                    first_layer.register_full_backward_hook(
                        lambda m, gi, go, _n=bwd_first_name: self._hook_callback(
                            _n, m, gi, go
                        )
                    ),
                ]
            )

            if torch.distributed.get_rank() == 0:
                print(
                    f"[MemoryAnalyzer] Successfully registered 4 hooks on "
                    f"layer 0 and layer {num_layers - 1} "
                    f"({num_layers} layers total).\n",
                    flush=True,
                )
            return True

        except Exception as e:
            if torch.distributed.get_rank() == 0:
                print(
                    f"[MemoryAnalyzer] Failed to register hooks: {e}",
                    flush=True,
                )
            return False

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self, timeout: int = 60) -> None:
        """Signal background threads to exit and wait, then remove hooks.

        Args:
            timeout: Maximum seconds to wait for each writer thread.
        """
        if torch.distributed.get_rank() != 0:
            return

        for name, q, thread in [
            ("Excel", self._detailed_data_queue, self._excel_writer_thread),
            ("CSV", self._rough_log_queue, self._csv_writer_thread),
        ]:
            if thread is not None and thread.is_alive():
                print(
                    f"\n[MemoryAnalyzer] Signaling {name} writer to exit ...",
                    flush=True,
                )
                q.put(None)
                thread.join(timeout=timeout)
                if thread.is_alive():
                    print(
                        f"[MemoryAnalyzer] Warning: {name} writer did not "
                        f"finish within {timeout}s.",
                        flush=True,
                    )
                else:
                    print(
                        f"[MemoryAnalyzer] {name} writer has finished.",
                        flush=True,
                    )

        # Remove hooks from model
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
