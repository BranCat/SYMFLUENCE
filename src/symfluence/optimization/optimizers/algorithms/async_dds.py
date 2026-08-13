#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

# -*- coding: utf-8 -*-

"""
Async DDS (Asynchronous Parallel Dynamically Dimensioned Search) Algorithm

An asynchronous parallel variant of DDS that maintains a pool of best solutions
and generates batches of trials by selecting from the pool. More efficient
for parallel execution than synchronous DDS.

CHECKPOINT/RESUME SUPPORT
-------------------------
This version writes a checkpoint of the optimizer's internal state after every
completed batch. If a run is interrupted (SLURM walltime, node failure, manual
kill), restarting the same experiment automatically resumes from the last
completed batch instead of starting over.

What is checkpointed: the solution pool, scores, evaluation counters, best
solution/score, the last completed batch number, and BOTH random number
generator states (Python `random` and NumPy `np.random`) so a resumed run is
statistically identical to an uninterrupted one.

Scope: this checkpoints the optimizer search state at batch granularity. SUMMA
simulations that were in progress when the job died are re-run as part of the
resumed batch (you lose at most one batch, not the whole run).
"""

import os
import pickle
import random
import tempfile
from typing import Any, Callable, Dict, Optional

import numpy as np

from .base_algorithm import OptimizationAlgorithm


# Checkpoint format version. Bump this if the checkpoint dict schema changes,
# so stale checkpoints from an incompatible version are rejected rather than
# silently mis-loaded.
_CHECKPOINT_VERSION = 1


class AsyncDDSAlgorithm(OptimizationAlgorithm):
    """Asynchronous Parallel DDS optimization algorithm."""

    @property
    def name(self) -> str:
        """Algorithm identifier for logging and result tracking."""
        return "AsyncDDS"

    # =========================================================================
    # Checkpoint helpers
    # =========================================================================

    def _save_checkpoint(self, checkpoint_path: str, state: Dict[str, Any]) -> None:
        """Atomically write the optimizer state to disk.

        The write goes to a temp file in the same directory, then os.replace()
        renames it over the real checkpoint. os.replace() is atomic on POSIX,
        so a job killed mid-write leaves the PREVIOUS good checkpoint intact —
        you never end up with a half-written, corrupt file.
        """
        try:
            state['_version'] = _CHECKPOINT_VERSION
            ckpt_dir = os.path.dirname(checkpoint_path) or '.'
            os.makedirs(ckpt_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=ckpt_dir, prefix='.asyncdds_state_', suffix='.tmp'
            )
            try:
                with os.fdopen(fd, 'wb') as fh:
                    pickle.dump(state, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, checkpoint_path)
            except BaseException:
                # Clean up the temp file on any failure, then re-raise.
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise
            self.logger.debug(
                f"Checkpoint written: batch {state.get('last_completed_batch')} "
                f"-> {checkpoint_path}"
            )
        except Exception as e:  # noqa: BLE001 - checkpointing must never crash the run
            self.logger.warning(f"Failed to write AsyncDDS checkpoint: {e}")

    def _load_checkpoint(self, checkpoint_path: str) -> Optional[Dict[str, Any]]:
        """Load and validate a checkpoint. Returns None if absent/invalid.

        A corrupt or version-mismatched checkpoint is treated as 'no checkpoint'
        (the run starts fresh) rather than crashing — a fresh start is always
        safe, a crash-on-load is not.
        """
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            return None
        try:
            with open(checkpoint_path, 'rb') as fh:
                state = pickle.load(fh)
        except Exception as e:  # noqa: BLE001 - bad checkpoint -> start fresh
            self.logger.warning(
                f"Could not read AsyncDDS checkpoint ({e}); starting fresh."
            )
            return None

        version = state.get('_version')
        if version != _CHECKPOINT_VERSION:
            self.logger.warning(
                f"AsyncDDS checkpoint version mismatch "
                f"(found {version}, expected {_CHECKPOINT_VERSION}); starting fresh."
            )
            return None

        required = {
            'solution_pool', 'pool_scores', 'total_evaluations',
            'stagnation_counter', 'best_score', 'best_solution',
            'last_completed_batch', 'py_random_state', 'np_random_state',
            'n_params',
        }
        missing = required - set(state.keys())
        if missing:
            self.logger.warning(
                f"AsyncDDS checkpoint missing keys {missing}; starting fresh."
            )
            return None
        return state

    def optimize(
        self,
        n_params: int,
        evaluate_solution: Callable[[np.ndarray, int], float],
        evaluate_population: Callable[[np.ndarray, int], np.ndarray],
        denormalize_params: Callable[[np.ndarray], Dict],
        record_iteration: Callable,
        update_best: Callable,
        log_progress: Callable,
        evaluate_population_objectives: Optional[Callable] = None,
        compute_gradient: Optional[Callable] = None,
        gradient_mode: str = 'auto',
        num_processes: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run Asynchronous DDS optimization.

        Args:
            n_params: Number of parameters
            evaluate_solution: Callback to evaluate a single solution
            evaluate_population: Callback to evaluate a population
            denormalize_params: Callback to denormalize parameters
            record_iteration: Callback to record iteration
            update_best: Callback to update best solution
            log_progress: Callback to log progress
            num_processes: Number of parallel processes
            **kwargs: Additional parameters. Recognized keys:
                initial_guess: optional normalized initial solution
                checkpoint_dir: directory for the resume checkpoint file
                resume: bool, whether to resume from an existing checkpoint
                    (default True)

        Returns:
            Optimization results dictionary
        """
        self.logger.debug(f"Starting Async DDS optimization with {n_params} parameters")

        # Async DDS parameters
        import sys

        # On macOS, spawn-based multiprocessing is brittle for very fast model runs.
        # Default to serial pool/batch to avoid deadlocks/hangs unless user overrides.
        default_pool = 1 if sys.platform == "darwin" else min(20, num_processes * 2)
        default_batch = 1 if sys.platform == "darwin" else num_processes

        dds_r = self._get_config_value(lambda: self.config.optimization.dds.r, default=0.2, dict_key='DDS_R')
        pool_size = self._get_config_value(lambda: self.config.optimization.dds.async_pool_size, default=default_pool, dict_key='ASYNC_DDS_POOL_SIZE')
        batch_size = self._get_config_value(lambda: self.config.optimization.dds.async_batch_size, default=default_batch, dict_key='ASYNC_DDS_BATCH_SIZE')
        max_stagnation = self._get_config_value(lambda: self.config.optimization.dds.max_stagnation_batches, default=10, dict_key='MAX_STAGNATION_BATCHES')

        # Calculate target evaluations
        total_target_evaluations = self.max_iterations * num_processes
        target_batches = max(1, total_target_evaluations // batch_size) if self.max_iterations > 0 else 0

        # ---------------------------------------------------------------
        # Checkpoint setup
        # ---------------------------------------------------------------
        checkpoint_dir = kwargs.get('checkpoint_dir')
        resume_enabled = kwargs.get('resume', True)
        checkpoint_path = None
        if checkpoint_dir:
            checkpoint_path = os.path.join(str(checkpoint_dir), 'asyncdds_state.pkl')
        else:
            self.logger.warning(
                "AsyncDDS: no checkpoint_dir provided; checkpoint/resume disabled "
                "for this run."
            )

        # Solution pool tracking
        solution_pool = []  # List of (solution, score, batch_num) tuples
        pool_scores = []
        total_evaluations = 0
        stagnation_counter = 0
        best_score = float('-inf')
        best_solution = None
        start_batch = 1  # first batch to run (1 unless resumed)

        self.logger.info("Async DDS configuration:")
        self.logger.info(f"  Pool size: {pool_size}")
        self.logger.info(f"  Batch size: {batch_size}")
        self.logger.info(f"  Target batches: {target_batches}")
        self.logger.info(f"  MPI processes: {num_processes}")

        # ---------------------------------------------------------------
        # Attempt resume from checkpoint
        # ---------------------------------------------------------------
        resumed = False
        if resume_enabled and checkpoint_path:
            checkpoint = self._load_checkpoint(checkpoint_path)
            if checkpoint is not None:
                if checkpoint['n_params'] != n_params:
                    # A different problem (param count changed) -> ignore checkpoint.
                    self.logger.warning(
                        f"AsyncDDS checkpoint has n_params={checkpoint['n_params']} "
                        f"but current run has n_params={n_params}; ignoring "
                        f"checkpoint and starting fresh."
                    )
                else:
                    solution_pool = checkpoint['solution_pool']
                    pool_scores = checkpoint['pool_scores']
                    total_evaluations = checkpoint['total_evaluations']
                    stagnation_counter = checkpoint['stagnation_counter']
                    best_score = checkpoint['best_score']
                    best_solution = checkpoint['best_solution']
                    last_completed_batch = checkpoint['last_completed_batch']
                    start_batch = last_completed_batch + 1
                    # Restore BOTH RNG states so perturbation/selection continue
                    # exactly as an uninterrupted run would have.
                    random.setstate(checkpoint['py_random_state'])
                    np.random.set_state(checkpoint['np_random_state'])
                    resumed = True
                    self.logger.info(
                        f"AsyncDDS RESUMING from checkpoint: last completed "
                        f"batch = {last_completed_batch}, resuming at batch "
                        f"{start_batch}/{target_batches}"
                    )
                    self.logger.info(
                        f"  Restored best score: {best_score:.4f} | "
                        f"pool size: {len(solution_pool)} | "
                        f"total evaluations: {total_evaluations}"
                    )

        # ---------------------------------------------------------------
        # Initialize solution pool (skipped entirely on resume)
        # ---------------------------------------------------------------
        if not resumed:
            self.logger.info(f"Evaluating initial pool ({pool_size} solutions)...")
            initial_population = np.random.uniform(0, 1, (pool_size, n_params))

            # Inject initial guess if provided
            initial_guess = kwargs.get('initial_guess')
            if initial_guess is not None:
                if isinstance(initial_guess, (list, np.ndarray)) and len(initial_guess) == n_params:
                    self.logger.info("Injecting initial guess into population")
                    initial_population[0] = np.array(initial_guess)
                else:
                    self.logger.warning(f"Initial guess provided but shape mismatch: expected {n_params}, got {len(initial_guess) if hasattr(initial_guess, '__len__') else 'unknown'}")

            initial_fitness = evaluate_population(initial_population, 0)

            # Log initial pool scores for debugging
            valid_initial = [s for s in initial_fitness if s is not None and s != self.penalty_score]
            if valid_initial:
                self.logger.info(
                    f"Initial pool scores: min={min(valid_initial):.4f}, max={max(valid_initial):.4f}"
                )
            else:
                self.logger.warning("Initial pool: No valid scores!")

            for i, (solution, score) in enumerate(zip(initial_population, initial_fitness)):
                if score is not None and score != self.penalty_score:
                    solution_pool.append((solution.copy(), score, 0))
                    pool_scores.append(score)
                    total_evaluations += 1

                    if score > best_score:
                        best_score = score
                        best_solution = solution.copy()

            # Sort pool by score (best first)
            if solution_pool:
                combined = list(zip(solution_pool, pool_scores))
                combined.sort(key=lambda x: x[1], reverse=True)
                solution_pool = [item[0] for item in combined]
                pool_scores = [item[1] for item in combined]

            if not solution_pool:
                self.logger.error("No valid solutions in initial pool - all evaluations failed")
                return {
                    'best_solution': None,
                    'best_score': self.penalty_score,
                    'best_params': {}
                }

            # Record initial best
            params_dict = denormalize_params(best_solution)
            record_iteration(0, best_score, params_dict)
            update_best(best_score, params_dict, 0)
            self.logger.info(f"Initial pool complete | Best score: {best_score:.4f}")
        else:
            # On resume the pool must be non-empty (it was non-empty when saved).
            if not solution_pool:
                self.logger.error(
                    "Resumed AsyncDDS checkpoint has an empty solution pool; "
                    "cannot continue."
                )
                return {
                    'best_solution': best_solution,
                    'best_score': best_score if best_solution is not None else self.penalty_score,
                    'best_params': denormalize_params(best_solution) if best_solution is not None else {},
                }

        # Main batch loop
        for batch_num in range(start_batch, target_batches + 1):
            # Check convergence
            if total_evaluations >= total_target_evaluations:
                self.logger.info(f"Reached target evaluations: {total_evaluations}")
                break
            if stagnation_counter >= max_stagnation:
                self.logger.info(f"Stopping due to stagnation ({stagnation_counter} batches)")
                break

            # Generate batch of trials from pool
            trials = []
            for i in range(batch_size):
                # Tournament selection from pool
                tournament_size = min(3, len(solution_pool))
                candidates = random.sample(range(len(solution_pool)), tournament_size)
                parent_idx = min(candidates, key=lambda idx: -pool_scores[idx])  # Best wins
                parent = solution_pool[parent_idx][0].copy()

                # DDS perturbation
                prob_select = max(
                    1.0 - np.log(total_evaluations + i + 1) / np.log(total_target_evaluations),
                    1.0 / n_params
                )

                trial = parent.copy()
                perturb_mask = np.random.random(n_params) < prob_select
                if not perturb_mask.any():
                    perturb_mask[np.random.randint(n_params)] = True

                for j in range(n_params):
                    if perturb_mask[j]:
                        perturbation = np.random.normal(0, dds_r)
                        trial[j] = parent[j] + perturbation

                        # Reflect at bounds
                        if trial[j] < 0:
                            trial[j] = -trial[j]
                        elif trial[j] > 1:
                            trial[j] = 2.0 - trial[j]
                        trial[j] = np.clip(trial[j], 0, 1)

                trials.append(trial)

            # Evaluate batch
            trial_population = np.array(trials)
            trial_fitness = evaluate_population(trial_population, batch_num)

            # Update pool with batch results
            improvements = 0
            for trial, score in zip(trials, trial_fitness):
                if score is None or score == self.penalty_score:
                    continue

                total_evaluations += 1

                # Check for improvement
                is_improvement = False
                if score > best_score:
                    best_score = score
                    best_solution = trial.copy()
                    stagnation_counter = 0
                    is_improvement = True
                elif len(solution_pool) < pool_size:
                    is_improvement = True
                elif pool_scores and score > min(pool_scores):
                    is_improvement = True

                if is_improvement:
                    improvements += 1

                # Add to pool
                solution_pool.append((trial.copy(), score, batch_num))
                pool_scores.append(score)

            # Trim pool to size
            if len(solution_pool) > pool_size:
                combined = list(zip(solution_pool, pool_scores))
                combined.sort(key=lambda x: x[1], reverse=True)
                solution_pool = [item[0] for item in combined[:pool_size]]
                pool_scores = [item[1] for item in combined[:pool_size]]

            if improvements == 0:
                stagnation_counter += 1
            else:
                stagnation_counter = 0

            # Record results
            params_dict = denormalize_params(best_solution)
            record_iteration(batch_num, best_score, params_dict)
            update_best(best_score, params_dict, batch_num)

            # ---------------------------------------------------------------
            # Checkpoint AFTER this batch is fully processed. If the job dies
            # during batch_num+1, restart resumes from exactly here.
            # ---------------------------------------------------------------
            if checkpoint_path:
                self._save_checkpoint(checkpoint_path, {
                    'solution_pool': solution_pool,
                    'pool_scores': pool_scores,
                    'total_evaluations': total_evaluations,
                    'stagnation_counter': stagnation_counter,
                    'best_score': best_score,
                    'best_solution': best_solution,
                    'last_completed_batch': batch_num,
                    'n_params': n_params,
                    'py_random_state': random.getstate(),
                    'np_random_state': np.random.get_state(),
                })

            # Log progress every 10 batches or at the end to reduce log spam
            if batch_num % 10 == 0 or batch_num >= self.max_iterations // batch_size:
                log_progress(self.name, batch_num, best_score, improvements, batch_size)

        self.logger.info("AsyncDDS completed")
        self.logger.info(f"Total evaluations: {total_evaluations}")
        self.logger.info(f"Final pool size: {len(solution_pool)}")

        # ---------------------------------------------------------------
        # Optimization finished normally: remove the checkpoint so the next
        # NEW run of this experiment does not accidentally resume a completed
        # one. (If you re-launch deliberately to extend, delete results first.)
        # ---------------------------------------------------------------
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                os.remove(checkpoint_path)
                self.logger.info(
                    f"AsyncDDS finished; removed checkpoint {checkpoint_path}"
                )
            except OSError as e:
                self.logger.warning(f"Could not remove AsyncDDS checkpoint: {e}")

        return {
            'best_solution': best_solution,
            'best_score': best_score,
            'best_params': denormalize_params(best_solution)
        }