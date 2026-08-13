#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2024-2026 SYMFLUENCE Team <dev@symfluence.org>

# -*- coding: utf-8 -*-

"""
Model Execution for SUMMA Workers

This module contains functions for executing SUMMA and mizuRoute
models in worker processes.
"""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict

from symfluence.core.profiling import get_system_profiler

from .netcdf_utilities import fix_summa_time_precision


def _cleanup_stale_output_files(output_dir: Path, logger) -> None:
    """Remove stale output files from previous iterations to prevent metric calculation errors.

    This is critical for calibration: if routing fails, we don't want metrics to be
    calculated from old output files from previous iterations.

    Args:
        output_dir: Directory containing model output files
        logger: Logger instance
    """
    if not output_dir.exists():
        return

    # Patterns to clean up (SUMMA and mizuRoute output files)
    cleanup_patterns = [
        "*.nc",           # All NetCDF files (SUMMA timestep, day, mizuRoute output)
        "*_restart_*.nc", # Restart files
        "runinfo.txt",    # SUMMA run info
        "timing_stats",   # GPTL timing output; can be left as a stray dir by mizuRoute/GPTL, blocking the next run's file open
    ]

    files_removed = 0
    for pattern in cleanup_patterns:
        for file_path in output_dir.glob(pattern):
            # Never delete symlinks - they are persistent references (e.g. water-
            # management input files) placed once at setup, not ephemeral model
            # output. A symlink ending in .nc would otherwise match the *.nc
            # cleanup pattern and be deleted every iteration.
            if file_path.is_symlink():
                continue
            if file_path.is_dir():
                # GPTL (mizuRoute's timing library) can leave "timing_stats"
                # as a directory (sometimes containing a stray file of the
                # same name) instead of the plain file it expects to write
                # to; if left in place, the NEXT run's Fortran open() call
                # fails with "Cannot open file 'timing_stats': Is a
                # directory". Remove it (and any contents) here so mizuRoute
                # can recreate it as a file. All other cleanup patterns keep
                # the directory-skip behavior (never touch real output
                # subdirs).
                if file_path.name == "timing_stats":
                    try:
                        shutil.rmtree(file_path)
                        files_removed += 1
                    except OSError as e:
                        logger.warning(f"Could not remove stale timing_stats directory {file_path}: {e}")
                continue
            try:
                file_path.unlink()
                files_removed += 1
            except (FileNotFoundError, subprocess.CalledProcessError, OSError) as e:
                logger.warning(f"Could not remove stale file {file_path}: {e}")

    if files_removed > 0:
        logger.debug(f"Cleaned up {files_removed} stale output files from {output_dir}")


def _deduplicate_output_control(output_control_path: Path, logger):
    """Ensure outputControl.txt doesn't have duplicate variables for the same frequency"""
    if not output_control_path.exists():
        return

    try:
        with open(output_control_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        seen_vars = {} # (var_name, frequency) -> True
        new_lines = []
        changed = False

        for line in lines:
            trimmed = line.strip()
            # Skip comments, empty lines, and lines without frequency separator
            if not trimmed or trimmed.startswith('!') or '|' not in trimmed:
                new_lines.append(line)
                continue

            parts = [p.strip() for p in trimmed.split('|')]
            var_name = parts[0]
            freq = parts[1] if len(parts) > 1 else '1'

            key = (var_name, freq)
            if key in seen_vars:
                logger.warning(f"Removing duplicate output request: {var_name} | {freq}")
                changed = True
                continue

            seen_vars[key] = True
            new_lines.append(line)

        if changed:
            with open(output_control_path, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)
            logger.debug(f"Deduplicated {output_control_path.name}")

    except (FileNotFoundError, subprocess.CalledProcessError, OSError) as e:
        logger.warning(f"Failed to deduplicate output control: {e}")


def _run_summa_worker(summa_exe: Path, file_manager: Path, summa_dir: Path, logger, debug_info: Dict, summa_settings_dir: Path = None, timeout: int = 7200) -> bool:
    """SUMMA execution with iteration-aware logging.

    Log files include iteration number to prevent overwriting during calibration.
    This enables post-hoc debugging of failed runs when PARAMS_KEEP_TRIALS is enabled.

    Args:
        timeout: Maximum execution time in seconds (default: 7200 = 2 hours)
    """
    try:
        # Create log directory
        log_dir = summa_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        # Clean up stale output files from previous iterations
        # This prevents metrics being calculated from old files if current run fails
        _cleanup_stale_output_files(summa_dir, logger)

        # Include iteration in log filename to prevent overwriting
        iteration = debug_info.get('iteration', 0)
        individual_id = debug_info.get('individual_id', 0)
        log_file = log_dir / f"summa_worker_{os.getpid()}_iter{iteration:05d}_ind{individual_id:03d}.log"

        # Set environment for single-threaded execution
        env = os.environ.copy()
        env.update({
            'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
            'OPENBLAS_NUM_THREADS': '1'
        })

        # Convert paths to strings for subprocess
        summa_exe_str = str(summa_exe)
        file_manager_str = str(file_manager)

        # Verify executable permissions
        if not os.access(summa_exe, os.X_OK):
            error_msg = f"SUMMA executable is not executable: {summa_exe}"
            logger.error(error_msg)
            debug_info['errors'].append(error_msg)
            return False

        # Update file manager with correct output path and settings path
        try:
            with open(file_manager, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # Remove stale runinfo to avoid SUMMA Fortran write errors on reruns
            runinfo_path = summa_dir / "runinfo.txt"
            if runinfo_path.exists():
                try:
                    if os.name != 'nt':
                        runinfo_path.chmod(0o644)
                    runinfo_path.unlink()
                except (FileNotFoundError, subprocess.CalledProcessError, OSError) as e:
                    logger.warning(f"Could not remove existing runinfo.txt: {e}")

            updated_lines = []
            output_path_updated = False
            settings_path_updated = False

            # Ensure paths end with slash for SUMMA
            output_path_str = str(summa_dir)
            if not output_path_str.endswith(os.sep):
                output_path_str += os.sep

            # Prepare settings path if provided
            settings_path_str = None
            if summa_settings_dir is not None:
                settings_path_str = str(summa_settings_dir)
                if not settings_path_str.endswith(os.sep):
                    settings_path_str += os.sep

            for line in lines:
                if 'outputPath' in line and not line.strip().startswith('!'):
                    # Preserve comment if present
                    parts = line.split('!')
                    comment = '!' + parts[1] if len(parts) > 1 else ''

                    # Update path - SUMMA requires quoted strings
                    updated_lines.append(f"outputPath '{output_path_str}' {comment}\n")
                    output_path_updated = True
                elif 'settingsPath' in line and not line.strip().startswith('!') and settings_path_str is not None:
                    # Preserve comment if present
                    parts = line.split('!')
                    comment = '!' + parts[1] if len(parts) > 1 else ''

                    # Update settings path - SUMMA requires quoted strings
                    updated_lines.append(f"settingsPath '{settings_path_str}' {comment}\n")
                    settings_path_updated = True
                else:
                    updated_lines.append(line)

            if not output_path_updated:
                # If outputPath not found, append it (though uncommon for valid file manager)
                updated_lines.append(f"outputPath '{output_path_str}'\n")

            if settings_path_str is not None and not settings_path_updated:
                # If settingsPath not found, append it
                updated_lines.append(f"settingsPath '{settings_path_str}'\n")

            with open(file_manager, 'w', encoding='utf-8') as f:
                f.writelines(updated_lines)

            # Deduplicate outputControl.txt if it exists
            output_control_name = None
            for line in updated_lines:
                if 'outputControlFile' in line and not line.strip().startswith('!'):
                    output_control_name = line.split("'")[1] if "'" in line else line.split()[1]
                    break

            if output_control_name and summa_settings_dir:
                _deduplicate_output_control(summa_settings_dir / output_control_name, logger)

            logger.debug(f"Updated file manager output path to: {output_path_str}")
            if settings_path_str is not None:
                logger.debug(f"Updated file manager settings path to: {settings_path_str}")

        except (FileNotFoundError, subprocess.CalledProcessError, OSError) as e:
            logger.warning(f"Failed to update file manager paths: {e}")
            # Continue anyway, hoping it works or fails later

        # Build command as list to avoid shell=True security concerns
        cmd = [summa_exe_str, "-m", file_manager_str]
        cmd_str = " ".join(cmd)

        logger.info(f"Executing SUMMA command: {cmd_str}")
        logger.debug(f"Working directory: {summa_dir}")

        debug_info['commands_run'].append(f"SUMMA: {cmd_str}")

        # Run SUMMA with system-level I/O profiling
        system_profiler = get_system_profiler()

        with open(log_file, 'w', encoding='utf-8') as f:
            f.write("SUMMA Execution Log\n")
            f.write(f"Command: {cmd_str}\n")
            f.write(f"Working Directory: {summa_dir}\n")
            f.write(f"Environment: OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', 'unset')}\n")
            f.write("=" * 50 + "\n")
            f.flush()

            # Profile SUMMA execution
            with system_profiler.profile_subprocess(
                command=cmd,
                component='summa',
                iteration=debug_info.get('iteration'),
                cwd=summa_dir,
                env=env,
                track_files=True,
                output_dir=summa_dir
            ) as proc:
                proc.run(
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=timeout
                )

        # Check if output files were created
        timestep_files = list(summa_dir.glob("*timestep.nc"))
        if not timestep_files:
            # Look for any .nc files
            nc_files = list(summa_dir.glob("*.nc"))
            if not nc_files:
                dir_contents = list(summa_dir.glob("*"))
                error_msg = f"No SUMMA output files found in {summa_dir}. Contents: {[f.name for f in dir_contents]}"
                logger.error(error_msg)
                debug_info['errors'].append(error_msg)
                return False

        logger.info(f"SUMMA execution completed successfully. Output files: {len(timestep_files)} timestep files")
        debug_info['summa_output_files'] = [str(f) for f in timestep_files[:3]]  # First 3 files

        return True

    except subprocess.CalledProcessError as e:
        error_msg = f"SUMMA simulation failed with exit code {e.returncode}"
        logger.error(error_msg)
        debug_info['errors'].append(error_msg)
        return False

    except subprocess.TimeoutExpired:
        error_msg = f"SUMMA simulation timed out ({timeout}s)"
        logger.error(error_msg)
        debug_info['errors'].append(error_msg)
        return False

    except (FileNotFoundError, OSError) as e:
        error_msg = f"Error running SUMMA: {str(e)}"
        logger.error(error_msg)
        debug_info['errors'].append(error_msg)
        return False


def _run_mizuroute_worker(task_data: Dict, mizuroute_dir: Path, logger, debug_info: Dict, summa_dir: Path = None) -> bool:
    """Updated mizuRoute worker with fixed time precision handling"""
    try:
        # Clean up stale mizuRoute output files from previous iterations
        _cleanup_stale_output_files(mizuroute_dir, logger)

        # Verify SUMMA output exists first
        if summa_dir is None:
            summa_dir = Path(task_data['summa_dir'])

        # Prefer *_for_routing.nc (from lumped→distributed conversion) over *_timestep.nc
        routing_files = list(summa_dir.glob("*_for_routing.nc"))
        expected_files = list(summa_dir.glob("*timestep.nc"))

        if not routing_files and not expected_files:
            error_msg = f"No SUMMA output files found for mizuRoute input: {summa_dir}"
            logger.error(error_msg)
            debug_info['errors'].append(error_msg)
            return False

        # Fix time precision on the file mizuRoute will actually read
        time_fix_file = routing_files[0] if routing_files else expected_files[0]

        try:
            logger.info(f"Fixing time precision for mizuRoute compatibility: {time_fix_file.name}")
            fix_summa_time_precision(time_fix_file)
            logger.info("Time precision fixed successfully")
        except (FileNotFoundError, subprocess.CalledProcessError, OSError) as e:
            error_msg = f"Failed to fix SUMMA time precision: {str(e)}"
            logger.error(error_msg)
            debug_info['errors'].append(error_msg)
            return False

        logger.info(f"Found {len(expected_files)} SUMMA output files for mizuRoute")
        config = task_data['config']
        mizu_timeout = int(config.get('MIZUROUTE_TIMEOUT', 3600))

        # Get mizuRoute executable (canonical keys first, then deprecated aliases)
        mizu_path = config.get('MIZUROUTE_INSTALL_PATH',
                               config.get('INSTALL_PATH_MIZUROUTE', 'default'))
        if mizu_path == 'default':
            mizu_path = Path(config.get('SYMFLUENCE_DATA_DIR')) / 'installs' / 'mizuRoute' / 'route' / 'bin'
        else:
            mizu_path = Path(mizu_path)

        mizu_exe = mizu_path / config.get('MIZUROUTE_EXE',
                                          config.get('EXE_NAME_MIZUROUTE', 'mizuRoute.exe'))
        control_file = Path(task_data['mizuroute_settings_dir']) / 'mizuroute.control'

        # Verify files exist
        if not mizu_exe.exists():
            error_msg = f"mizuRoute executable not found: {mizu_exe}"
            logger.error(error_msg)
            debug_info['errors'].append(error_msg)
            return False

        if not control_file.exists():
            error_msg = f"mizuRoute control file not found: {control_file}"
            logger.error(error_msg)
            debug_info['errors'].append(error_msg)
            return False

        debug_info['files_checked'].extend([
            f"mizuRoute exe: {mizu_exe}",
            f"mizuRoute control: {control_file}"
        ])

        # Clean up stale GPTL timing_stats from the settings directory.
        # mizuRoute runs with cwd=control_file.parent (the SETTINGS dir, NOT
        # mizuroute_dir/the output dir cleaned above), so GPTL writes/creates
        # "timing_stats" there. If a previous run left it as a directory
        # (sometimes containing a stray file of the same name) instead of a
        # plain file, this run's Fortran open() call fails with "Cannot
        # open file 'timing_stats': Is a directory".
        stale_timing_stats = control_file.parent / "timing_stats"
        if stale_timing_stats.is_dir():
            try:
                shutil.rmtree(stale_timing_stats)
                logger.debug(f"Removed stale timing_stats directory: {stale_timing_stats}")
            except OSError as e:
                logger.warning(f"Could not remove stale timing_stats directory {stale_timing_stats}: {e}")
        elif stale_timing_stats.is_file():
            try:
                stale_timing_stats.unlink()
                logger.debug(f"Removed stale timing_stats file: {stale_timing_stats}")
            except OSError as e:
                logger.warning(f"Could not remove stale timing_stats file {stale_timing_stats}: {e}")

        # Create log directory with iteration-aware naming
        log_dir = mizuroute_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        iteration = debug_info.get('iteration', 0)
        individual_id = debug_info.get('individual_id', 0)
        log_file = log_dir / f"mizuroute_worker_{os.getpid()}_iter{iteration:05d}_ind{individual_id:03d}.log"

        # Give this mizuRoute invocation its own OMPI session directory and
        # a fully clean MPI environment. mizuRoute is an MPI-linked binary,
        # but the parent Python process is ITSELF an MPI rank (spawned by
        # the persistent worker pool's `mpirun -n N`). Any OMPI/PMI/PMIx/
        # ORTE identity or rendezvous variables leaked from the parent job
        # cause mizuRoute's own MPI_Init to either try to attach to the
        # PARENT's orte universe ("No permission (-17)") or crash with
        # "MPI_Init on a NULL communicator" when only partially stripped.
        # We strip EVERYTHING that looks MPI/PMI/ORTE-related (broad match,
        # not just a hand-picked prefix list) so mizuRoute always starts a
        # fully independent singleton MPI runtime.
        env = os.environ.copy()

        mpi_related_keys = [
            k for k in env
            if any(tag in k.upper() for tag in ('OMPI', 'PMI', 'MPI', 'ORTE'))
        ]

        # TEMP DIAGNOSTIC — remove after confirming
        if individual_id == 0 and iteration == 0:
            leaked = {k: env[k] for k in mpi_related_keys}
            logger.info(f"[DIAG] ALL MPI/PMI/ORTE-related env vars before strip: {leaked}")

        for key in mpi_related_keys:
            del env[key]

        # Now re-establish ONLY the one variable we actually want mizuRoute
        # to use: a unique per-process/iteration/individual OMPI tmpdir, so
        # concurrent singleton launches on the same node don't collide on
        # the default hostname-based session directory. We read the base
        # from the ORIGINAL (unstripped) environment since we just removed
        # it from `env` above.
        ompi_base = os.environ.get('OMPI_MCA_orte_tmpdir_base')
        if ompi_base:
            unique_ompi_dir = Path(ompi_base) / f"mizuroute_pid{os.getpid()}_iter{iteration}_ind{individual_id}"
            unique_ompi_dir.mkdir(parents=True, exist_ok=True)
            env['OMPI_MCA_orte_tmpdir_base'] = str(unique_ompi_dir)

        # Build command as list to avoid shell=True security concerns
        cmd = [str(mizu_exe), str(control_file)]
        cmd_str = " ".join(cmd)

        logger.info(f"Executing mizuRoute command: {cmd_str}")
        debug_info['commands_run'].append(f"mizuRoute: {cmd_str}")
        debug_info['mizuroute_log'] = str(log_file)

        # Run mizuRoute with system-level I/O profiling
        system_profiler = get_system_profiler()

        with open(log_file, 'w', encoding='utf-8') as f:
            f.write("mizuRoute Execution Log\n")
            f.write(f"Command: {cmd_str}\n")
            f.write(f"Working Directory: {control_file.parent}\n")
            f.write("=" * 50 + "\n")
            f.flush()

            # Profile mizuRoute execution
            with system_profiler.profile_subprocess(
                command=cmd,
                component='mizuroute',
                env=env,
                iteration=debug_info.get('iteration'),
                cwd=control_file.parent,
                track_files=True,
                output_dir=mizuroute_dir
            ) as proc:
                proc.run(
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=mizu_timeout
                )

        # Check for output files
        nc_files = list(mizuroute_dir.glob("*.nc"))
        if not nc_files:
            error_msg = f"No mizuRoute output files found in {mizuroute_dir}"
            logger.error(error_msg)
            debug_info['errors'].append(error_msg)
            return False

        logger.info(f"mizuRoute execution completed successfully. Output files: {len(nc_files)}")
        debug_info['mizuroute_output_files'] = [str(f) for f in nc_files[:3]]

        return True

    except subprocess.TimeoutExpired:
        error_msg = f"mizuRoute simulation timed out ({mizu_timeout}s)"
        logger.error(error_msg)
        debug_info['errors'].append(error_msg)
        return False

    except (FileNotFoundError, subprocess.CalledProcessError, OSError) as e:
        error_msg = f"mizuRoute execution failed: {str(e)}"
        logger.error(error_msg)
        debug_info['errors'].append(error_msg)
        return False


def _needs_mizuroute_routing_worker(config: Dict) -> bool:
    """Check if mizuRoute routing is needed"""
    domain_method = config.get('DOMAIN_DEFINITION_METHOD', 'lumped')
    routing_delineation = config.get('ROUTING_DELINEATION', 'lumped')

    if domain_method not in ['point', 'lumped']:
        return True

    if domain_method == 'lumped' and routing_delineation == 'river_network':
        return True

    return False