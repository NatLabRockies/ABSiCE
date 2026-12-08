"""Run single and parallel ABSiCE simulations."""

import csv
import os
import shutil
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from ABM_CE_PV_Model import ABM_CE_PV
from absice.data.data_loader import DataLoader, LoadedData
from absice.schemas.data_paths_config import DataPathsConfig
from absice.schemas.simulation_config import SimulationConfig


def _csv_is_complete(path: Path, expected_rows: int | None = None) -> bool:
    """Return whether a CSV is nonempty, structurally valid, and fully readable."""
    try:
        with path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.reader(csv_file, strict=True)
            header = next(reader, None)
            if not header:
                return False

            row_count = 0
            for row in reader:
                if len(row) != len(header):
                    return False
                row_count += 1

        return row_count > 0 and (
            expected_rows is None or row_count == expected_rows
        )
    except (OSError, UnicodeDecodeError, csv.Error):
        return False


def _completion_marker_path(output_path: Path) -> Path:
    return output_path.with_suffix(".complete")


def _completion_in_progress_path(output_path: Path) -> Path:
    return output_path.with_suffix(".inprogress")


def _write_completion_marker(
    output_path: Path,
    consumer_output_path: Path,
) -> None:
    marker_path = _completion_marker_path(output_path)
    temporary_path = marker_path.with_name(
        f"{marker_path.name}.{os.getpid()}.tmp"
    )
    temporary_path.write_text(
        f"{output_path.stat().st_size},{consumer_output_path.stat().st_size}\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, marker_path)


def _run_outputs_are_complete(
    output_path: Path,
    expected_model_rows: int,
) -> bool:
    consumer_output_path = output_path.with_name(
        output_path.name.replace(
            "Results_model_run_",
            "Results_agents_consumers_run_",
        )
    )
    marker_path = _completion_marker_path(output_path)

    try:
        model_size = output_path.stat().st_size
        consumer_size = consumer_output_path.stat().st_size
    except OSError:
        return False

    if model_size == 0 or consumer_size == 0:
        return False

    if marker_path.exists():
        try:
            return marker_path.read_text(encoding="utf-8").strip() == (
                f"{model_size},{consumer_size}"
            )
        except OSError:
            return False

    if _completion_in_progress_path(output_path).exists():
        return False

    if not _csv_is_complete(output_path, expected_model_rows):
        return False
    if not _csv_is_complete(consumer_output_path):
        return False

    _write_completion_marker(output_path, consumer_output_path)
    return True


def run_single(
    config_path: Path,
    paths_yaml: Path | None,
    output_dir: Path,
    label: str,
    project_root: Path,
) -> Path:
    """
    Run one ABSiCE simulation and save its results to CSV.

    Results are written to:

    ``output_dir / label / Results_model_run_<seed>.csv``

    Parameters
    ----------
    config_path
        Path to the simulation configuration YAML file.
    paths_yaml
        Optional path to a data-paths YAML file. When omitted, default
        project-relative paths are used.
    output_dir
        Base directory where simulation results are written.
    label
        Name of the scenario-specific output subdirectory.
    project_root
        Root directory of the ABSiCE repository.

    Returns
    -------
    Path
        Path to the CSV file created by the simulation.
    """
    project_root = project_root.resolve()

    config_path = _resolve_runtime_path(
        path=config_path,
        project_root=project_root,
    )

    if paths_yaml is not None:
        paths_yaml = _resolve_runtime_path(
            path=paths_yaml,
            project_root=project_root,
        )

    output_dir = _resolve_runtime_path(
        path=output_dir,
        project_root=project_root,
    )

    config = SimulationConfig.from_yaml(config_path)

    paths = _resolve_paths(
        paths_yaml=paths_yaml,
        project_root=project_root,
    )

    data = DataLoader(paths).load_all(
        resolution=config.consumer.resolution,
        model_states=config.consumer.model_states,
        rtn=config.data_source.rtn,
        solar_cycle=config.data_source.solar_cycle,
        file_names=config.legacy_data.file_name.model_dump(by_alias=True),
    )

    run_id = (
        config.run.seed
        if config.run.seed is not None
        else 0
    )

    output_path = _make_output_path(
        output_dir=output_dir,
        label=label,
        run_id=run_id,
    )

    _execute_and_save(
        config=config,
        data=data,
        output_path=output_path,
    )

    print(
        f"Results written to {output_path}",
        flush=True,
    )

    return output_path


def generate_distances(
    config_path: Path,
    paths_yaml: Path | None,
    project_root: Path,
) -> None:
    """
    Generate distance-matrix CSVs for the mode(s) in the given config.

    This reproduces the distance computation formerly run inline inside
    ``ABM_CE_PV.__init__`` (behind a now-removed config flag), as a
    standalone step: no agents, network, PV_ICE, or cost setup, and no
    simulation is run. The written CSVs are the same files a normal run
    reads via ``DataLoader.load_all``.

    Parameters
    ----------
    config_path
        Path to the simulation configuration YAML file.
    paths_yaml
        Optional path to a data-paths YAML file. When omitted, default
        project-relative paths are used.
    project_root
        Root directory of the ABSiCE repository. Distance CSVs are written
        under ``project_root/RTN``, ``project_root/SolarCycle``, or
        ``project_root/TEMP`` depending on the config's rtn/solar_cycle
        flags.
    """
    from ABM_CE_PV_Model import (
        build_pca_data,
        filter_uspvdb_for_model,
        write_distance_files,
    )
    from utils import ConsumerAgentResolution

    project_root = project_root.resolve()

    config_path = _resolve_runtime_path(
        path=config_path,
        project_root=project_root,
    )

    if paths_yaml is not None:
        paths_yaml = _resolve_runtime_path(
            path=paths_yaml,
            project_root=project_root,
        )

    config = SimulationConfig.from_yaml(config_path)

    paths = _resolve_paths(
        paths_yaml=paths_yaml,
        project_root=project_root,
    )

    file_names = config.legacy_data.file_name.model_dump(by_alias=True)

    # Legacy generation code reads/writes several paths relative to the
    # current working directory; reset to project_root for safety, like
    # _worker does for batch replicates.
    os.chdir(project_root)

    try:
        inputs = DataLoader(paths).load_distance_generation_inputs(
            resolution=config.consumer.resolution,
            model_states=config.consumer.model_states,
            rtn=config.data_source.rtn,
            solar_cycle=config.data_source.solar_cycle,
            file_names=file_names,
        )

        uspvdb = None
        pca_data = None

        if config.consumer.resolution == ConsumerAgentResolution.SITE:
            if inputs.uspvdb is None:
                raise ValueError(
                    "USPVDB data is required for site-level resolution."
                )

            uspvdb = filter_uspvdb_for_model(
                inputs.uspvdb, inputs.pvice_waste_eol_df
            )

        if config.consumer.resolution == ConsumerAgentResolution.PCA:
            pca_data = build_pca_data(inputs.gis_centroids)

        write_distance_files(
            resolution=config.consumer.resolution,
            rtn=config.data_source.rtn,
            solar_cycle=config.data_source.solar_cycle,
            recycler_data=inputs.recycler_data,
            uspvdb=uspvdb,
            pca_data=pca_data,
            file_names=file_names,
            landfill_data_params=config.legacy_data.landfill_data_params.model_dump(),
            model_dir=project_root,
        )
    finally:
        os.chdir(project_root)


def run_batch(
    config_path: Path,
    paths_yaml: Path | None,
    n_runs: int,
    workers: int | None,
    output_dir: Path,
    label: str,
    project_root: Path,
) -> list[Path]:
    """
    Run independent ABSiCE replicates in parallel.

    Each replicate receives a unique seed based on its run ID. Every
    worker loads its own configuration and input data, runs the model,
    and writes a separate CSV file. Existing complete run outputs are skipped.

    Parameters
    ----------
    config_path
        Path to the simulation configuration YAML file.
    paths_yaml
        Optional path to a data-paths YAML file. When omitted, default
        project-relative paths are used.
    n_runs
        Number of independent simulation replicates.
    workers
        Number of parallel worker processes. When ``None``, Python uses
        the available CPU count.
    output_dir
        Base directory where batch results are written.
    label
        Name of the scenario-specific output subdirectory.
    project_root
        Root directory of the ABSiCE repository.

    Returns
    -------
    list[Path]
        Paths to all output CSV files, ordered by run ID.

    Raises
    ------
    ValueError
        If ``n_runs`` or ``workers`` is less than one.
    Exception
        Re-raises an exception if any worker process fails.
    """
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1.")

    if workers is not None and workers < 1:
        raise ValueError("workers must be at least 1.")

    project_root = project_root.resolve()

    config_path = _resolve_runtime_path(
        path=config_path,
        project_root=project_root,
    )

    if paths_yaml is not None:
        paths_yaml = _resolve_runtime_path(
            path=paths_yaml,
            project_root=project_root,
        )

    output_dir = _resolve_runtime_path(
        path=output_dir,
        project_root=project_root,
    )

    scenario_dir = output_dir / label
    scenario_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = SimulationConfig.from_yaml(config_path)
    expected_model_rows = config.run.last_step + 1
    output_paths: list[Path] = [
        scenario_dir / f"Results_model_run_{run_id}.csv"
        for run_id in range(n_runs)
    ]
    missing_run_ids: list[int] = []
    for run_id, output_path in enumerate(output_paths):
        if not _run_outputs_are_complete(output_path, expected_model_rows):
            missing_run_ids.append(run_id)

    completed_count = n_runs - len(missing_run_ids)
    if not missing_run_ids:
        print(
            f"All {n_runs} runs already complete; skipping scenario.",
            flush=True,
        )
        return output_paths

    if completed_count:
        print(
            f"Skipping {completed_count} completed run(s); "
            f"submitting {len(missing_run_ids)} incomplete run(s).",
            flush=True,
        )

    worker_count = workers or os.cpu_count() or 1
    start_time = time.perf_counter()

    print(
        f"Launching {len(missing_run_ids)} runs on {worker_count} workers...",
        flush=True,
    )

    futures_to_run_id: dict[Future[Path], int] = {}

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for run_id in missing_run_ids:
            future = pool.submit(
                _worker,
                run_id,
                config_path,
                paths_yaml,
                output_dir,
                label,
                project_root,
            )

            futures_to_run_id[future] = run_id

        for future in as_completed(futures_to_run_id):
            run_id = futures_to_run_id[future]

            try:
                result_path = future.result()
                output_paths[run_id] = result_path

                print(
                    f"Run {run_id} completed: {result_path}",
                    flush=True,
                )

            except Exception as error:
                print(
                    f"Run {run_id} FAILED: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                raise

    elapsed = time.perf_counter() - start_time

    print(
        f"All {n_runs} runs completed in {elapsed:.1f} seconds.",
        flush=True,
    )

    return output_paths


def write_default_config(output: Path) -> None:
    """
    Write a default simulation configuration YAML file.

    If ``config/default_simulation.yaml`` exists, it is copied so any
    existing comments and formatting are preserved. Otherwise, a new
    configuration is generated from the current ``SimulationConfig``
    defaults.

    Parameters
    ----------
    output
        Destination path for the new YAML configuration file.
    """
    output = Path(output)
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    project_root = Path(__file__).resolve().parent.parent
    default_yaml = (
        project_root
        / "config"
        / "default_simulation.yaml"
    )

    if default_yaml.exists():
        source = default_yaml.resolve()
        destination = output.resolve()

        if source == destination:
            return

        shutil.copyfile(
            source,
            destination,
        )
        return

    config = SimulationConfig()
    config.to_yaml(output)


def _worker(
    run_id: int,
    config_path: Path,
    paths_yaml: Path | None,
    output_dir: Path,
    label: str,
    project_root: Path,
) -> Path:
    """
    Execute one batch replicate in a worker process.

    The working directory is reset before and after every run because
    legacy model and PV_ICE code may change it. Worker processes are reused,
    so leaving the directory changed can break later replicates.

    Parameters
    ----------
    run_id
        Replicate number used as the simulation seed and output filename.
    config_path
        Absolute path to the simulation configuration YAML file.
    paths_yaml
        Optional absolute path to a data-paths YAML file.
    output_dir
        Absolute base results directory.
    label
        Scenario-specific output subdirectory.
    project_root
        Absolute root directory of the ABSiCE repository.

    Returns
    -------
    Path
        Path to the CSV file created by this worker.
    """
    project_root = project_root.resolve()

    # Each reused worker must begin from the repository root.
    os.chdir(project_root)

    try:
        config = SimulationConfig.from_yaml(config_path)

        run_config = config.run.model_copy(
            update={"seed": run_id},
        )

        config = config.model_copy(
            update={"run": run_config},
        )

        paths = _resolve_paths(
            paths_yaml=paths_yaml,
            project_root=project_root,
        )

        data = DataLoader(paths).load_all(
            resolution=config.consumer.resolution,
            model_states=config.consumer.model_states,
            rtn=config.data_source.rtn,
            solar_cycle=config.data_source.solar_cycle,
            file_names=config.legacy_data.file_name.model_dump(by_alias=True),
        )

        output_path = _make_output_path(
            output_dir=output_dir,
            label=label,
            run_id=run_id,
        )

        _execute_and_save(
            config=config,
            data=data,
            output_path=output_path,
        )

        return output_path

    finally:
        # PV_ICE or legacy model code may change the process directory.
        # Reset it so the next task assigned to this worker starts correctly.
        os.chdir(project_root)


def _resolve_runtime_path(
    path: Path,
    project_root: Path,
) -> Path:
    """
    Convert a command-line path into an absolute path.

    Relative paths are resolved from the repository root instead of the
    current working directory. This prevents model code that changes the
    working directory from breaking later file operations.

    Parameters
    ----------
    path
        Relative or absolute path.
    project_root
        Absolute repository root.

    Returns
    -------
    Path
        Absolute, resolved path.
    """
    path = Path(path)

    if not path.is_absolute():
        path = project_root / path

    return path.resolve()


def _resolve_paths(
    paths_yaml: Path | None,
    project_root: Path,
) -> DataPathsConfig:
    """
    Load a data-path configuration or construct the default paths.

    Parameters
    ----------
    paths_yaml
        Optional path to a data-paths YAML file.
    project_root
        Root directory used to resolve relative paths.

    Returns
    -------
    DataPathsConfig
        Validated paths for all external input data.
    """
    if paths_yaml is not None:
        return DataPathsConfig.from_yaml(
            path=paths_yaml,
            project_root=project_root,
        )

    return DataPathsConfig.make_default(project_root)


def _make_output_path(
    output_dir: Path,
    label: str,
    run_id: int,
) -> Path:
    """
    Create a scenario output directory and return its CSV path.

    Parameters
    ----------
    output_dir
        Base results directory.
    label
        Scenario-specific subdirectory name.
    run_id
        Number used in the output filename.

    Returns
    -------
    Path
        Output path in the form
        ``output_dir/label/Results_model_run_<run_id>.csv``.
    """
    destination = output_dir / label
    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    return destination / f"Results_model_run_{run_id}.csv"


def _execute_and_save(
    config: SimulationConfig,
    data: LoadedData,
    output_path: Path,
) -> None:
    """
    Instantiate the model, run all steps, and save model- and agent-level
    results.

    Two CSVs are written next to each other:

    - ``output_path`` (``Results_model_run_<id>.csv``): model-level reporters.
    - ``Results_agents_consumers_run_<id>.csv``: per-consumer agent reporters.

    Parameters
    ----------
    config
        Validated simulation configuration.
    data
        All datasets loaded by ``DataLoader``.
    output_path
        CSV destination for the model-level DataCollector output. The
        consumer agent CSV is derived from this path.
    """
    from ABM_CE_PV_ConsumerAgents import Consumers

    marker_path = _completion_marker_path(output_path)
    in_progress_path = _completion_in_progress_path(output_path)
    marker_path.unlink(missing_ok=True)
    in_progress_path.touch()
    consumer_output_path = output_path.parent / output_path.name.replace(
        "Results_model_run_", "Results_agents_consumers_run_"
    )

    model = ABM_CE_PV(
        config=config,
        data=data,
    )

    for _ in range(config.run.last_step):
        model.step()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: pd.DataFrame = (
        model.datacollector.get_model_vars_dataframe()
    )
    results.to_csv(output_path)

    # Agent-level (consumer) results. Filename mirrors the model output so both
    # share the same run id, e.g. Results_agents_consumers_run_0.csv.
    consumer_results: pd.DataFrame = (
        model.datacollector.get_agenttype_vars_dataframe(Consumers)
    )
    consumer_results.to_csv(consumer_output_path)
    _write_completion_marker(output_path, consumer_output_path)
    in_progress_path.unlink(missing_ok=True)