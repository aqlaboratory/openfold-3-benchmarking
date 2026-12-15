# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import json
import logging
import os
import random
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from operator import itemgetter
from pathlib import Path
from typing import Any, Literal

import click
import yaml
from pydantic import BaseModel
from tqdm import tqdm

# Runs `ost compare-structures` without its rounding of scores to 3 decimals.
COMPARE_STRUCTURES_UNROUNDED = Path(__file__).resolve().parent / "ost_compare_structures_unrounded.py"


def _sleep_random(max_delay=0.5):
    """Sleep for a random amount of time up to max_delay seconds."""
    delay = random.uniform(0, max_delay)
    time.sleep(delay)


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Loads a yaml file as a dictionary."""
    if not isinstance(path, Path):
        path = Path(path)
    with path.open() as f:
        yaml_dict = yaml.safe_load(f)
    return yaml_dict


class OstRunnerSettings(BaseModel):
    mode: Literal["protein_ligand", "protein_protein"]
    n_processes: int = 1
    log_dir: Path | None = None
    ost_binary: str = "ost"
    use_bioassembly: bool = False
    # Newer OST versions reject mmCIF files without SEQRES (e.g. OF3 model
    # outputs) unless run in fault-tolerant mode.
    fault_tolerant: bool = False
    # Also compute superposition-based scores (RMSD, GDT-TS, GDT-HA) in
    # protein_protein mode.
    rigid_scores: bool = False


class OstPLRunnerSettings(OstRunnerSettings):
    """Protein-ligand OST pipeline settings."""

    lddt_pli: bool = True
    rmsd: bool = True
    use_amc: bool = True
    # Flag that adds model contacts to LDDT-PLI. OST 2.8 uses --lddt-pli-amc;
    # newer versions call it --lddt-pli-add-mdl-contacts.
    amc_flag: str = "--lddt-pli-amc"


class OstRunnerInput(BaseModel):
    pred_paths: list[Path]
    ref_paths: list[Path]
    output_paths: list[Path]

    def zip(self):
        return zip(self.pred_paths, self.ref_paths, self.output_paths)


class OstRunner:
    """
    Class for running OST on Openfold3 outputs.
    """

    def __init__(self, settings: OstRunnerSettings) -> None:
        self.settings = settings

        # only include function parameters
        func_params = set(
            inspect.signature(
                OST_PIPELINE_REGISTRY[self.settings.mode]
            ).parameters.keys()
        )
        ost_kwargs = {
            k: v for k, v in self.settings.model_dump().items() if k in func_params
        }
        ost_pipeline = partial(OST_PIPELINE_REGISTRY[self.settings.mode], **ost_kwargs)

        self.ost_pipeline = ost_pipeline

    def __call__(self, ost_input: OstRunnerInput) -> tuple[list[str], list[str]]:
        successful = []
        failed = []

        # Use ProcessPoolExecutor instead of multiprocessing.Pool
        with ProcessPoolExecutor(
            max_workers=self.settings.n_processes,
            initializer=self.worker_init if self.settings.log_dir else None,
            initargs=(self.settings.log_dir,) if self.settings.log_dir else (),
        ) as executor:
            # Submit all tasks
            futures = {
                executor.submit(self.ost_pipeline, task): task
                for task in ost_input.zip()
            }

            # Process completed tasks with progress bar
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Running OST"
            ):
                try:
                    id, success = future.result()
                    if success:
                        successful.append(id)
                    else:
                        failed.append(id)
                except Exception as e:
                    task = futures[future]
                    pred_path = task[0]
                    failed.append(pred_path.stem)
                    logger = logging.getLogger(f"ost_logger_{os.getpid()}")
                    if logger.hasHandlers():
                        logger.error(f"Task failed with exception: {e}")

        return successful, failed

    @staticmethod
    def worker_init(
        log_directory: Path, is_main: bool = False
    ) -> logging.Logger | None:
        """Initialize logging for worker processes."""
        worker_logger = logging.getLogger(f"ost_logger_{os.getpid()}")
        worker_logger.setLevel(logging.INFO)
        if is_main:
            hname = f"main_{os.getpid()}.log"
        else:
            hname = f"{os.getpid()}.log"
        handler = logging.FileHandler(log_directory / hname)
        handler.setLevel(logging.INFO)
        formatter = logging.Formatter("%(message)s")
        handler.setFormatter(formatter)
        if not worker_logger.hasHandlers():
            worker_logger.addHandler(handler)
        worker_logger.propagate = False
        return worker_logger if is_main else None

    @staticmethod
    def prepare_input_paths(
        pred_dir: Path,
        ref_dir: Path,
        output_dir: Path,
        ref_ext: str = ".cif",
        skip_existing: bool = False,
        main_logger: logging.Logger | None = None,
    ) -> tuple[list[Path], list[Path], list[Path]]:
        """Prepare input paths for OST processing."""
        pred_paths = []
        ref_paths = []
        output_paths = []
        for query_dir in sorted(pred_dir.iterdir()):
            if not query_dir.is_dir():  # Skip files
                continue
            query = query_dir.name
            for seed_dir in sorted(query_dir.iterdir()):
                pred_paths_i = sorted(seed_dir.rglob("*.cif"))
                for pred_path in pred_paths_i:
                    try:
                        ## hacky way to account fot boltz outpus
                        if "boltz" in str(pred_path):
                            seed = pred_path.parts[-5]
                            sample = pred_path.stem.split("_")[-1]
                        else:
                            seed, sample = itemgetter(-4, -2)(pred_path.stem.split("_"))
                    except IndexError:
                        msg = (
                            f"WARNING: Cannot parse seed and sample from "
                            f"filename: {pred_path.stem}"
                        )
                        main_logger.warning(msg) if main_logger else print(msg)
                        continue
                    ref_path = get_referenece_path_from_query(
                        query,
                        ref_dir,
                        pred_path,
                        seed,
                        sample,
                        output_dir,
                        ref_ext,
                        skip_existing=skip_existing,
                    )
                    if not ref_path:
                        msg = f"WARNING: No reference found for query: {query}"
                        main_logger.warning(msg) if main_logger else print(msg)
                        continue
                    pred_path, ref_path, output_path = ref_path

                    pred_paths.extend(pred_path)
                    ref_paths.extend(ref_path)
                    output_paths.extend(output_path)

        return pred_paths, ref_paths, output_paths


def get_referenece_path_from_query(
    query, ref_dir, pred_path, seed, sample, output_dir, ref_ext, skip_existing=False
) -> tuple[list, list, list] | None:
    # case 1 - reference file is named as query.ext
    ## both rnp and casp fall into this case
    ref_path = ref_dir / f"{query}.{ref_ext}"
    if not ref_path.exists():
        ## easy case 1.2 - query is upper case but ref file is lower case
        ref_path = ref_dir / f"{query.lower()}.{ref_ext}"

    if not ref_path.exists():
        ## case 2: search for any matching cif file in ref_dir
        query_orig = query
        for query in [query_orig.lower(), query_orig.upper()]:
            matching_files = list(ref_dir.glob(f"{query}*.{ref_ext}"))
            if matching_files:
                pred_paths = [pred_path] * len(matching_files)
                ref_paths = matching_files
                ## use original query name so its easier
                ## to map to confidence json later
                output_paths = [
                    f"{output_dir}/{query_orig}_seed_"
                    f"{seed}_sample_{sample}_reference_{ref_struc}.json"
                    for ref_struc in [f.stem for f in matching_files]
                ]
                return pred_paths, ref_paths, output_paths
        return None
    else:
        output_path = f"{output_dir}/{query}_seed_{seed}_sample_{sample}.json"
        if Path(output_path).exists() and skip_existing:
            return [], [], []
        return [pred_path], [ref_path], [output_path]


def ost_compare_protein_protein_complex(
    input_paths: list[Path, Path, Path],
    use_bioassembly: bool = False,
    ost_binary: str = "ost",
    fault_tolerant: bool = False,
    rigid_scores: bool = False,
):
    _sleep_random()
    pred_path, ref_path, output_path = input_paths

    logger = logging.getLogger(f"ost_logger_{os.getpid()}")

    def log_message(message: str) -> None:
        """Log message using worker logger if available, otherwise print."""
        if logger.hasHandlers():
            logger.info(message)

    # Construct OST command
    cmd = [
        ost_binary,
        str(COMPARE_STRUCTURES_UNROUNDED),
        "-m",
        str(pred_path),
        "-r",
        str(ref_path),
        "-mf",
        "cif",
        "--lddt",
        "--ilddt",
        "--dockq",
        "--tm-score",
        "-o",
        str(output_path),
    ]

    if use_bioassembly:
        cmd.extend(["-rb", "1"])
    if fault_tolerant:
        cmd.append("--fault-tolerant")
    if rigid_scores:
        cmd.append("--rigid-scores")
    try:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        # Use Popen with explicit resource limits
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,  # Close unnecessary file descriptors
            start_new_session=True,  # Prevent signal propagation issues
        )
        stdout, stderr = process.communicate(timeout=300)  # 5 minute timeout

        if process.returncode == 0:
            log_message(f"SUCCESS: {output_path}")
            success = True
        else:
            log_message(f"FAILED: {cmd}\nError: {stderr}")
            success = False

    except FileNotFoundError as _:
        log_message(
            "ERROR: 'ost' command not found. "
            "Please install OpenStructure (OST) to use this function."
        )
        success = False
    except subprocess.TimeoutExpired:
        process.kill()
        log_message(f"TIMEOUT: {cmd}")
        success = False
    except Exception as e:
        log_message(f"ERROR: {cmd}\nException: {str(e)}")
        success = False

    return pred_path.stem, success


def ost_compare_protein_ligand_complex(
    input_paths: list[Path, Path, Path],
    lddt_pli: bool = True,
    rmsd: bool = True,
    use_amc: bool = True,
    use_bioassembly: bool = False,
    ost_binary: str = "ost",
    fault_tolerant: bool = False,
    amc_flag: str = "--lddt-pli-amc",
) -> tuple[str, bool]:
    # Unpack input paths
    _sleep_random()
    pred_path, ref_path, output_path = input_paths

    logger = logging.getLogger(f"ost_logger_{os.getpid()}")

    def log_message(message: str) -> None:
        """Log message using worker logger if available, otherwise print."""
        if logger.hasHandlers():
            logger.info(message)

    # Construct OST command
    cmd = [
        ost_binary,
        "compare-ligand-structures",
        "-m",
        str(pred_path),
        "-r",
        str(ref_path),
        "-mf",
        "cif",
        "-o",
        str(output_path),
    ]
    if lddt_pli:
        cmd.append("--lddt-pli")
        if use_amc:
            cmd.append(amc_flag)
    if use_bioassembly:
        cmd.extend(["-rb", "1"])
    if rmsd:
        cmd.append("--rmsd")
    if fault_tolerant:
        cmd.append("--fault-tolerant")

    # Run with Popen instead of subprocess.run for better resource control
    try:
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,  # Close unnecessary file descriptors
            start_new_session=True,  # Prevent signal propagation issues
        )
        stdout, stderr = process.communicate(timeout=300)  # 5 minute timeout

        if process.returncode == 0:
            log_message(f"SUCCESS: {output_path}")
            success = True
        else:
            log_message(f"FAILED: {cmd}\nError: {stderr}")
            success = False

    except FileNotFoundError as _:
        log_message(
            "ERROR: 'ost' command not found. "
            "Please install OpenStructure (OST) to use this function."
        )
        success = False
    except subprocess.TimeoutExpired:
        process.kill()
        log_message(f"TIMEOUT: {cmd}")
        success = False
    except Exception as e:
        log_message(f"ERROR: {cmd}\nException: {str(e)}")
        success = False

    return pred_path.stem, success


OST_SETTINGS_REGISTRY = {
    "protein_ligand": OstPLRunnerSettings,
    "protein_protein": OstRunnerSettings,
}
OST_PIPELINE_REGISTRY = {
    "protein_ligand": ost_compare_protein_ligand_complex,
    "protein_protein": ost_compare_protein_protein_complex,
}


@click.command()
@click.option(
    "--pred-dir",
    required=True,
    help=("Path to a dir of OF3 outputs."),
    type=click.Path(
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.option(
    "--ref-dir",
    required=True,
    help=(
        "Path to a flat dir of reference cif files."
        " Filenames should match query names in pred-dir."
    ),
    type=click.Path(
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.option(
    "--output-dir",
    required=True,
    help=("Dir where the OST output jsons are saved."),
    type=click.Path(
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.option(
    "--runner-yml",
    required=True,
    help=("Runner.yml file to be parsed into settings for the OST runner."),
    type=click.Path(
        file_okay=True,
        dir_okay=False,
        path_type=Path,
    ),
)
@click.option(
    "--log-dir",
    required=False,
    default=None,
    help=(
        "Dir where the OST logs are saved."
        " If not set, messages are printed to the terminal."
    ),
    type=click.Path(
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
def main(
    pred_dir: Path,
    ref_dir: Path,
    output_dir: Path,
    runner_yml: Path,
    log_dir: Path | None = None,
) -> None:
    """Run OST on Openfold3 outputs."""

    runner_args = load_yaml(runner_yml)
    # Check if OST is available
    if "ost_binary" in runner_args:
        if not shutil.which(runner_args["ost_binary"]):
            raise RuntimeError(
                f"ERROR: Failed to detect ost binary"
                f"{runner_args['ost_binary']}. "
                "Please install OpenStructure (OST) or load the module."
            )
    elif shutil.which("ost") is None:
        raise RuntimeError(
            "ERROR: 'ost' command not found in PATH. "
            "Please install OpenStructure (OST) or load the module."
        )

    if runner_args.get("log_dir"):
        raise ValueError(
            "log_dir should be set via the --log-dir command line argument, "
            "not in the runner_yml."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    main_logger = (
        OstRunner.worker_init(log_directory=log_dir, is_main=True) if log_dir else None
    )

    # Convert any Path objects to strings for JSON serialization
    serializable_args = {
        k: str(v) if isinstance(v, Path) else v for k, v in runner_args.items()
    }
    args_msg = f"Loaded runner args:\n{json.dumps(serializable_args, indent=4)}"
    main_logger.info(args_msg) if main_logger else print(args_msg)

    pred_paths, ref_paths, output_paths = OstRunner.prepare_input_paths(
        pred_dir=pred_dir,
        ref_dir=ref_dir,
        output_dir=output_dir,
        ref_ext=runner_args["ref_ext"],
        skip_existing=runner_args["skip_existing"],
        main_logger=main_logger,
    )

    # Set up runner and run OST
    ost_runner_settings = OST_SETTINGS_REGISTRY[runner_args["mode"]](
        log_dir=log_dir,
        **runner_args,
    )

    ost_runner = OstRunner(settings=ost_runner_settings)

    if not pred_paths:
        msg = "WARNING: No valid prediction files found to process"
        main_logger.warning(msg) if main_logger else print(msg)
        return

    ost_input = OstRunnerInput(
        pred_paths=pred_paths,
        ref_paths=ref_paths,
        output_paths=output_paths,
    )
    successful, failed = ost_runner(ost_input=ost_input)

    msg = (
        f"Done. Successful: {len(successful)}, Failed: {len(failed)}\n"
        "Failed entries:\n" + "\n".join(failed) + "\n"
    )
    main_logger.info(msg) if main_logger else print(msg)


if __name__ == "__main__":
    main()
