#!/usr/bin/env python
#SBATCH -J CLASS2_SURFACE
#SBATCH -A cmems
#SBATCH -p normal256
#SBATCH -N 12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=1
#SBATCH --time=4:30:00
#SBATCH -e CLASS2_SURFACE_%j.e
#SBATCH -o CLASS2_SURFACE_%j.o

"""Submit hourly surface Class2 generation, or the legacy MPI workflow."""
import argparse
import logging
import sys
import os
from pathlib import Path
import subprocess

logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("CLASS2_LAUNCHER")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="202611")
    parser.add_argument("--system", choices=["GLO12V4", "GLO12V5"],
                        default="GLO12V4")
    parser.add_argument("--variables", nargs="+", choices=["SST", "SSS", "U", "V"],
                        default=["SST", "SSS", "U", "V"])
    parser.add_argument("--workdir", default=os.environ.get("SLURM_SUBMIT_DIR", str(Path(__file__).resolve().parent)))
    parser.add_argument("--python-bin", default="/home/ext/mr/smer/regnierc/anaconda3/envs/env_py38_bis/bin/python")
    parser.add_argument("--output", default=None)
    parser.add_argument("--obs-path")
    parser.add_argument("--max-depth", type=float, default=6.)
    parser.add_argument("--max-distance-km", type=float, default=15.)
    parser.add_argument("--tolerance-minutes", type=float, default=30.)
    parser.add_argument("--geographic-currents", action="store_true")
    parser.add_argument("--derived-currents", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--legacy-ranks", type=int, default=144)
    parser.add_argument("--time-step", choices=["hourly", "daily"], default="hourly")
    parser.add_argument("--old-obs", choices=["new", "old"], default="new")
    args = parser.parse_args()
    workdir = Path(args.workdir).resolve()
    executable = workdir / ("exe_colloc_mooring_multi.py" if args.legacy else "exe_colloc_surface.py")
    if not executable.is_file():
        parser.error(f"Executable not found: {executable}; specify --workdir")
    os.chdir(workdir)
    logger.info("Working directory: %s", workdir)
    env = os.environ.copy()
    env["HDF5_USE_FILE_LOCKING"] = "FALSE"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    if args.legacy:
        allocated = int(env.get("SLURM_NTASKS", args.legacy_ranks))
        if allocated < args.legacy_ranks:
            parser.error("Legacy mode requires --ntasks >= --legacy-ranks in sbatch")
        cmd = [str(Path(args.python_bin).with_name("mpirun")), "-np",
               str(args.legacy_ranks), args.python_bin,
               str(executable), args.system, args.month,
               args.time_step, args.old_obs]
    else:
        if args.time_step != "hourly" or args.old_obs != "new":
            parser.error("Surface mode supports hourly monthly observations only")
        if any(v in ("U", "V") for v in args.variables) and not args.geographic_currents:
            parser.error("Confirm geographic uos/vos orientation with --geographic-currents, or select SST SSS")
        output = args.output or "/scratch/work/regnierc/CLASS2/SURFACE/"
        nb_process = int(env.get("SLURM_NTASKS", "1"))
        if nb_process < 1:
            parser.error("Invalid SLURM task count")
        logger.info("Surface MPI processes: %s", nb_process)
        cmd = [str(Path(args.python_bin).with_name("mpirun")), "-np",
               str(nb_process), args.python_bin, str(executable), args.system, args.month,
               "--variables", *args.variables, "--output", output,
               "--max-depth", str(args.max_depth),
               "--max-distance-km", str(args.max_distance_km),
               "--tolerance-minutes", str(args.tolerance_minutes)]
        if args.obs_path:
            cmd.extend(["--obs-path", args.obs_path])
        if args.geographic_currents:
            cmd.append("--geographic-currents")
        if args.derived_currents:
            cmd.append("--derived-currents")
    logger.info("Launching: %s", " ".join(cmd))
    try:
        subprocess.run(cmd, env=env, check=True)
    except (OSError, subprocess.CalledProcessError):
        logger.exception("Class2 generation failed")
        raise
    logger.info("Class2 generation completed")


if __name__ == "__main__":
    main()
