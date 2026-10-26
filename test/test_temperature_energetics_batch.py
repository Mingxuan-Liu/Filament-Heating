"""Local orchestration tests; no Slurm, simulation I/O, or actual Julia runs.

The positive-path fixture replaces only the absolute GNU time executable with
a shim, because macOS /usr/bin/time does not support GNU -v/-o. The original
batch is separately checked with bash -n. Fake PDF content is not a figure test.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / "scripts/temperature_energetics_1024_skx_dev.sbatch"


class EnergeticsBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="energetics-batch-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        (self.repo / "production").mkdir(parents=True)
        (self.repo / "production/temperature_energetics_latest.jl").write_text("# fixture only\n")
        for name in ("Project.toml", "Manifest.toml"):
            (self.repo / name).write_text("# fixture only\n")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.work = self.root / "retained"
        self.calls = self.root / "calls.jsonl"
        julia = self.executable("julia", '''#!/usr/bin/env python3
import json, os, pathlib, sys
if "--version" in sys.argv:
    print("Mock Julia for shell orchestration tests only")
    raise SystemExit(0)
with open(os.environ["TE_MOCK_CALLS"],"a") as f:
    f.write(json.dumps({"args":sys.argv[1:],"cwd":os.getcwd(),
        "threads":os.environ.get("JULIA_NUM_THREADS"),
        "machine":os.environ.get("RECON_MACHINE"),
        "ld_library_path":os.environ.get("LD_LIBRARY_PATH")})+"\\n")
if os.environ.get("TE_MOCK_OMIT_OUTPUT"): raise SystemExit(0)
pdf=pathlib.Path(os.environ["APJ_FIG_DIR"])/"temperature_resolved_energetics.pdf"
pdf.parent.mkdir(parents=True); pdf.write_text("mock figure, not an actual PDF")
manifest=pathlib.Path(os.environ["APJ_CACHE_DIR"])/"1024_eta8e-4/temperature_energetics/latest_figure.toml"
manifest.parent.mkdir(parents=True);manifest.write_text('status="complete"\\ntemporal_averaging=false\\n')
''')
        time = self.executable("time", '''#!/bin/bash
[[ $1 == -v && $2 == -o ]] || exit 90
out=$3
shift 3
"$@"
rc=$?
printf 'Mock GNU time: shell orchestration only\\n' > "$out"
exit "$rc"
''')
        self.executable("qlimits", "#!/bin/bash\nprintf 'Mock qlimits; no remote check\\n'\n")
        self.setup = self.root / "julia_env.sh"
        self.setup.write_text(
            ': "${TE_INTENTIONALLY_UNSET} "\n'
            f'export JULIA_BIN={shlex.quote(str(julia))}\n'
            f'cd {shlex.quote(str(self.root))}\n'
            'export LD_LIBRARY_PATH=/mock/conflicting/library\n'
        )
        self.batch = self.root / "fixture.sbatch"
        self.batch.write_text(BATCH.read_text().replace("/usr/bin/time", str(time)))
        self.env = os.environ.copy()
        self.env.update({
            "SLURM_JOB_ID": "12345", "SLURM_JOB_ACCOUNT": "TG-PHY250146",
            "SLURM_JOB_PARTITION": "skx-dev", "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NTASKS": "1", "SLURM_CPUS_PER_TASK": "48",
            "SLURM_SUBMIT_DIR": str(self.repo), "WORK": str(self.work),
            "ENERGETICS_JULIA_ENV": str(self.setup), "TE_MOCK_CALLS": str(self.calls),
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
        })
        self.env.pop("TE_INTENTIONALLY_UNSET", None)
        self.env.pop("APJ_FIG_DIR", None)
        self.output = self.work / "temperature-energetics/1024_eta8e-4/latest-12345"
        self.figures = self.repo.parent / "Paper/figures"

    def executable(self, name, text):
        path = self.bin / name
        path.write_text(text)
        path.chmod(0o755)
        return path

    def run_batch(self, *args, overrides=None):
        env = self.env.copy()
        env.update(overrides or {})
        return subprocess.run(["bash", str(self.batch), *args], env=env,
                              capture_output=True, text=True, timeout=15)

    def test_original_shell_syntax_and_resources(self):
        subprocess.run(["bash", "-n", str(BATCH)], check=True)
        directives = [line for line in BATCH.read_text().splitlines() if line.startswith("#SBATCH")]
        for option in ("--account=TG-PHY250146", "--partition=skx-dev", "--nodes=1",
                       "--ntasks=1", "--cpus-per-task=48", "--time=02:00:00"):
            self.assertIn("#SBATCH " + option, directives)
        self.assertFalse(any("--mem=" in line or "--requeue" in line for line in directives))

    def test_success_invokes_only_latest_single_figure(self):
        result = self.run_batch()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(Path(call["cwd"]).resolve(), self.repo.resolve())
        self.assertEqual(call["threads"], "48")
        self.assertEqual(call["machine"], "stampede3")
        self.assertIsNone(call["ld_library_path"])
        args = call["args"]
        self.assertEqual(args[args.index("-t") + 1], "48")
        start = args.index("production/temperature_energetics_latest.jl")
        self.assertEqual(args[start + 1:], ["--run", "1024_eta8e-4", "--expected-grid", "1024",
                                          "--batch-blocks", "8", "--force"])
        self.assertEqual(len(list(self.figures.glob("*.pdf"))), 1)
        self.assertTrue((self.figures / "temperature_resolved_energetics.pdf").is_file())
        self.assertFalse((self.output / "figures").exists())
        self.assertEqual((self.output / "job_exit.txt").read_text(), "phase=complete\nexit=0\n")
        for name in ("submitted.sbatch", "Project.toml", "Manifest.toml", "environment.txt", "time.txt"):
            self.assertTrue((self.output / "provenance" / name).is_file(), name)
        self.assertEqual((self.output / "provenance/submitted.sbatch").read_text(), self.batch.read_text())

    def test_guard_failures_do_not_start_julia_or_create_campaign(self):
        for key, bad in (("SLURM_JOB_ACCOUNT", "TG-PHY260428"),
                         ("SLURM_JOB_PARTITION", "skx"),
                         ("SLURM_JOB_NUM_NODES", "2"),
                         ("SLURM_NTASKS", "2"),
                         ("SLURM_CPUS_PER_TASK", "1"),
                         ("SLURM_JOB_ID", "")):
            with self.subTest(key=key):
                result = self.run_batch(overrides={key: bad})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.calls.exists())
                self.assertFalse(self.output.exists())
        self.assertNotEqual(self.run_batch("--snapshots", "5,7,8,10").returncode, 0)
        self.assertFalse(self.calls.exists())

    def test_existing_campaign_is_untouched(self):
        self.output.mkdir(parents=True)
        record = self.output / "job_exit.txt"
        record.write_text("prior completed campaign\n")
        sentinel = self.output / "keep.txt"
        sentinel.write_text("preserve me")
        result = self.run_batch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing an existing campaign", result.stderr)
        self.assertEqual(record.read_text(), "prior completed campaign\n")
        self.assertEqual(sentinel.read_text(), "preserve me")
        self.assertFalse(self.calls.exists())

    def test_missing_output_is_a_failure(self):
        result = self.run_batch(overrides={"TE_MOCK_OMIT_OUTPUT": "1"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Figure or completed provenance missing", result.stderr)
        self.assertIn("phase=latest-single-figure\nexit=1", (self.output / "job_exit.txt").read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
