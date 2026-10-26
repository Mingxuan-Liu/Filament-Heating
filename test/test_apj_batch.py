"""Batch-startup regressions; no Slurm, Julia installation or simulation data needed.
Run from the analysis repo: python3 -m unittest discover -s test -p test_apj_batch.py -v
"""
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import unittest


BATCH = Path(__file__).resolve().parents[1] / 'scripts' / 'apj_figures.sbatch'
SUBMIT = BATCH.with_name('submit_apj_figures.sh')


class BatchStartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='apj batch ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'analysis repo'
        (self.repo / 'production').mkdir(parents=True)
        (self.repo / 'production' / 'make_all.jl').touch()
        (self.repo / 'Manifest.toml').touch()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.executable('nproc', '''#!/bin/bash
# Model the OpenMP-dependent nproc result that must not set Julia's thread count.
if [[ -n ${OMP_NUM_THREADS:-} || -n ${OMP_THREAD_LIMIT:-} ]]; then
    echo 1
else
    echo "${MOCK_CPUS:-80}"
fi
''')
        self.executable('julia', '''#!/bin/bash
if [[ "$*" == *--version* ]]; then echo 'julia version 1.12.0'; exit 0; fi
printf 'MOCK_JULIA cwd=%s\n' "$PWD"
printf 'ARG=<%s>\n' "$@"
printf 'HELPER_THREADS=%s\n' "$OMP_NUM_THREADS"
exit "${MOCK_JULIA_EXIT:-0}"
''')
        self.setup = self.root / 'julia_env.sh'
        self.setup.write_text('''# Site setup may reference unset variables and change directory.
export APJ_OPTIONAL_VALUE="$APJ_UNSET_TEST_VAR"
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
cd /
''')
        self.env = dict(os.environ)
        for key in ('BASH_ENV', 'ENV', 'SHELLOPTS', 'APJ_UNSET_TEST_VAR'):
            self.env.pop(key, None)
        self.env.update(SLURM_JOB_ID='12345', SLURM_SUBMIT_DIR=str(self.repo),
                        APJ_JULIA_ENV=str(self.setup), JULIA_BIN=str(self.bin / 'julia'),
                        PATH=str(self.bin) + os.pathsep + self.env['PATH'])

    def executable(self, name, text):
        path = self.bin / name
        path.write_text(text)
        path.chmod(0o755)

    def run_batch(self, *args):
        return subprocess.run(['bash', str(BATCH), *args], cwd=self.root,
                              env=self.env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=20)

    def test_fresh_checkout_setup_and_cpu_probe(self):
        result = self.run_batch('--stage', 'preflight')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('phase=complete exit=0', result.stdout)
        self.assertIn('MOCK_JULIA cwd=' + str(self.repo.resolve()), result.stdout)
        self.assertIn('ARG=<80>', result.stdout)
        self.assertIn('ARG=<--startup-file=no>', result.stdout)
        self.assertIn('ARG=<preflight>', result.stdout)
        self.assertIn('HELPER_THREADS=1', result.stdout)
        # The scheduler must not need scripts/logs (or logs) before the shell runs.
        for line in BATCH.read_text().splitlines():
            if line.startswith(('#SBATCH --output=', '#SBATCH --error=')):
                self.assertNotIn('/', line.split('=', 1)[1])
        self.assertIn('#SBATCH --account=TG-PHY260428', BATCH.read_text())

    def test_julia_failure_preserves_exit_status_and_log(self):
        self.env['MOCK_JULIA_EXIT'] = '42'
        result = self.run_batch()
        self.assertEqual(result.returncode, 42, result.stdout)
        self.assertIn('phase=build exit=42', result.stdout)

    def test_environment_failure_is_visible(self):
        self.setup.write_text('echo SETUP_FAILED\nreturn 17\n')
        result = self.run_batch()
        self.assertEqual(result.returncode, 17, result.stdout)
        self.assertIn('phase=environment exit=17', result.stdout)
        self.assertNotIn('MOCK_JULIA', result.stdout)

    def test_setup_cannot_silently_exit_successfully(self):
        self.setup.write_text('exit 0\n')
        result = self.run_batch()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('exited before completing', result.stdout)

    def test_missing_julia_is_visible(self):
        self.env['JULIA_BIN'] = str(self.root / 'missing-julia')
        result = self.run_batch()
        self.assertEqual(result.returncode, 127, result.stdout)
        self.assertIn('JULIA_BIN not executable', result.stdout)
        self.assertIn('phase=julia-discovery exit=127', result.stdout)

    def test_real_affinity_limit_is_not_bypassed(self):
        self.env['MOCK_CPUS'] = '1'
        result = self.run_batch()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('Only 1 CPU(s)', result.stdout)
        self.assertNotIn('MOCK_JULIA', result.stdout)

    def test_one_log_owned_by_slurm(self):
        log = self.repo / 'apj_figs.12345.log'
        for _ in range(2):
            # Model Slurm's append mode, including a requeue of the same job.
            with log.open('a') as stream:
                result = subprocess.run(['bash', str(BATCH)], cwd=self.root,
                                        env=self.env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=20)
            self.assertEqual(result.returncode, 0)
        self.assertEqual(log.read_text().count('phase=complete exit=0'), 2)
        self.assertEqual(list(self.repo.rglob('*.log')), [log])
        self.assertIn('#SBATCH --open-mode=append', BATCH.read_text())

    def test_submission_helper_prepares_one_log_and_forwards_arguments(self):
        scripts = self.repo / 'scripts'
        scripts.mkdir()
        shutil.copy2(SUBMIT, scripts / SUBMIT.name)
        shutil.copy2(BATCH, scripts / BATCH.name)
        self.executable('sbatch', '''#!/bin/bash
[[ -d "$PWD/logs" ]] || exit 93
printf 'SUBMIT_CWD=<%s>\n' "$PWD"
printf 'ARG=<%s>\n' "$@"
exit "${MOCK_SBATCH_EXIT:-0}"
''')
        command = ['bash', str(scripts / SUBMIT.name), '--time=00:20:00',
                   '--', '--stage', 'preflight', '--run', 'run with spaces']
        result = subprocess.run(command, cwd=self.root, env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, 0, result.stdout)
        repo = str(self.repo.resolve())
        args = [line[5:-1] for line in result.stdout.splitlines() if line.startswith('ARG=<')]
        self.assertEqual(args, ['--time=00:20:00', '--chdir=' + repo,
                              '--output=' + repo + '/logs/apj_figs.%j.log',
                              '--error=' + repo + '/logs/apj_figs.%j.log',
                              repo + '/scripts/apj_figures.sbatch',
                              '--stage', 'preflight', '--run', 'run with spaces'])
        self.assertIn('SUBMIT_CWD=<' + repo + '>', result.stdout)
        self.env['MOCK_SBATCH_EXIT'] = '7'
        result = subprocess.run(command, cwd=self.root, env=self.env, capture_output=True)
        self.assertEqual(result.returncode, 7)

    def test_wrong_submission_directory_reports_before_setup(self):
        self.env['SLURM_SUBMIT_DIR'] = str(self.root)
        result = self.run_batch()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('Not the analysis repo', result.stdout)
        self.assertIn('phase=bootstrap exit=1', result.stdout)

    def test_no_accidental_login_node_run(self):
        self.env.pop('SLURM_JOB_ID')
        result = self.run_batch()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('Submit with sbatch', result.stdout)
        self.assertNotIn('MOCK_JULIA', result.stdout)


if __name__ == '__main__':
    unittest.main()
