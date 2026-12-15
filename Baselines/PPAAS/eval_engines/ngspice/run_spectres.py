from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

_PROJECT_ROOT = Path(os.environ.get(
    'A2WARE_HOME', Path(__file__).resolve().parents[4]))
sys.path.append(str(_PROJECT_ROOT / 'Auxi'))
import pyspectre.functional as ps


# Fixed PreCom_noise.scs testbench timing (seconds): 100 MHz, 10 ps clock
# delay, 1 ps rise, 100 ns warm-up, 4 ns decision budget, 100 decisions.
_PRECOM_BER_START = 100e-9
_PRECOM_BER_PERIOD = 10e-9
_PRECOM_BER_TIMES = _PRECOM_BER_START + 10.5e-12 + 4e-9 + np.arange(100) * _PRECOM_BER_PERIOD


def precom_positive_ber(frame, vdd):
    """Positive-input failure fraction; wrong or unresolved latch levels fail."""
    ts = np.asarray(frame['time'], dtype=float)
    high = np.asarray(frame['net8'], dtype=float)
    low = np.asarray(frame['net011'], dtype=float)
    if (len(ts) < 2 or not np.isfinite(vdd) or vdd <= 0
            or not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0)
            or not np.all(np.isfinite(high)) or not np.all(np.isfinite(low))
            or ts[0] > _PRECOM_BER_TIMES[0] or ts[-1] < _PRECOM_BER_TIMES[-1]):
        raise ValueError('Invalid or incomplete PreCom BER waveform')
    success = ((np.interp(_PRECOM_BER_TIMES, ts, high) > 0.9 * vdd)
               & (np.interp(_PRECOM_BER_TIMES, ts, low) < 0.1 * vdd))
    return float(np.count_nonzero(~success) / 100)


def first_cross(xs, ys, th=0, direc='fall'):
    find_flag = True
    if direc == 'fall':
        try:
            ib = ys[(ys.shift(1) > th) & (ys <= th)].index[0]
            ia = ib - 1
        except Exception as exc:
            print(direc, th)
            print("in first_cross", repr(exc), flush=True)
            find_flag = False
    elif direc == 'rise':
        try:
            ib = ys[(ys.shift(1) < th) & (ys >= th)].index[0]
            ia = ib - 1
        except Exception as exc:
            print(direc, th)
            print("in first_cross", repr(exc), flush=True)
            find_flag = False
    else:
        raise NotImplementedError("The 'direc' flag must be 'fall' or 'rise'")
    if find_flag:
        xa = xs[ia]
        xb = xs[ib]
        ya = ys[ia]
        yb = ys[ib]
        return (th - ya) / (yb - ya) * (xb - xa) + xa, ib
    return 'fail', None


class run_spectres:
    """Run one or more persistent Spectre sessions.

    Existing multi-netlist users keep the Nutmeg/DataFrame path. Supplying
    ``mdl_files`` selects PSF output and makes each MDL file post-process the
    raw database produced by the corresponding PySpectre session.
    """

    _GBO_NETLISTS = (
        'GBO_auxi3/GBO_ideal.scs',
        'GBO_auxi3/GBO_ideal_stb.scs',
    )
    _GBO_MDL_FILES = (
        'GBO_auxi3/GBO_ideal.mdl',
        'GBO_auxi3/GBO_ideal_stb.mdl',
    )
    _MEASURE_RE = re.compile(
        r'^\s*([A-Za-z_]\w*)\s*=\s*'
        r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$',
        re.MULTILINE,
    )
    _PARAM_RE = re.compile(
        r'^([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)'
        r'(meg|[TGMKkmunpfa]?)$',
    )
    _PARAM_SCALE = {
        '': 1.0, 'T': 1e12, 'G': 1e9, 'M': 1e6, 'meg': 1e6,
        'K': 1e3, 'k': 1e3, 'm': 1e-3, 'u': 1e-6, 'n': 1e-9, 'p': 1e-12,
        'f': 1e-15, 'a': 1e-18,
    }

    def __init__(self, path=None, netlists=None, mdl_files=None, *args, **kwargs):
        print("init run_spectres")
        if path is None:
            self.path = _PROJECT_ROOT / (
                "Baselines/PPAAS/eval_engines/ngspice/ngspice_inputs/netlist")
        else:
            self.path = Path(path)

        if netlists is None:
            netlists = self._GBO_NETLISTS
            if mdl_files is None:
                mdl_files = self._GBO_MDL_FILES
        self.netlists = list(netlists)
        self.mdl_files = list(mdl_files) if mdl_files is not None else None
        self.use_mdl = self.mdl_files is not None

        if not self.netlists:
            raise ValueError("netlists must contain at least one netlist")
        if self.use_mdl and len(self.mdl_files) != len(self.netlists):
            raise ValueError("mdl_files must have the same length as netlists")

        self.netlist_paths = [self._resolve_input(item) for item in self.netlists]
        self.mdl_paths = (
            [self._resolve_input(item) for item in self.mdl_files]
            if self.use_mdl else [])
        for input_path in self.netlist_paths + self.mdl_paths:
            if not input_path.is_file():
                raise FileNotFoundError(input_path)
            print("input file:", input_path, flush=True)

        self.is_gbo = all('GBO_auxi3' in Path(item).parts
                          for item in self.netlists)
        if self.use_mdl and not self.is_gbo:
            raise ValueError("MDL post-processing is currently supported for GBO only")
        if self.use_mdl and len(self.netlists) != 2:
            raise ValueError("GBO MDL post-processing requires exactly two netlists")

        self.reset_cnt = 100
        self.cnt = 0
        self.sessions = []
        self.session_dirs = []
        self.measure_paths = []
        self.reset_session()

    def _resolve_input(self, item):
        item_path = Path(item).expanduser()
        return item_path if item_path.is_absolute() else self.path / item_path

    def _cleanup_sessions(self):
        for session in self.sessions:
            try:
                ps.stop_session(session)
            except Exception as exc:
                print("failed to stop Spectre session:", repr(exc), flush=True)
        self.sessions = []
        for session_dir in self.session_dirs:
            shutil.rmtree(session_dir, ignore_errors=True)
        self.session_dirs = []
        self.measure_paths = []

    def _recover_sessions(self):
        """Best-effort replacement for sessions whose state is uncertain."""
        try:
            self.reset_session()
            return True
        except Exception as exc:
            print("failed to recover Spectre sessions:", repr(exc), flush=True)
            return False

    def reset_session(self):
        print("reset run_spectres")
        self._cleanup_sessions()
        self.cnt = 0
        try:
            for index, netlist_path in enumerate(self.netlist_paths):
                session_dir = Path(tempfile.mkdtemp(
                    prefix=f'pyspectre-{netlist_path.stem}-'))
                self.session_dirs.append(session_dir)
                raw_path = session_dir / 'results.raw'
                output_format = 'psfbin' if self.use_mdl else 'nutbin'
                session = ps.start_session(
                    netlist_path,
                    includes=None,
                    raw_path=raw_path,
                    timeout=300,
                    additional_spectre_args=["++aps"],
                    output_format=output_format,
                )
                self.sessions.append(session)
                self.measure_paths.append(session_dir / f'mdl-{index}.measure')
                print("analyses:", ps.list_analyses(session), flush=True)
        except Exception:
            self._cleanup_sessions()
            raise

    @staticmethod
    def _parse_parameter_value(value):
        match = run_spectres._PARAM_RE.fullmatch(value)
        if match is None:
            raise ValueError(f"Unsupported Spectre parameter value: {value!r}")
        number, suffix = match.groups()
        return float(number) * run_spectres._PARAM_SCALE[suffix]

    @staticmethod
    def _read_parameters(fpath):
        params = {}
        with open(fpath, 'r') as handler:
            for line in handler:
                if not line.lstrip().startswith('.param'):
                    continue
                for assignment in line.strip().split()[1:]:
                    if '=' not in assignment:
                        continue
                    name, value = assignment.split('=', 1)
                    params[name] = run_spectres._parse_parameter_value(value)
        return params

    def _set_session_parameters(self, params):
        # With sampling=lds, changing mc1.seed does not select a different
        # Monte Carlo point.  The netlists use firstrun=monteSeed for that.
        # Do not override the analysis seed here.
        for session in self.sessions:
            if not ps.set_parameters_compound(session, params):
                raise RuntimeError(
                    f"Failed to set parameters for {session.net_file}")

    def _set_fresh_psf_result_dirs(self):
        """Point each persistent GBO session at a fresh PSF database.

        A Monte Carlo analysis appends family members when repeated runs share
        one PSF result directory.  MDL may then see an older family or a whole
        family vector instead of the scalar result from the current run.
        Switching result directories keeps the Spectre processes alive while
        giving every evaluation an independent PSF database.
        """
        for index, session in enumerate(self.sessions):
            previous_raw = Path(session.raw_file)
            new_raw = self.session_dirs[index] / f'results-{self.cnt}.raw'
            command = f'(sclSetResultDir {json.dumps(str(new_raw))})'
            if not ps.run_command(session, command):
                raise RuntimeError(
                    f"Failed to set PSF result directory for {session.net_file}")

            session.raw_file = str(new_raw)
            session.offset = 0

            # sclSetResultDir has detached the session from the preceding PSF
            # database, so it is now safe to reclaim that database.  The new
            # directory is left intact for MDL and is removed on the next run.
            if previous_raw != new_raw:
                if previous_raw.is_dir():
                    shutil.rmtree(previous_raw)
                elif previous_raw.is_file():
                    previous_raw.unlink()

    @classmethod
    def _parse_measure_file(cls, measure_path):
        text = Path(measure_path).read_text()
        values = {}
        for name, value_text in cls._MEASURE_RE.findall(text):
            value = float(value_text)
            if math.isfinite(value):
                values[name] = value
        return values

    def _run_mdl(self, mdl_path, raw_path, measure_path):
        measure_path.unlink(missing_ok=True)
        command = [
            'mdl', '-b', str(mdl_path), '-r', str(raw_path),
            '-m', str(measure_path), '=log', str(measure_path.with_suffix('.log')),
        ]
        completed = subprocess.run(
            command,
            cwd=measure_path.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if completed.returncode:
            raise RuntimeError(
                f"MDL failed for {raw_path} (exit {completed.returncode}):\n"
                f"{completed.stdout}\n{completed.stderr}")
        if not measure_path.is_file():
            raise FileNotFoundError(
                f"MDL did not create measure file: {measure_path}")
        return self._parse_measure_file(measure_path)

    @staticmethod
    def _write_gbo_result(fpath, metrics):
        result_path = Path(fpath).parent
        result_path.mkdir(parents=True, exist_ok=True)
        with (result_path / 'result').open('w') as handler:
            for name in ('power', 'gain', 'gbw', 'pm', 'sr'):
                print(f"{name} = {metrics.get(name, 'fail')}", file=handler)

    def _run_gbo(self, fpath, params):
        metrics = {name: 'fail' for name in ('power', 'gain', 'gbw', 'pm', 'sr')}
        simulation_start = time.time()
        raw_paths = [None] * len(self.sessions)
        sessions_dirty = False

        def run_session(index_and_session):
            index, session = index_and_session
            try:
                raw_path = ps.run_all(session)
                if raw_path != session.raw_file or not Path(raw_path).is_dir():
                    raise RuntimeError(
                        f"PySpectre did not produce a PSF directory: {raw_path}")
                return index, Path(raw_path), None
            except Exception as exc:
                return index, None, exc

        with ThreadPoolExecutor(max_workers=len(self.sessions)) as executor:
            simulation_results = executor.map(
                run_session, enumerate(self.sessions))
            for index, raw_path, exc in simulation_results:
                raw_paths[index] = raw_path
                if exc is None:
                    continue
                print(f"GBO simulation failed for "
                      f"{self.sessions[index].net_file}:", repr(exc),
                      flush=True)
                sessions_dirty = True
        print("run analysis time:", time.time() - simulation_start, flush=True)

        mdl_start = time.time()
        expected_by_index = (
            ('power', 'sr'),
            ('gain', 'gbw', 'pm'),
        )

        def run_mdl(index):
            mdl_path = self.mdl_paths[index]
            raw_path = raw_paths[index]
            measure_path = self.measure_paths[index]
            if raw_path is None:
                return index, {}, None
            try:
                measured = self._run_mdl(mdl_path, raw_path, measure_path)
                if index == 0 and 'supply_current' in measured:
                    vdd = float(params['par_vdd'])
                    power = measured['supply_current'] * vdd
                    if not math.isfinite(vdd) or vdd <= 0 or not math.isfinite(power):
                        raise ValueError('Invalid GBO supply voltage or power')
                    measured['power'] = power
                return index, measured, None
            except Exception as exc:
                return index, {}, exc

        with ThreadPoolExecutor(max_workers=len(self.mdl_paths)) as executor:
            mdl_results = executor.map(run_mdl, range(len(self.mdl_paths)))
            for index, measured, exc in mdl_results:
                if exc is not None:
                    print("GBO MDL measurement failed:", repr(exc), flush=True)
                    continue
                for name in expected_by_index[index]:
                    if name in measured:
                        metrics[name] = measured[name]
                    else:
                        print(f"Missing or invalid MDL metric {name!r} in "
                              f"{self.measure_paths[index]}; keeping fail",
                              flush=True)
        print("MDL measurement time:", time.time() - mdl_start, flush=True)
        self._write_gbo_result(fpath, metrics)
        return sessions_dirty

    def _measure_precom(self, fpath, results, params=None):
        if len(results) >= 2:
            tran_results = results[0]
            # Use the same 100 ns warm-up as BER; integrate nonuniform samples.
            if params is None:
                params = self._read_parameters(fpath)
            vdd = float(params['par_vdd'])
            ts_power = np.asarray(tran_results["time"], dtype=float)
            current = np.asarray(tran_results["V0:p"], dtype=float)
            start = _PRECOM_BER_START
            if (not np.isfinite(vdd) or vdd <= 0 or len(ts_power) < 2
                    or not np.all(np.isfinite(ts_power))
                    or not np.all(np.isfinite(current))
                    or np.any(np.diff(ts_power) <= 0)
                    or not ts_power[0] <= start < ts_power[-1]):
                raise ValueError("Invalid PreCom power waveform or supply")
            mask = ts_power > start
            integration_time = np.r_[start, ts_power[mask]]
            integration_current = np.r_[np.interp(start, ts_power, current), current[mask]]
            charge = np.sum(0.5 * (integration_current[:-1] + integration_current[1:])
                            * np.diff(integration_time))
            power = -vdd * charge / (integration_time[-1] - start)
            ber = precom_positive_ber(tran_results, vdd)

            tran_results = results[1]
            ts = tran_results["time"]
            vnet = tran_results["net10"]
            out_diff = tran_results["outb"] - tran_results["out"]
            rise_window = (ts >= 2e-7) & (ts <= 2.05e-6)
            fall_window = ts > 2.05e-6
            t1, index1 = first_cross(
                ts[rise_window], out_diff[rise_window], 0, direc='rise')
            t2, index2 = first_cross(
                ts[fall_window], out_diff[fall_window], 0, direc='fall')
            if index1 is None or index2 is None:
                offset = 'fail'
            else:
                offsetr = vnet[index1 - 1] + (
                    (t1 - ts[index1 - 1]) / (ts[index1] - ts[index1 - 1])
                    * (vnet[index1] - vnet[index1 - 1]))
                offsetf = vnet[index2 - 1] + (
                    (t2 - ts[index2 - 1]) / (ts[index2] - ts[index2 - 1])
                    * (vnet[index2] - vnet[index2 - 1]))
                offset = np.abs((offsetr + offsetf) / 2)
        else:
            power = ber = offset = 'fail'

        result_path = Path(fpath).parent
        result_path.mkdir(parents=True, exist_ok=True)
        with (result_path / 'result').open('w') as handler:
            print(f"zber = {ber}", file=handler)
            print(f"zoffset = {offset}", file=handler)
            print(f"zpower = {power}", file=handler)

    def __call__(self, fpath):
        try:
            self.cnt += 1
            if (self.cnt >= self.reset_cnt
                    or len(self.sessions) != len(self.netlists)):
                self.cnt = 0
                self.reset_session()

            params = self._read_parameters(fpath)
            parameter_start = time.time()
            self._set_session_parameters(params)
            if self.is_gbo and self.use_mdl:
                self._set_fresh_psf_result_dirs()
            print("set parameter time:",
                  time.time() - parameter_start, flush=True)

            if self.is_gbo and self.use_mdl:
                sessions_dirty = self._run_gbo(fpath, params)
                if sessions_dirty:
                    self._recover_sessions()
                return "done"

            try:
                simulation_start = time.time()
                results = []
                # map preserves netlist order for the Python measurements.
                # Wait for both sessions before recovering from any failure.
                with ThreadPoolExecutor(max_workers=len(self.sessions)) as executor:
                    for new_results in executor.map(ps.run_all, self.sessions):
                        results += list(new_results.values())
                print("run analysis time:",
                      time.time() - simulation_start, flush=True)
            except Exception as exc:
                print("simulation failed:", repr(exc), flush=True)
                results = []
                self._recover_sessions()

            if "PreCom" in self.netlists[0]:
                self._measure_precom(fpath, results, params)
            else:
                raise NotImplementedError()
            return "done"
        except Exception as exc:
            print("run_spectres evaluation failed:", repr(exc), flush=True)
            if self.is_gbo:
                self._write_gbo_result(fpath, {})
                self._recover_sessions()
                return "done"
            if "PreCom" in self.netlists[0]:
                self._measure_precom(fpath, [])
                self._recover_sessions()
                return "done"
            raise

    def close(self):
        self._cleanup_sessions()
