"""Run Com via pyspectre and reproduce com.mdl measurements in Python.

Run from any directory: python test_com.py [--vdd 1.4 --temp 125 --seed 381].
No MDL subprocess or PSF catalog mapping is needed. Default values below are
HARDCODED copies of com.scs/pvt; they are explicitly applied to the simulator
so simulation and measurement use the same values. Update them when changing
those netlist defaults. Device dimensions still come from Com/param(_charge).
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'Auxi'))

# HARDCODED NETLIST DEFAULTS: Com/com.scs and Com/pvt, SI units except Celsius.
VDD = 1.2
FCLK = 100e6
VIN = 1e-3  # Differential amplitude: input alternates +VIN/-VIN.
TEMPERATURE = 27.0
MONTE_SEED = 123
# HARDCODED com.mdl measurement conventions, not device parameters.
DEADLINE_FRACTION = 0.4
PRE_CLOCK = 2e-12
CPP_SIGNAL = 'I9.I0.I0.NM2:cgg'


def trim(t, y, start, stop):
    """Clip piecewise-linear data, interpolating both interval endpoints."""
    if not t[0] <= start < stop <= t[-1]:
        raise ValueError(f'Measurement interval [{start}, {stop}] outside waveform')
    inside = (t > start) & (t < stop)
    return (np.r_[start, t[inside], stop],
            np.r_[np.interp(start, t, y), y[inside], np.interp(stop, t, y)])


def crossings(t, y, threshold, direction):
    if direction == 'rise':
        indices = np.flatnonzero((y[:-1] < threshold) & (y[1:] >= threshold))
    elif direction == 'fall':
        indices = np.flatnonzero((y[:-1] > threshold) & (y[1:] <= threshold))
    else:
        raise ValueError(direction)
    return (t[indices] + (threshold - y[indices]) *
            (t[indices + 1] - t[indices]) / (y[indices + 1] - y[indices]))


def measure_com(results, vdd=VDD, period=1 / FCLK, measure_start=1 / FCLK):
    """Select exactly one DC/tran sample and reproduce the MDL acceptance rules.

    Delay=-1 and Delay_valid=0 denote failure, matching MDL. Power and Cpp
    remain available for a failed decision. Missing/malformed data raise errors.
    """
    dc = [v for k, v in results.items() if k.startswith('DC Analysis')]
    tran = [v for k, v in results.items() if k.startswith('Transient Analysis')]
    if len(dc) != 1 or len(tran) != 1:
        raise ValueError(f'Expected one DC and one tran sample, got {list(results)}')
    frame = tran[0]
    t = np.asarray(frame['time'], dtype=float)
    if len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError('Transient time must be finite and strictly increasing')
    signals = {k: np.asarray(frame[k], dtype=float)
               for k in ['V0:p', 'clk', 'net03', 'net8', 'net011']}
    if any(not np.all(np.isfinite(v)) for v in signals.values()):
        raise ValueError('Nonfinite waveform values')
    cpp = float(dc[0][CPP_SIGNAL].iloc[0])
    if not np.isfinite(cpp) or cpp <= 0:
        raise ValueError('Invalid DC Cpp')
    stop = measure_start + 2 * period
    tx, current = trim(t, signals['V0:p'], measure_start, stop)
    power = -vdd * np.sum((current[:-1] + current[1:]) * np.diff(tx) * 0.5) / (2 * period)
    result = dict(Power=float(power), Cpp=cpp, Delay=-1.0, Delay_valid=0,
                  delay_first=-1.0, delay_second=-1.0, failure_reason='')
    tx, clock = trim(t, signals['clk'], measure_start, stop)
    edges = crossings(tx, clock, vdd / 2, 'rise')
    if len(edges) < 2:
        result['failure_reason'] = 'Fewer than two rising clock edges'
        return result
    c1, c2 = edges[:2]
    end1, end2 = c1 + DEADLINE_FRACTION * period, c2 + DEADLINE_FRACTION * period
    def at(signal, when):
        if not t[0] <= when <= t[-1]:
            raise ValueError('Decision check outside waveform')
        return np.interp(when, t, signals[signal])
    checks = [at('net03', end1) < 0, at('net03', end2) > 0]
    for when, high, low in [(c1-PRE_CLOCK, 'net8', 'net011'),
                            (end1, 'net011', 'net8'),
                            (c2-PRE_CLOCK, 'net011', 'net8'),
                            (end2, 'net8', 'net011')]:
        checks.extend([at(high, when) > .9*vdd, at(low, when) < .1*vdd])
    if not all(checks):
        result['failure_reason'] = 'Input polarity or complementary 90%/10% output checks failed'
        return result
    delays = []
    for clock, end, directions in [(c1, end1, ('fall', 'rise')),
                                    (c2, end2, ('rise', 'fall'))]:
        times = []
        for signal, direction in zip(['net8', 'net011'], directions):
            tx, y = trim(t, signals[signal], clock, end)
            hits = crossings(tx, y, vdd / 2, direction)
            if not len(hits):
                result['failure_reason'] = f'Missing {signal} {direction} crossing'
                return result
            times.append(hits[0])
        delays.append(float(max(times) - clock))
    result.update(delay_first=delays[0], delay_second=delays[1])
    if all(0 <= d < DEADLINE_FRACTION * period for d in delays):
        result.update(Delay=max(delays), Delay_valid=1)
    else:
        result['failure_reason'] = 'Decision delay outside allowed interval'
    return result


def main():
    import pyspectre.functional as ps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vdd', type=float, default=VDD)
    parser.add_argument('--temp', type=float, default=TEMPERATURE)
    parser.add_argument('--seed', type=int, default=MONTE_SEED)
    parser.add_argument('--vin', type=float, default=VIN, help='Differential amplitude in volts')
    args = parser.parse_args()
    if args.vdd <= 0 or args.vin <= 0 or args.seed < 1:
        parser.error('vdd, vin and seed must be positive')
    netlist = Path(__file__).resolve().parent / 'ngspice_inputs/netlist/Com/com.scs'
    period = 1 / FCLK
    parameters = dict(par_vdd=args.vdd, par_temp=args.temp, monteSeed=args.seed,
                      VDD=args.vdd, vin=args.vin, fclk=FCLK, period=period,
                      measure_start=period)
    print('Explicit netlist parameters (hardcoded defaults / CLI overrides):', parameters)
    start = time.perf_counter()
    session = ps.start_session(netlist, includes=[str(netlist.parent)],
                               log_path=str(Path(__file__).with_suffix('.log')),
                               timeout=300)
    loaded = time.perf_counter()
    try:
        if not ps.set_parameters(session, parameters):
            raise RuntimeError('Failed to apply netlist parameters')
        print('analyses:', ps.list_analyses(session))
        results = ps.run_all(session)
        simulated = time.perf_counter()
        print('datasets:', {k: v.shape for k, v in results.items()})
        measurements = measure_com(results, args.vdd, period, period)
        measured = time.perf_counter()
        for name in ['Power', 'Delay', 'Cpp']:
            value = measurements[name]
            valid = np.isfinite(value) and value >= 0
            if name == 'Delay':
                valid = valid and measurements['Delay_valid'] == 1
            print(f'{name} = {value:.12e}' if valid else f'{name} = fail')
        print('diagnostics:', measurements)
        print(f'Session startup: {loaded-start:.3f}s; parameter setup + simulation + parsing: '
              f'{simulated-loaded:.3f}s; Python measurement: {measured-simulated:.6f}s')
        print('raw:', session.raw_file)
    finally:
        ps.stop_session(session)
    return 0 if measurements['Delay_valid'] and measurements['Power'] >= 0 else 2


if __name__ == '__main__':
    raise SystemExit(main())
