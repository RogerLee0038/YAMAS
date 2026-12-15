import numpy as np
import os
import sys
sys.path.append(os.getenv("A2WARE_HOME") + "/Auxi")
import adc_eval
import pyspectre.functional as ps
import shutil
import time

def first_cross(xs, ys, th=0, direc='fall'):
    find_flag = True
    if direc == 'fall':
        try:
            ib = ys[(ys.shift(1) > th) & (ys <= th)].index[0]
            ia = ib - 1
        except Exception as e:
            #print(ys[:20])
            #print(ys[-20:])
            print(direc, th)
            print("in first_cross", repr(e), flush=True)
            find_flag = False
    elif direc == 'rise':
        try:
            ib = ys[(ys.shift(1) < th) & (ys >= th)].index[0]
            ia = ib - 1
        except Exception as e:
            #print(ys[:20])
            #print(ys[-20:])
            print(direc, th)
            print("in first_cross", repr(e), flush=True)
            find_flag = False
    else:
        raise NotImplementedError("The 'direc' flag must be 'fall' or 'rise'")
    if find_flag:
        xa = xs[ia]
        xb = xs[ib]
        ya = ys[ia]
        yb = ys[ib]
        #ya + (p - xa) / (xb - xa) * (yb - ya) = th
        return (th - ya) / (yb - ya) * (xb - xa) + xa, ib
    else:
        return 'fail', None

# Com timing constants match com.scs/com.mdl: 100 MHz, 10 ns warm-up,
# 0.4-period deadline and 2 ps pre-clock check. VDD comes from param_dict.
def com_trim(t, y, start, stop):
    """Clip piecewise-linear data, interpolating both interval endpoints."""
    if not t[0] <= start < stop <= t[-1]:
        raise ValueError(f'Measurement interval [{start}, {stop}] outside waveform')
    inside = (t > start) & (t < stop)
    return (np.r_[start, t[inside], stop],
            np.r_[np.interp(start, t, y), y[inside], np.interp(stop, t, y)])


def measure_bs_power(frame, vdd, start=128e-9, stop=2688e-9):
    """V1BS supply power in W over 128 sample periods, excluding startup.

    Timing matches BS.scs: 20 ns sample period and 128 ns settling time.
    Ideal input/clock source power is not included.
    """
    t = np.asarray(frame['time'], dtype=float)
    current = np.asarray(frame['V1BS:p'], dtype=float)
    if (len(t) < 2 or current.shape != t.shape
            or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or not np.all(np.isfinite(current))
            or not np.isfinite(vdd) or vdd <= 0):
        raise ValueError('Invalid BS supply waveform or voltage')
    tx, iy = com_trim(t, current, start, stop)
    charge = np.sum(0.5 * (iy[:-1] + iy[1:]) * np.diff(tx))
    return float(-vdd * charge / (stop - start))


def measure_sh_power(frame, dc_frame, vdd):
    """SH supply average minus bias DC power, in W (189..5309 ns)."""
    t = np.asarray(frame['time'], dtype=float)
    current = np.asarray(frame['V0:p'], dtype=float)
    bias_current = float(dc_frame['I0.I4:1'].iloc[0])
    if (len(t) < 2 or current.shape != t.shape
            or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or not np.all(np.isfinite(current)) or not np.isfinite(bias_current)
            or not np.isfinite(vdd) or vdd <= 0):
        raise ValueError('Invalid SH supply/bias waveform or voltage')
    # 256 complete 20 ns periods after startup, matching the FFT window.
    start, stop = 189e-9, 5309e-9
    tx, iy = com_trim(t, current, start, stop)
    charge = np.sum(0.5 * (iy[:-1] + iy[1:]) * np.diff(tx))
    # V0 current enters the source; I0.I4:1 enters the bias subcircuit.
    return float(-vdd * charge / (stop - start) - vdd * bias_current)


def com_crossings(t, y, threshold, direction):
    if direction == 'rise':
        indices = np.flatnonzero((y[:-1] < threshold) & (y[1:] >= threshold))
    elif direction == 'fall':
        indices = np.flatnonzero((y[:-1] > threshold) & (y[1:] <= threshold))
    else:
        raise ValueError(direction)
    return (t[indices] + (threshold - y[indices]) *
            (t[indices + 1] - t[indices]) / (y[indices + 1] - y[indices]))


def measure_com(results, vdd, period=10e-9, measure_start=10e-9):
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
    cpp = float(dc[0]['I9.I0.I0.NM2:cgg'].iloc[0])
    if not np.isfinite(cpp) or cpp <= 0:
        raise ValueError('Invalid DC Cpp')
    stop = measure_start + 2 * period
    tx, current = com_trim(t, signals['V0:p'], measure_start, stop)
    power = -vdd * np.sum((current[:-1] + current[1:]) * np.diff(tx) * 0.5) / (2 * period)
    result = dict(Power=float(power), Cpp=cpp, Delay=-1.0, Delay_valid=0,
                  delay_first=-1.0, delay_second=-1.0, failure_reason='')
    tx, clock = com_trim(t, signals['clk'], measure_start, stop)
    edges = com_crossings(tx, clock, vdd / 2, 'rise')
    if len(edges) < 2:
        result['failure_reason'] = 'Fewer than two rising clock edges'
        return result
    c1, c2 = edges[:2]
    end1, end2 = c1 + 0.4 * period, c2 + 0.4 * period
    def at(signal, when):
        if not t[0] <= when <= t[-1]:
            raise ValueError('Decision check outside waveform')
        return np.interp(when, t, signals[signal])
    checks = [at('net03', end1) < 0, at('net03', end2) > 0]
    for when, high, low in [(c1-2e-12, 'net8', 'net011'),
                            (end1, 'net011', 'net8'),
                            (c2-2e-12, 'net011', 'net8'),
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
            tx, y = com_trim(t, signals[signal], clock, end)
            hits = com_crossings(tx, y, vdd / 2, direction)
            if not len(hits):
                result['failure_reason'] = f'Missing {signal} {direction} crossing'
                return result
            times.append(hits[0])
        delays.append(float(max(times) - clock))
    result.update(delay_first=delays[0], delay_second=delays[1])
    if all(0 <= d < 0.4 * period for d in delays):
        result.update(Delay=max(delays), Delay_valid=1)
    else:
        result['failure_reason'] = 'Decision delay outside allowed interval'
    return result


class run_spectre:

    def __init__(self, path=None, netlist='GBO_auxi3/GBO_ideal.scs', *args, **kwargs):
        print("init run_spectre")
        if path is None:
            self.path = os.getenv("A2WARE_HOME") + "/Baselines/PPAAS/eval_engines/ngspice/ngspice_inputs/netlist"
        else:
            self.path = path
        self.netlist = netlist
        print("path to netlist:", self.path + "/"+ self.netlist, flush=True)

        self.reset_cnt = 100
        self.cnt = 0
        self.session = None
        self.reset_session()

    def reset_session(self):
        print("reset run_spectre")
        if self.session is not None:
            ps.stop_session(self.session)
        self.session  = ps.start_session(self.path + "/" + self.netlist, includes=None, timeout=300, additional_spectre_args=["+aps"])
        #self.session  = ps.start_session(self.path + "/" + self.netlist, log_path=f"{os.getenv('A2WARE_HOME')}/Benchmarks/run_spectre.log",includes=None, timeout=300, additional_spectre_args=["+aps"])
        analyses = ps.list_analyses(self.session)
        print("analyses:", analyses, flush=True)

    def __call__(self, fpath):
        self.cnt += 1
        if self.cnt >= self.reset_cnt:
            if os.path.exists(self.session.raw_file):
                print("remove", self.session.raw_file,flush=True)
                os.remove(self.session.raw_file)
            if os.path.exists(self.session.raw_file+".psf"):
                print("remove", self.session.raw_file+".psf",flush=True)
                shutil.rmtree(self.session.raw_file+".psf")
            if os.path.exists(self.session.raw_file[:-4]):
                print("remove", self.session.raw_file[:-4],flush=True)
                shutil.rmtree(self.session.raw_file[:-4])
            if os.path.exists(self.session.raw_file[:-4]+".log"):
                print("remove", self.session.raw_file[:-4]+".log",flush=True)
                os.remove(self.session.raw_file[:-4]+".log")
            self.cnt = 0
            self.reset_session()

        with open(fpath, 'r') as handler:
            lines = handler.readlines()
        #print("fpath:", fpath)
        #print("lines:", lines, flush=True)
        param_dict = {}
        for line in lines:
            if line.startswith(".param"): # Include monteSeed
                temp_str = line.strip().split()[-1]
                x_name, x_str = temp_str.split("=")
                param_dict[x_name] = float(x_str)

        # Set netlist parameters
        #print("param_dict:", param_dict, flush=True)
        start_time = time.time()
        # With sampling=lds, mc1.seed does not choose the Monte Carlo point;
        # firstrun does.  Keep monteSeed as a circuit parameter and do not
        # override the analysis seed.
        if not ps.set_parameters_compound(
                self.session, param_dict, ignore_missing=True):
            self.reset_session()
            raise RuntimeError(
                f"Failed to set parameters for {self.session.net_file}")
        end_time = time.time()
        print("set parameter time:", end_time-start_time)
        # Simulate
        try:
            start_time = time.time()
            #results  = ps.run_all(self.session)
            results  = ps.run_analysis(self.session, "mc1")
            end_time = time.time()
            print("run analysis time:", end_time-start_time, flush=True)

            #start_time = time.time()
            #open(self.session.raw_file, "wb").close()
            #end_time = time.time()
            #print("clear raw time", end_time-start_time, flush=True)
        except Exception as e:
            print(repr(e))
            print("set results to []", flush=True)
            results = []
        #print("results:", results, flush=True)

        # Measure
        if "GBO" in self.netlist:
            if len(results):
                results_list = list(results.values())
                dc_results = results_list[0]
                ac_results = results_list[1]
                tran_results = results_list[2]

                power = dc_results["I13:1"][0] * 2.5
                #print("power:", power)

                gains = 20 * np.log10(np.abs(ac_results["VOUTD"]))
                phases = np.angle(ac_results["VOUTD"])
                phases = np.degrees(np.unwrap(phases))
                #print("phases unwrapped deg")
                #print(phases[:20])
                #print(phases[-20:])
                freqs = np.abs(ac_results["freq"])
                index_1 = (freqs - 1.).abs().idxmin()
                gain = gains[index_1]
                #print("first 10 gains:", gains[:10])
                #print("last 10 gains:", gains[-10:])
                gbw, index_2 = first_cross(freqs, gains)
                #print("gbw:", gbw)
                #print("index_2:", index_2)
                if index_2 is not None:
                    pmt = phases[index_2-1] + (gbw - freqs[index_2-1]) / (freqs[index_2] - freqs[index_2-1]) * (phases[index_2] - phases[index_2-1])
                    pm0 = phases[0]
                    pm = 180 - (pm0 - pmt)
                    print(pm0)
                    print(pmt)
                    print(pm,flush=True)
                else:
                    pm = 'fail'
                #print("gain:", gain)
                #print("gbw:", gbw)
                #print("pm:", pm)
                #plt.plot(freqs, gains)
                #plt.xscale("log")
                #plt.show()

                vouts = tran_results["VOUTD"]
                ts = tran_results["time"]
                t1, i1 = first_cross(ts.copy(), vouts, th=-1, direc='rise')
                t2, i2 = first_cross(ts.copy(), vouts, th=1, direc='rise')
                t3, i3 = first_cross(ts.copy(), vouts, th=1, direc='fall')
                t4, i4 = first_cross(ts.copy(), vouts, th=-1, direc='fall')
                if (i1 is not None) and (i2 is not None):
                    srr = 2e-6 / (t2 - t1)
                else:
                    srr = 'fail'
                if (i3 is not None) and (i4 is not None):
                    srf = 2e-6 / (t4 - t3)
                else:
                    srf = 'fail'

                if srr == 'fail' or srf == 'fail':
                    sr = 'fail'
                else:
                    sr = (srr + srf) / 2
                #print("srr:", srr)
                #print("srf:", srf)
            else:
                power = 'fail'
                gain = 'fail'
                gbw = 'fail'
                pm = 'fail'
                sr = 'fail'
            result_path = "/".join(fpath.split('/')[:-1])
            if not os.path.exists(result_path):
                print("result_path not exist, makedirs", flush=True)
                os.makedirs(result_path, exist_ok=True)
            # outdir = self.session.raw_file.split(".")[0]
            # if os.path.exists(outdir+"/spectre.dc"):
            #     shutil.copy(outdir+"/spectre.dc", result_path+"/spectre.dc")
            with open(result_path+"/result", 'w') as handler:
                print(f"power = {power}", file=handler)
                print(f"gain = {gain}", file=handler)
                print(f"gbw = {gbw}", file=handler)
                print(f"pm = {pm}", file=handler)
                print(f"sr = {sr}", file=handler)
        elif "BS" in self.netlist:
            power = sinad = sfdr = 'fail'
            if len(results):
                results_list = list(results.values())
                tran_results = results_list[0]

                try:
                    power = measure_bs_power(tran_results, param_dict['par_vdd'])
                except (KeyError, ValueError, TypeError) as exc:
                    print("BS power measurement failed:", repr(exc), flush=True)
                print("power:", power)

                outs = tran_results["out"]
                ts = tran_results["time"]
                numPoints = 128
                tsample = 20e-9
                analogs = []
                for i in range(numPoints):
                    timePoint = 128e-9 + tsample * i
                    #index = ts[ts==timePoint].index
                    index = (ts - timePoint).abs().idxmin()
                    #print("timePoint:", timePoint, flush=True)
                    #print("timeSample:", ts[index], flush=True)
                    #print("index:", index, flush=True)
                    v_val = outs[index]
                    analogs.append(v_val)
                _, _, stats = adc_eval.spectrum.analyze(
                    analogs,
                    numPoints,
                    fs=1 / tsample,
                    harmonics=10,
                    window='blackman',
                    leak=2,
                    remove_dc=True,
                    no_plot=True,
                    yaxis="power",
                    single_sided=True,
                    fscale="MHz",
                )
                sinad = stats['sndr']['dBc']
                sfdr = stats['sfdr']['dBc']
                print("sinad:", sinad)

            result_path = os.path.dirname(os.path.abspath(fpath))
            with open(os.path.join(result_path, "result"), 'w') as handler:
                print(f"power = {power}", file=handler)
                print(f"sinad = {sinad}", file=handler)
                print(f"sfdr = {sfdr}", file=handler)

        elif "SH" in self.netlist:
            if len(results):
                results_list = list(results.values())
                dc_results = results_list[0]
                tran_results = results_list[1]

                try:
                    zpower = measure_sh_power(tran_results, dc_results, param_dict['par_vdd'])
                except (KeyError, ValueError, TypeError, IndexError) as exc:
                    zpower = 'fail'
                    print("SH power measurement failed:", repr(exc), flush=True)
                print("zpower:", zpower)

                outs = tran_results["VOUT1"] - tran_results["VOUT2"]
                ts = tran_results["time"]
                numPoints = 256
                tsample = 20e-9
                analogs = []
                for i in range(numPoints):
                    timePoint = 189e-9 + tsample * i
                    #index = ts[ts==timePoint].index
                    index = (ts - timePoint).abs().idxmin()
                    #print("timePoint:", timePoint, flush=True)
                    #print("timeSample:", ts[index], flush=True)
                    #print("index:", index, flush=True)
                    v_val = outs[index]
                    analogs.append(v_val)
                _, _, stats = adc_eval.spectrum.analyze( 
                                analogs, 
                                numPoints, 
                                fs = 1/tsample,
                                #dr = 1,
                                harmonics = 10, 
                                leak = 2,
                                window = 'blackman',
                                no_plot = True,
                                yaxis = 'power',
                                single_sided = True,
                                fscale = "MHz"
                              )
                zsinad = stats['sndr']['dBc']
                zsfdr = stats['sfdr']['dBc']
                #enob_py=stats['enob']['bits']
                print("zsinad:", zsinad)
                print("zsfdr", zsfdr)
                #print("enob_py:", enob_py, flush=True)
            else:
                zpower = 'fail'
                zsinad = 'fail'
                zsfdr = 'fail'
            result_path = "/".join(fpath.split('/')[:-1])
            if not os.path.exists(result_path):
                print("result_path not exist, makedirs", flush=True)
                os.makedirs(result_path, exist_ok=True)
            with open(result_path+"/result", 'w') as handler:
                print(f"zpower = {zpower}", file=handler)
                print(f"zsinad = {zsinad}", file=handler)
                print(f"zsfdr = {zsfdr}", file=handler)
        elif "PreAmp" in self.netlist:
            if len(results) == 3:
                results_list = list(results.values())
                dc_results = results_list[0]
                ac_results = results_list[1]
                noise_results = results_list[2]

                vos = np.abs(dc_results["back1"][0] - dc_results["back2"][0])
                power = - dc_results["V0:p"][0] * param_dict["par_vdd"]
                #print("power:", power)

                vout_diff = ac_results["net05"] - ac_results["net04"]
                gains = 20 * np.log10(np.abs(vout_diff))
                freqs = np.abs(ac_results["freq"])
                index_1 = (freqs - 1.).abs().idxmin()
                gain = gains[index_1]
                gbw, index_2 = first_cross(freqs, gains)
                #print("gain:", gain)
                #print("gbw:", gbw)
                #print("pm:", pm)
                #plt.plot(freqs, gains)
                #plt.xscale("log")
                #plt.show()

                vouts = noise_results
                noise_psd = np.asarray(noise_results["in"], dtype=float) ** 2
                noise_freq = np.asarray(noise_results["freq"], dtype=float)
                irn = np.sqrt(np.sum(0.5 * (noise_psd[:-1] + noise_psd[1:])
                                     * np.diff(noise_freq)))
            else:
                vos = 'fail'
                power = 'fail'
                gain = 'fail'
                gbw = 'fail'
                irn = 'fail'
            result_path = "/".join(fpath.split('/')[:-1])
            if not os.path.exists(result_path):
                print("result_path not exist, makedirs", flush=True)
                os.makedirs(result_path, exist_ok=True)
            with open(result_path+"/result", 'w') as handler:
                print(f"vos = {vos}", file=handler)
                print(f"power = {power}", file=handler)
                print(f"gain = {gain}", file=handler)
                print(f"gbw = {gbw}", file=handler)
                print(f"irn = {irn}", file=handler)
        elif "Com" in self.netlist and "PreCom" not in self.netlist:
            power = delay = cpp = 'fail'
            if len(results):
                try:
                    measurements = measure_com(results, param_dict['par_vdd'])
                    if np.isfinite(measurements['Power']) and measurements['Power'] >= 0:
                        power = measurements['Power']
                    cpp = measurements['Cpp']
                    if measurements['Delay_valid']:
                        delay = measurements['Delay']
                    else:
                        print("Com measurement:", measurements['failure_reason'], flush=True)
                except (KeyError, ValueError, IndexError, TypeError) as e:
                    print("Com measurement failed:", repr(e), flush=True)
            result_path = os.path.dirname(os.path.abspath(fpath))
            with open(os.path.join(result_path, "result"), 'w') as handler:
                print(f"power = {power}", file=handler)
                print(f"delay = {delay}", file=handler)
                print(f"cpp = {cpp}", file=handler)
        else:
            raise NotImplementedError()

        return "done"

    def close(self):
        ps.stop_session(self.session)
                
