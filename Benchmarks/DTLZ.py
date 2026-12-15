import numpy as np
import time
import os
from pymoo.problems import get_problem
from pymoo.problems.many.wfg import WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9 
from find_target import find_target

class DTLZ_noise():

    def __init__(self, yaml_file="dtlz3.yaml", n_var=30, n_obj=6, alpha=10, scale=0.0, n_corners=1000, seed=0, parallel=True, ref_dir=None, output_offset=250.0, output_noise_strength=0.5):
        if not np.isfinite(output_offset) or output_offset <= 0:
            raise ValueError("output_offset must be finite and positive")
        if not np.isfinite(output_noise_strength) or output_noise_strength < 0:
            raise ValueError("output noise strength must be finite and nonnegative")
        self.output_offset = output_offset
        self.output_noise_strength = output_noise_strength
        self.name = yaml_file.split(".")[0]
        # Held-out evaluation uses the same objective with an independent noise stream.
        heldout = self.name.endswith("_heldout")
        problem_name = self.name.removesuffix("_heldout")
        self.n_var = n_var
        self.n_obj = n_obj
        self.problem = get_problem(problem_name, n_var=n_var, n_obj=n_obj, alpha=alpha)
        self.nadir_point = np.array([2000.]*self.n_obj)
        self.upper_point = np.array([8000.]*self.n_obj)
        #self.problem = get_problem('dtlz_ack', n_var=n_var, n_obj=n_obj, alpha=alpha)
        #self.nadir_point = np.array([20.]*self.n_obj)
        #self.upper_point = np.array([100.]*self.n_obj)
        #self.problem = get_problem('dtlz_rosen', n_var=n_var, n_obj=n_obj, alpha=alpha)
        #self.nadir_point = np.array([1000.]*self.n_obj)
        #self.upper_point = np.array([5000.]*self.n_obj)
        #self.problem = WFG4(n_var=30, n_obj=6, k=10)
        
        self.prec_params = np.array([6]*self.n_var)

        #self.nadir_point = np.array([3*i for i in range(1, self.n_obj+1)]).astype(np.float32)
        #self.nadir_point = np.array([1,1,2,4,8,16]).astype(np.float32)
        #self.ideal_point = np.array([3.] + [0.]*(self.n_obj-1))
        #self.nadir_point = np.array([3*i for i in range(1, self.n_obj+1)]).astype(np.float32)
        #self.upper_point = np.array([5*i for i in range(1, self.n_obj+1)]).astype(np.float32)
        self.ideal_point = np.array([200.]*self.n_obj)
        print("!!!", self.nadir_point)
        print("!!!", self.ideal_point)
        self.zero_point = np.zeros_like(self.ideal_point)

        self.ref_dir = ref_dir
        self.parallel = parallel
            

        self.n_corners = n_corners 
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]) if heldout else seed)
        self.scale = scale
        self.noises = rng.normal(loc=0, scale=self.scale, size=(self.n_corners, self.n_var))
        # Fixed, independent standard-normal output draws for reproducible corners.
        self.output_noises = rng.normal(size=(self.n_corners, self.n_obj))
        
    #def transform(self, cur_params_01):
    #    xs = []
    #    for x_01, xu in zip(cur_params_01, self.problem.xu):
    #        x = x_01 * xu
    #        xs.append(x)
    #    return np.array(xs)

    def update(self, cur_params_01, corner=0):
        """Evaluate input noise followed by zero-mean additive Gaussian noise.

        For input-perturbed objectives u, use std = c * abs(u + a - 200).
        Defaults are a=250 and c=0.5, so u=0 gives mean 250 and std 25.
        Return raw, unclipped outputs,
        including negative values produced by the Gaussian noise.
        """
        cur_params = np.asarray(cur_params_01, dtype=float).reshape(-1)
        if corner >= 0:
            input_noise = self.noises[corner][None, :]
            output_noise = self.output_noises[corner][None, :]
        else:
            input_noise = self.noises
            output_noise = self.output_noises

        noisy_params = np.clip(cur_params + input_noise, 0, 1)
        for i, precision in enumerate(self.prec_params):
            noisy_params[:, i] = np.round(noisy_params[:, i], int(precision))
        specs = self.problem.evaluate(noisy_params)
        shifted_specs = specs + self.output_offset
        output_std = self.output_noise_strength * np.abs(shifted_specs - 200.0)
        return shifted_specs + output_std * output_noise


    def evaluate(self, cur_params_01, corner=0):
        #print("cur_params_01: ", cur_params_01)
        if len(cur_params_01.shape) > 1:
            cur_params_01 = cur_params_01.flatten()
        cur_specs = self.update(cur_params_01, corner=corner)
        #print("cur_specs: ", cur_specs, flush=True)
        if corner < 0:
            #time.sleep(self.n_corners)
            return cur_specs
        else:
            #time.sleep(1)
            return cur_specs[0]

    def clip(self, specs):# assuming mini is True
        return np.clip(specs, self.ideal_point, None)

    def __call__(self, cur_params_01, index=0, corner=-1, scalar=True):# assuming mini is True
        np.random.seed(int(time.time() * 1e6 + os.getpid()) % 2**32)
        corner = np.random.choice(list(range(self.n_corners)))
        if len(cur_params_01.shape) > 1:
            cur_params_01 = cur_params_01[0]
        cur_specs = self.update(cur_params_01, corner=corner)
        #print("corner: ", corner)
        #print("cur_specs: ", cur_specs)

        if scalar:
            return self.get_scalar(cur_specs[0])
        else:
            return cur_specs[0]

    def get_scalar(self, spec):# assuming mini is True
        # Get val according to the ideal, nadir, ref_dir and worst_spec
        assert self.ref_dir is not None
        #print("spec: ", spec)
        weights = np.array(self.ref_dir)
        weights = weights / np.sqrt(np.sum(weights**2))
        #print("weights: ", weights)
        F = (spec - self.ideal_point) / (self.nadir_point - self.ideal_point)
        F = np.clip(F, self.zero_point, None)
        #print("F: ", F)
        d1 = np.dot(F - self.zero_point, weights)
        temp_point = self.zero_point + d1 * weights
        d2 = np.sqrt(np.sum((F - temp_point)**2))
        val = d1 + d2
        print(f"d1: {d1}, d2: {d2}, val: {val}")
        return val

if __name__ == "__main__":
    ckt = DTLZ_noise(yaml_file='dtlz3.yaml', scale=0.0)
    n_var = ckt.n_var
    cur_params_01 = np.array([0.1] * n_var)
    cur_params_01 = np.array([2.73587938e-1, 8.96549326e-05, 4.85129160e-1, 2.39767195e-1,
    6.16414336e-1, 1.45090272e-1, 6.26561551e-1, 3.81021125e-1,
    7.61497013e-1, 4.21665315e-1, 7.17585745e-1, 6.79015637e-1,
    6.41389176e-1, 4.66803929e-1, 2.54034787e-1, 9.00208714e-1,
    3.95963289e-1, 8.12227259e-1, 6.28236006e-1, 5.67353411e-1,
    1.46071151e-2, 1.55026918e-1, 3.33407553e-1, 5.94439158e-1,
    9.78102199e-1, 6.79983723e-1, 9.19640450e-2, 4.30558943e-1,
    1.37310690e-1, 2.89167331e-1])
    #cur_params_01 = np.array([0.        , 0.5       , 0.41602337, 0.43502218, 0.        ,
    #0.        , 0.        , 0.        , 0.        , 0.        ,
    #0.5       , 0.        , 0.        , 0.        , 0.        ,
    #0.        , 0.3453157 , 0.        , 0.        , 0.        ,
    #0.5       , 0.        , 0.        , 0.        , 0.36782968,
    #0.        , 0.        , 0.        , 0.429044  , 0.        ])

    #cur_params_01 = np.array([1.,       0.,      0.005705, 0.,       0.05308,  0.,  0.022047, 0.046873,
    # 0.,       0.031788, 0.689399, 0.967628, 0.,       0.,      0.649125, 0.,
    #  0.660865, 0.957635, 0.,       0.001807, 0.,       0.,       0.,       0.,
    #cur_params_01 = np.array([0.45619148, 0.44165653, 0.44070917, 0.2295509 , 0.7       ,
    #   0.23102818, 0.        , 0.        , 0.        , 0.07156216,
    #   0.        , 0.2963787 , 0.        , 0.31622016, 0.        ,
    #   0.02046302, 0.11871028, 0.        , 0.06228162, 0.        ,
    #   0.01586624, 0.        , 0.        , 0.7       , 0.08478502,
    #   0.        , 0.28544104, 0.        , 0.        , 0.42454582])
    #cur_params_01 = np.array([0.        , 1.        , 0.8637917 , 0.79453737, 0.        , 
    # 0.16729094, 0.        , 0.        , 0.        , 0.        , 
    # 0.98918444, 0.01656643, 0.        , 0.        , 0.        , 
    # 0.2       , 0.89349663, 0.        , 0.        , 0.        , 
    # 1.        , 0.        , 0.        , 0.        , 1.        , 
    # 0.        , 0.        , 0.00109744, 1.        , 0.        ],)

    full_cur_specs = ckt.evaluate(cur_params_01, corner=-1)
    #np.savetxt("dtlz0.txt", full_cur_specs)
    cur_spec = np.mean(full_cur_specs, axis=0)
    corner_norm_std = np.std(full_cur_specs, axis=0)
    print("cur_specs", full_cur_specs)
    print("cur_spec", cur_spec)
    print("corner_norm_std", corner_norm_std)
    cur_mean = np.median(full_cur_specs, axis=0, keepdims=True)
    print("cur_spec median", cur_mean)
    cur_std = 1.4826 * np.median(np.abs(full_cur_specs-cur_mean), axis=0)
    print("cur_spec std", cur_std)
    print("worst_F:", cur_mean[0] + 1.5 * cur_std)
    a, b = find_target(full_cur_specs, ckt.nadir_point, ckt.ideal_point)
    print("perform:", a)
    print("pass rate:", b)
    #specs_noise = ckt(cur_params_01)
    #print("specs_noise", specs_noise)
