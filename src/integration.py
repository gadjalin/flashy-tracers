from typing import Dict, List, Tuple, Type, Any, Optional
from contextlib import ExitStack
import sys
import queue
import threading

import numpy as np
from tqdm import tqdm

from .snap.snapshot import SnapshotProxy, Snapshot
from .eos import EosProxy


TQDM_FORMAT = '{desc:<5.5}{percentage:3.0f}%|{bar:20}{r_bar}'

_VELOCITY_FIELDS = ('velocity-x', 'velocity-y', 'velocity-z')

# Tracer integration status
_OK = 0
_LEFT_GRID = 1        # an evaluation point fell outside the grid (no block found)
_STEP_TOO_SMALL = 2   # the step size fell below the floating point resolution


def loader_thread(
    filenames: List[str],
    load_nu: bool,
    queue: queue.Queue,
    SnapshotCls: Snapshot,
    stop_event: Optional[threading.Event] = None
) -> None:
    with tqdm(total=len(filenames), bar_format=TQDM_FORMAT, file=sys.stdout) as pbar:
        for file in filenames:
            if stop_event is not None and stop_event.is_set():
                break
            snap = SnapshotCls(file, use_nu=load_nu)
            queue.put(snap)
            pbar.update()
    print(f'File loader: reached EOL')
    queue.put(None) # Sentinel


def _open_proxies(
    descs: List[Dict[str, Any]],
    exports: Dict[str, Any],
    stack: ExitStack
) -> Tuple[List[SnapshotProxy], Optional[EosProxy]]:
    proxies = []
    for desc in descs:
        proxy = exports['ProxyCls'](desc)
        stack.callback(proxy.close)
        proxies.append(proxy)

    eos = None
    if 'ejected' in exports['output_vars']:
        eos = EosProxy(exports['eos_desc'])
        stack.callback(eos.close)

    return proxies, eos


def batch_worker(
    batch: List[Tuple[int, np.ndarray]],
    start_desc: Dict[str, Any],
    end_desc: Dict[str, Any],
    exports: Dict[str, Any]
) -> List[Tuple[int, Optional[np.ndarray], Optional[np.void]]]:
    identifiers = [identifier for identifier, _ in batch]
    X0 = np.array([pos for _, pos in batch], dtype=float).T

    # This closes the proxies even in case of an exception
    with ExitStack() as stack:
        (start_proxy, end_proxy), eos = _open_proxies([start_desc, end_desc], exports, stack)

        X, status = integrate_batch(start_proxy, end_proxy, X0, exports)
        integrated = status == _OK
        states, valid = save_states(X[:, integrated], end_proxy, exports['output_vars'], eos)

        # Temperature for the MAX_TEMP stop
        if exports['max_temp'] is not None:
            temperature = end_proxy.get_quantities(('temperature',), X[:, integrated])[0][0]

    results = []
    j = 0
    for k, identifier in enumerate(identifiers):
        if status[k] != _OK:
            reason = 'tracer left the grid' if status[k] == _LEFT_GRID else 'step size too small'
            print(f'Tracer {identifier}: {reason} @ ({X[0, k]:.5e}, {X[1, k]:.5e}, {X[2, k]:.5e})')
            results.append((identifier, None, None))
            continue

        state, state_valid = states[j], valid[j]
        reached_max_temp = exports['max_temp'] is not None and temperature[j] > exports['max_temp']
        j += 1
        if not state_valid:
            print(f'Tracer {identifier}: interpolation failed @ ({X[0, k]:.5e}, {X[1, k]:.5e}, {X[2, k]:.5e})')
            results.append((identifier, None, None))
            continue

        end_pos = X[:, k].copy()
        # If reached MAX_TEMP stop integration for this tracer
        if reached_max_temp:
            print(f'Tracer {identifier}: reached maximum temperature')
            end_pos = None

        results.append((identifier, end_pos, state))

    sys.stdout.flush()
    return results


def batch_initial_state(
    batch: List[Tuple[int, np.ndarray]],
    desc: Dict[str, Any],
    exports: Dict[str, Any]
) -> List[Tuple[int, Optional[np.void]]]:
    identifiers = [identifier for identifier, _ in batch]
    X = np.array([pos for _, pos in batch], dtype=float).T

    with ExitStack() as stack:
        (proxy,), eos = _open_proxies([desc], exports, stack)
        states, valid = save_states(X, proxy, exports['output_vars'], eos)

    results = []
    for k, identifier in enumerate(identifiers):
        if not valid[k]:
            print(f'Tracer {identifier}: interpolation failed @ ({X[0, k]:.5e}, {X[1, k]:.5e}, {X[2, k]:.5e})')
            results.append((identifier, None))
        else:
            results.append((identifier, states[k]))

    sys.stdout.flush()
    return results


class _BatchVelocity:
    # Velocity at (t, X) for a batch of tracers or NaN if a point is outside the grid
    def __init__(self, start_snap: SnapshotProxy, end_snap: SnapshotProxy, n: int):
        self._start_snap = start_snap
        self._end_snap = end_snap
        self._t0 = start_snap.current_time
        self._t1 = end_snap.current_time
        self._dim = start_snap.dimensionality
        # Block of each tracer at its previous lookup
        self._start_hint = np.full(n, -1, dtype=np.int64)
        self._end_hint = np.full(n, -1, dtype=np.int64)

    def __call__(self, t: np.ndarray, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        v0, blocks = self._start_snap.get_quantities(_VELOCITY_FIELDS, X, self._start_hint[idx])
        if blocks is not None:
            self._start_hint[idx] = blocks
        v1, blocks = self._end_snap.get_quantities(_VELOCITY_FIELDS, X, self._end_hint[idx])
        if blocks is not None:
            self._end_hint[idx] = blocks

        # Linearly interpolate velocity
        v = v0 + (v1 - v0) * (t - self._t0)/(self._t1 - self._t0)

        # Exclude velz rotation in 1D and 2D
        v[self._dim:] = 0.0
        return v


# RK coefficients and step size control (from scipy)
_RK45_C = np.array([0, 1/5, 3/10, 4/5, 8/9, 1])
_RK45_A = np.array([
    [0, 0, 0, 0, 0],
    [1/5, 0, 0, 0, 0],
    [3/40, 9/40, 0, 0, 0],
    [44/45, -56/15, 32/9, 0, 0],
    [19372/6561, -25360/2187, 64448/6561, -212/729, 0],
    [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656]
])
_RK45_B = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84])
_RK45_E = np.array([-71/57600, 0, 71/16695, -71/1920, 17253/339200, -22/525, 1/40])
_RK45_SAFETY = 0.9
_RK45_MIN_FACTOR = 0.2
_RK45_MAX_FACTOR = 10.
_RK45_ERROR_EXPONENT = -1/5


def integrate_batch(
    start_snap: SnapshotProxy,
    end_snap: SnapshotProxy,
    X0: np.ndarray,
    exports: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    rtol, atol = exports['rtol'], exports['atol']
    max_step = exports['max_step']

    t0 = start_snap.current_time
    t1 = end_snap.current_time
    direction = np.sign(t1 - t0)

    N = X0.shape[1]
    velocity = _BatchVelocity(start_snap, end_snap, N)

    X = np.array(X0, dtype=float)
    t = np.full(N, float(t0))
    h_abs = np.full(N, float(exports['init_step']))
    status = np.full(N, _OK)
    rejected = np.zeros(N, dtype=bool) # previous attempt of the current step was rejected

    f = velocity(t, X, np.arange(N))
    status[~np.isfinite(f).all(axis=0)] = _LEFT_GRID
    active = (status == _OK) & (t != t1)

    while active.any():
        a = np.nonzero(active)[0]
        ta, Xa, fa = t[a], X[:, a], f[:, a]

        # Reject tracer if step size too small
        min_step = 10*np.abs(np.nextafter(ta, direction*np.inf) - ta)
        new_step = ~rejected[a]
        h = h_abs[a]
        h = np.where(new_step & (h > max_step), max_step, h)
        h = np.where(new_step & (h < min_step), min_step, h)
        too_small = ~new_step & (h < min_step)

        # Do not step past the end snapshot
        t_new = ta + direction*h
        t_new = np.where(direction*(t_new - t1) > 0, t1, t_new)
        step = t_new - ta
        h = np.abs(step)

        # Runge-Kutta stages
        K = np.empty((7, 3, a.size))
        K[0] = fa
        for s in range(1, 6):
            dX = np.tensordot(_RK45_A[s, :s], K[:s], axes=(0, 0))*step
            K[s] = velocity(ta + _RK45_C[s]*step, Xa + dX, a)
        X_new = Xa + step*np.tensordot(_RK45_B, K[:6], axes=(0, 0))
        f_new = velocity(t_new, X_new, a)
        K[6] = f_new
        left = ~np.isfinite(K).all(axis=(0, 1))

        # Error estimate
        scale = atol + np.maximum(np.abs(Xa), np.abs(X_new))*rtol
        error = np.tensordot(_RK45_E, K, axes=(0, 0))*step/scale
        with np.errstate(invalid='ignore'):
            error_norm = np.sqrt(np.sum(error**2, axis=0)/3)

        accepted = (error_norm < 1) & ~left & ~too_small
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = np.where(
                error_norm == 0,
                _RK45_MAX_FACTOR,
                np.minimum(_RK45_MAX_FACTOR, _RK45_SAFETY*error_norm**_RK45_ERROR_EXPONENT)
            )
            factor = np.where(rejected[a], np.minimum(1., factor), factor)
            factor_rejected = np.maximum(_RK45_MIN_FACTOR, _RK45_SAFETY*error_norm**_RK45_ERROR_EXPONENT)
        h_abs[a] = np.where(accepted, h*factor, h*factor_rejected)
        rejected[a] = ~accepted

        acc = a[accepted]
        t[acc] = t_new[accepted]
        X[:, acc] = X_new[:, accepted]
        f[:, acc] = f_new[:, accepted]

        status[a[left]] = _LEFT_GRID
        status[a[too_small & ~left]] = _STEP_TOO_SMALL
        active = (status == _OK) & (t != t1)

    return X, status


def save_states(
    X: np.ndarray,
    snap: SnapshotProxy,
    output_vars: List[str],
    eos: Optional[EosProxy] = None
) -> Tuple[np.ndarray, np.ndarray]:
    N = X.shape[1]
    dtype = [(var, float) for var in output_vars]
    states = np.zeros(N, dtype=dtype)
    valid = np.ones(N, dtype=bool)
    if N == 0:
        return states, valid

    if 'ejected' in output_vars and eos is None:
        raise ValueError("The EoS is required to output 'ejected'")

    # Treat special variables
    batch_vars = []
    for var in output_vars:
        if var == 'time':
            states[var] = snap.current_time
        elif var == 'x':
            states[var] = X[0]/1e5 # cm to km
        elif var == 'y':
            states[var] = X[1]/1e5 # cm to km
        elif var == 'z':
            states[var] = X[2]/1e5 # cm to km
        elif var == 'r':
            states[var] = np.sqrt(X[0]**2 + X[1]**2 + X[2]**2)/1e5 # cm to km
        elif var == 'ejected':
            unbound, found = is_unbound(X, snap, eos)
            states[var] = np.where(unbound, 1, 0)
            valid &= found
        else:
            batch_vars.append(var)

    # Default unavailable variables (if neutrinos are not loaded) to 0
    snap_vars = [var for var in batch_vars if var in snap]

    # Remaining variables can be batched together
    if snap_vars:
        q, _ = snap.get_quantities(snap_vars, X)
        valid &= np.isfinite(q).all(axis=0)
        for i, var in enumerate(snap_vars):
            if var == 'temperature':
                states[var] = q[i]/1e9 # K to GK
            else:
                states[var] = q[i]

    return states, valid


def is_unbound(X: np.ndarray, snap: SnapshotProxy, eos: EosProxy) -> Tuple[np.ndarray, np.ndarray]:
    var = [
        'density', 'electron fraction',
        'velocity-x', 'velocity-y', 'velocity-z',
        'energy', 'gravitational potential'
    ]
    cell, _ = snap.get_quantities(var, X)
    found = np.isfinite(cell).all(axis=0)
    unbound = np.zeros(X.shape[1], dtype=bool)
    if not found.any():
        return unbound, found

    cell = cell[:, found]
    pos = X[:, found]
    xrho = cell[var.index('density')]
    xtemp = np.full_like(xrho, eos.minimum_temperature)
    xye = cell[var.index('electron fraction')]

    coldenergydensity = eos.nuc_eos_zone(xrho, xtemp, xye)['logenergy']

    r = np.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
    vrad = (pos[0]*cell[var.index('velocity-x')] + pos[1]*cell[var.index('velocity-y')] + pos[2]*cell[var.index('velocity-z')]) / r
    xener = cell[var.index('energy')]
    xgpot = cell[var.index('gravitational potential')]

    coldenergy = (10**(coldenergydensity) - eos.energy_shift)*xrho
    dener = (xener - eos.energy_shift)*xrho
    dgrav = xgpot*xrho
    detot = dener + dgrav - coldenergy
    unbound[found] = (detot > 0.0) & (vrad > 0.0)
    return unbound, found

