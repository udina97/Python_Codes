#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 16:13:56 2026

@author: u1450851
"""

#%%Import libraries
import os
import numpy as np
import pandas as pd
import copy
import matplotlib.pyplot as plt
import xarray as xr

os.chdir('/uufs/chpc.utah.edu/common/home/u1450851/Python_Codes/functions/')

from functions import wnode2uvpnode, uvpnode2wnode
from read_checkpoint_SC import read_checkpoint,read_checkpoint_aniso, read_checkpoint_sfc, read_checkpoint_sfc_L, read_checkpoint_mom, read_checkpoint_tke
from Anisotropy_Functions import ColorAnisotropy, Anisotropy
from scipy.stats import gaussian_kde
cmap = ColorAnisotropy()
import pyvista as pv
from pyvistaqt import BackgroundPlotter

from loadData import load_momentum

def vertical_derivative(f, dz, grid="uvp", *, bottom=True, top=True):
    """
    Compute the LES vertical derivative of a 3D field.

    Parameters
    ----------
    f : array_like, shape (nx, ny, nz_local + 2)
        Field including one halo level on each end of the vertical axis.
        The vertical axis is the last axis.
    dz : float
        Uniform vertical grid spacing.
    grid : {"uvp", "w"}
        Grid on which f is defined. The derivative is returned on the
        other staggered grid.
    bottom, top : bool
        Whether this array includes the global bottom and top boundaries.
        Set these to False at internal boundaries between subdomains.

    Returns
    -------
    dfdz : ndarray
        Same shape as f. Entries the Fortran routine leaves undefined
        are set to NaN.
    """
    f = np.asarray(f)

    if f.ndim != 3 or f.shape[2] < 3:
        raise ValueError("f must be 3D with at least one level and two halos")
    if not np.isfinite(dz) or dz <= 0:
        raise ValueError("dz must be finite and positive")

    dfdz = np.full(f.shape, np.nan, dtype=np.result_type(f.dtype, np.float64))

    if grid == "uvp":
        # Fortran k = 1 ... nz_local + 1; output is on w nodes.
        dfdz[:, :, 1:] = (f[:, :, 1:] - f[:, :, :-1]) / dz
    elif grid == "w":
        # Fortran k = 0 ... nz_local; output is on uvp nodes.
        dfdz[:, :, :-1] = (f[:, :, 1:] - f[:, :, :-1]) / dz
        if bottom:
            dfdz[:, :, 0] = -1.23456789e20  # Fortran's BOGUS
        if top:
            dfdz[:, :, -1] = 0.0
    else:
        raise ValueError("grid must be 'uvp' or 'w'")

    return dfdz

#%%Simulation parameters

nx = 64
ny = 64
nz = 64

lx = 2000*np.pi
ly = 2000*np.pi
lz = 2048 #1000

dx = lx/nx
dy = ly/ny
dz = lz/nz

zi = 2048 #1000
# zbl = 1099
uscale = 1
# wstar = 2.05
Tscale = 300
# qstar = 0.24
x = np.arange(0,nx)*dx
y = np.arange(0,ny)*dy
z_uvp = np.arange(0,nz)*dz + dz/2
z_w = np.arange(0,nz)*dz

#%%Data path and simulations

path = '/scratch/general/nfs1/u1450851/LES_Sims/'
sims = ['H_1_64','H_4_64','H_9_64','P_1_64','P_4_64','P_9_64']
simsA = ['H_1_64_A','H_4_64_A','H_9_64_A','P_1_64_A','P_4_64_A','P_9_64_A']

step = 216000
time_ext = '60min'
bools = [False,False]
c = ['lightcoral','firebrick','red','lightgreen','limegreen','green']

# %%Spectral analysis functions

def RadialPowerSpectra(var_snap, zref, Nx, Ny, dx, dy):
    # This function computes the radial power spectra of a 2D field.
    # It takes no arguments and returns the radial wavenumber and the corresponding power spectrum.

    var_prime = var_snap - np.mean(var_snap, axis=(0, 1))  # Example for u component; adjust as needed for v, w, T

    # Compute the 2D FFT of the variable at the reference height (z = 10dz):
    signal = np.squeeze(var_prime[:,:,zref])
    fft_signal = np.fft.fft2(signal,s=(Nx,Ny),norm='forward') #Here, the nyquist frequency is at the center of the array.

    # Shift the zero-frequency component to the center of the spectrum:
    shifted_fft = np.fft.fftshift(fft_signal)
    PSD = np.abs(shifted_fft*np.conj(shifted_fft))

    # Compute the wavelengths corresponding to the FFT frequencies in both x and y directions:    
    kx = np.fft.fftfreq(signal.shape[0], d=dx) #This is the Wavenumber vector in the x-direction. We only need to keep the positive frequencies (first half), since the negative frequencies are redundant for real-valued signals.
    ky = np.fft.fftfreq(signal.shape[1], d=dy) #This is the Wavenumber vector in the y-direction. We only need to keep the positive frequencies, since the negative frequencies are redundant for real-valued signals.

    # Keep the PSD and frequency/wavelength grid the same size and ordering
    shifted_kx = np.fft.fftshift(kx)
    shifted_ky = np.fft.fftshift(ky)
    kx2, ky2 = np.meshgrid(shifted_kx, shifted_ky, indexing='ij')
    k_grid = np.sqrt(kx2**2 + ky2**2)

    #Remove the zero-frequency component from the PSD and wavelength grid to avoid division by zero in subsequent calculations:
    trim_PSD = PSD[1:,1:]
    trim_k_grid = k_grid[1:,1:]

    #Define the radial coordinate:
    center_y, center_x = np.array(trim_PSD.shape) // 2
    x, y = np.indices(trim_PSD.shape)
    r = (np.sqrt((x - center_x)**2 + (y - center_y)**2))

    #Sort the radial distances and corresponding correlation values
    r_flat = r.ravel()
    spectrum_flat = trim_PSD.ravel()
    k_flat = trim_k_grid.ravel()

    #Use a histogram-like method to bin the data
    num_bins = int(Nx/2) -1
    r_bins = np.linspace(0, int(Nx/2) -1, num_bins)
    r_avg = np.zeros(num_bins - 1)
    spectrum_radial = np.zeros(num_bins - 1)
    k_radial = np.zeros(num_bins - 1)

    for i in range(num_bins - 1):
            mask = (r_flat >= r_bins[i]) & (r_flat < r_bins[i+1])
            if np.any(mask):
                r_avg[i] = (np.mean(r_flat[mask]))
                spectrum_radial[i] = np.mean(spectrum_flat[mask])
                k_radial[i] = np.mean(k_flat[mask])
            

    PSpectra = 2*spectrum_radial
    
    return PSpectra, k_radial

from pathlib import Path
import re

_SNAPSHOT_NAME = re.compile(r"^snapshots_(\d+)\.dat$")

def load_output4_snapshots(
    path, nx, ny, nz, num_snapshots, start_iteration, num_scalars=1
):
    """Load velocity and scalar snapshots written by Fortran ``output4``.

    ``output4`` writes the fields consecutively as ``u``, ``v``, ``w``, then
    ``sc(:, :, :, 1)`` through ``sc(:, :, :, num_scalars)``.  All fields use
    Fortran array order.

    Parameters
    ----------
    path : str or pathlib.Path
        Directory containing ``snapshots_#########.dat`` files.
    nx, ny, nz : int
        Global grid dimensions of each snapshot.
    num_snapshots : int
        Number of snapshot files to load.
    start_iteration : int
        Files at this iteration and later are selected in increasing iteration
        order.
    num_scalars : int, default=1
        Value of the Fortran ``nb_sc`` setting used when the snapshots were
        written.

    Returns
    -------
    u, v, w, sc : numpy.ndarray
        ``u``, ``v``, and ``w`` have shape ``(nx, ny, nz, num_snapshots)``.
        ``sc`` has shape ``(nx, ny, nz, num_scalars, num_snapshots)``.
    """
    dimensions = (nx, ny, nz)
    if any(not isinstance(size, (int, np.integer)) or size <= 0 for size in dimensions):
        raise ValueError("nx, ny, and nz must be positive integers")
    if not isinstance(num_snapshots, (int, np.integer)) or num_snapshots <= 0:
        raise ValueError("num_snapshots must be a positive integer")
    if not isinstance(num_scalars, (int, np.integer)) or num_scalars <= 0:
        raise ValueError("num_scalars must be a positive integer")

    snapshot_dir = Path(path)
    if not snapshot_dir.is_dir():
        raise NotADirectoryError(f"Snapshot directory does not exist: {snapshot_dir}")

    available = []
    for file_path in snapshot_dir.iterdir():
        match = _SNAPSHOT_NAME.match(file_path.name)
        if match and int(match.group(1)) >= start_iteration:
            available.append((int(match.group(1)), file_path))
    available.sort(key=lambda item: item[0])
    if len(available) < num_snapshots:
        raise FileNotFoundError(
            f"Requested {num_snapshots} snapshots from iteration {start_iteration}, "
            f"but found only {len(available)} in {snapshot_dir}"
        )

    count_per_field = nx * ny * nz
    fields_per_snapshot = 3 + num_scalars
    expected_bytes = fields_per_snapshot * count_per_field * np.dtype("<f8").itemsize
    u = np.empty((*dimensions, num_snapshots), dtype=np.float64, order="F")
    v = np.empty_like(u, order="F")
    w = np.empty_like(u, order="F")
    sc = np.empty((*dimensions, num_scalars, num_snapshots), dtype=np.float64, order="F")

    for time_index, (_, file_path) in enumerate(available[:num_snapshots]):
        if file_path.stat().st_size != expected_bytes:
            raise ValueError(
                f"Unexpected size for {file_path}: expected {expected_bytes} bytes "
                f"for {fields_per_snapshot} ({nx}, {ny}, {nz}) float64 fields"
            )

        values = np.fromfile(str(file_path), dtype="<f8")
        u[..., time_index] = values[:count_per_field].reshape(dimensions, order="F")
        v[..., time_index] = values[count_per_field : 2 * count_per_field].reshape(
            dimensions, order="F"
        )
        w[..., time_index] = values[2 * count_per_field : 3 * count_per_field].reshape(
            dimensions, order="F"
        )
        sc[..., time_index] = values[3 * count_per_field :].reshape(
            (*dimensions, num_scalars), order="F"
        )

    return u, v, w, sc

# %% Homogeneous and patchy vertical-velocity spectra
"""Compare radial vertical-velocity spectra for the HF simulation cases."""

from matplotlib.lines import Line2D

# Settings match the snapshot spectra section of HFcompRAV.py.
NSNAP = 30
SNAP_START = 186000
LEVELS = [5, 9, 13, 17, 21, 25, 29]


def mean_wstar(case):
    """Compute mean w* using the local formulation in HFcompRAV.py."""
    base = Path(path) / case / 'data'
    with xr.open_dataarray(base / 'Scalar3D' / f'Data_Scalar_{time_ext}.nc') as data:
        temperature = np.asarray(data[:, :, :, 0].load())
    with xr.open_dataarray(base / 'Scalar2D' / f'Data_Scalar_2D_{time_ext}.nc') as data:
        surface_flux = np.asarray(data[:, :, -1].load())

    # Same uvp-to-w derivative and level indexing as HFcompRAV.py.
    gradient = vertical_derivative(temperature, dz / zi)
    boundary_layer_height = np.argmax(gradient[:, :, 1:], axis=2) * dz
    wstar = np.cbrt(9.81 * surface_flux * uscale * Tscale * boundary_layer_height
                     / (temperature[:, :, 0] * Tscale))
    value = np.mean(wstar)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{case}: invalid mean w* = {value}')
    return value


def plot_group(prefix, description):
    """Plot the reference and anisotropy spectra for three wind speeds."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.27, top=0.86, wspace=0.1)
    colors = plt.colormaps['viridis'](np.linspace(0, 1, len(LEVELS)))
    for ax, speed in zip(axes, (1, 4, 9)):
        for cases, linestyle in ((sims, '-'), (simsA, '--')):
            case = next(case for case in cases if case.split('_')[:2] == [prefix, str(speed)])
            u, v, w, sc = load_output4_snapshots(
                Path(path) / case / 'output_snap', nx, ny, nz, NSNAP, SNAP_START
            )
            del u, v, sc
            w *= uscale
            wstar = mean_wstar(case)
            for level, color in zip(LEVELS, colors):
                spectra = [RadialPowerSpectra(w[..., j], level, nx, ny, dx, dy)
                           for j in range(NSNAP)]
                mean_spectrum = np.mean([spectrum for spectrum, _ in spectra], axis=0)
                k_radial = spectra[0][1]
                # Match the height convention used in the referenced plot.
                height = level * dz + dz / 2
                ax.loglog(k_radial * height, mean_spectrum / (wstar**2 * height),
                          color=color, linestyle=linestyle, linewidth=2)
        ax.set_title(f'{speed} m/s')
        ax.set_xlabel(r'$kz$')
    axes[0].set_ylabel(r'$E/(w_*^2 z)$')
    heights = [Line2D([0], [0], color=color, label=f'{level * dz + dz / 2:g} m')
               for level, color in zip(LEVELS, colors)]
    styles = [Line2D([0], [0], color='black', linestyle='-', label='Reference'),
              Line2D([0], [0], color='black', linestyle='--', label='Anisotropy')]
    fig.legend(handles=heights + styles, loc='lower center', ncol=5)
    fig.suptitle(f'{description} cases: vertical-velocity spectra')
    return fig


def main():
    plot_group('H', 'Homogeneous')
    plot_group('P', 'Patchy')
    plt.show()


if __name__ == '__main__':
    main()

# %%
