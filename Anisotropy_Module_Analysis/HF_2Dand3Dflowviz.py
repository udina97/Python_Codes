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
time_ext = '10min'
bools = [False,False]
c = ['lightcoral','firebrick','red','lightgreen','limegreen','green']

#%% Horizontal vertical-velocity slice plots
"""Horizontal vertical-velocity maps for homogeneous and patchy HF cases.

The selected ``VERTICAL_LEVEL`` is a zero-based index on the w grid.  Each
figure has reference-surface-scaling cases in its top row and
anisotropy-surface-scaling cases in its bottom row.
"""

from pathlib import Path

from matplotlib.colors import TwoSlopeNorm


# %% User settings
DATA_PATH = Path(path)
TIME_EXT = time_ext
VERTICAL_LEVEL = 10  # zero-based level index (w grid for w, uvp grid for temperature)


def momentum_file(case):
    """Return the 3-D momentum NetCDF file for *case*."""
    return DATA_PATH / case / "data" / "Momentum3D" / (
        f"Data_Momentum_{TIME_EXT}.nc"
    )


def load_vertical_velocity(case, vertical_level):
    """Load ``mom3D[:, :, vertical_level, 2]`` for one simulation case."""
    filename = momentum_file(case)
    if not filename.is_file():
        raise FileNotFoundError(f"Momentum file not found for {case}: {filename}")

    with xr.open_dataarray(filename) as mom3D:
        if not 0 <= vertical_level < mom3D.sizes["z"]:
            raise IndexError(
                f"VERTICAL_LEVEL={vertical_level} is outside the available "
                f"range 0--{mom3D.sizes['z'] - 1} for {case}."
            )
        # Component 2 is w.  Load only the requested horizontal level rather
        # than the complete 3-D, 28-component momentum data set.
        return np.asarray(mom3D[:, :, vertical_level, 2].load()) * uscale


def load_temperature_fluctuation(case, vertical_level):
    """Return the time-mean temperature's horizontal deviation, in K."""
    scalar_file = DATA_PATH / case / "data" / "Scalar3D" / (
        f"Data_Scalar_{TIME_EXT}.nc"
    )
    with xr.open_dataarray(scalar_file) as sc3D:
        if not 0 <= vertical_level < sc3D.sizes["z"] or vertical_level >= nz:
            raise IndexError(f"Invalid temperature level {vertical_level} for {case}")
        mean_temperature = np.asarray(sc3D[:, :, vertical_level, 0].load())

    return (mean_temperature - np.mean(mean_temperature)) * Tscale


def plot_case_group(case_rows, group_name, vertical_level,
                    field_loader=load_vertical_velocity, quantity="vertical velocity",
                    colorbar_label=r"Vertical velocity, $w$", grid="w"):
    """Make one 2-by-3 horizontal slice figure for the supplied cases."""
    if any(len(row) != 3 for row in case_rows):
        raise ValueError("Each surface-scaling row must contain exactly three cases.")

    fields = {
        case: field_loader(case, vertical_level)
        for row in case_rows
        for case in row
    }
    color_limit = max(np.nanmax(np.abs(field)) for field in fields.values())
    # A zero field is unusual, but this keeps the diverging normalization valid.
    color_limit = color_limit if color_limit > 0 else 1.0
    norm = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)

    row_labels = ("Reference surface scaling", "Anisotropy surface scaling")

    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True
    )
    image = None
    for row_index, cases in enumerate(case_rows):
        for column_index, case in enumerate(cases):
            ax = axes[row_index, column_index]
            image = ax.pcolormesh(
                x, y, fields[case].T,
                cmap="RdBu_r", norm=norm, shading="auto"
            )
            ax.set_title(case)
            if row_index == 1:
                ax.set_xlabel(r"$x$ (m)")
            if column_index == 0:
                ax.set_ylabel(r"$y$ (m)")
                ax.annotate(
                    row_labels[row_index], xy=(0, 0.5), xycoords="axes fraction",
                    xytext=(-48, 0), textcoords="offset points", rotation=90,
                    ha="center", va="center", fontsize=11,
                )
            ax.set_xlim(0, lx)
            ax.set_ylim(0, ly)
            ax.set_aspect("equal")

    height = z_w[vertical_level] if grid == "w" else z_uvp[vertical_level]
    fig.suptitle(
        f"{group_name} cases: {quantity} at level {vertical_level} "
        f"($z = {height:.0f}$ m)",
        fontsize=14,
    )
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.02)
    colorbar.set_label(colorbar_label)
    return fig


def main():
    """Create homogeneous and patchy figures for velocity and temperature."""
    homogeneous_rows = (
        ("H_1_64", "H_4_64", "H_9_64"),
        ("H_1_64_A", "H_4_64_A", "H_9_64_A"),
    )
    patchy_rows = (
        ("P_1_64", "P_4_64", "P_9_64"),
        ("P_1_64_A", "P_4_64_A", "P_9_64_A"),
    )

    plot_case_group(homogeneous_rows, "Homogeneous", VERTICAL_LEVEL)
    plot_case_group(patchy_rows, "Patchy", VERTICAL_LEVEL)
    for rows, group_name in ((homogeneous_rows, "Homogeneous"), (patchy_rows, "Patchy")):
        plot_case_group(
            rows, group_name, VERTICAL_LEVEL,
            field_loader=load_temperature_fluctuation,
            quantity="time-mean temperature deviation from horizontal mean",
            colorbar_label=r"Temperature deviation (K)", grid="uvp",
        )
    plt.show()


if __name__ == "__main__":
    main()

# %%
