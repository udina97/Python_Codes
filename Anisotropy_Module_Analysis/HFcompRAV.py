#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 14:56:39 2026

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

#%%Load data

path = '/scratch/general/nfs1/u1450851/LES_Sims/'
sims = ['H_9_64','H_9_64_A']#,'neut_9ms_64_Smag_Tfix','neut_9ms_64_Smag_T1hr','neut_9ms_64_Smag_T5hr']

step = 180000
time_ext = '60min'
bools = [False,False]

cases = ['NA','A']
ls = ['-','--']
# cases = sims

mom3D = dict(); tke3D = dict(); mom2D = dict(); aniso3D = dict(); sc3D = dict(); sc2D = dict()

for i,case in enumerate(cases):
    aniso3D[case] = xr.open_dataarray(path+sims[i]+'/data/Anisotropy/Data_Anisotropy_'+str(step)+'.nc').data
    mom3D[case] = xr.open_dataarray(path+sims[i]+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
    sc3D[case] = xr.open_dataarray(path+sims[i]+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc').data
    tke3D[case] = xr.open_dataarray(path+sims[i]+'/data/TKE_SGS_3D/Data_tke_sgs_'+str(time_ext)+'.nc').data
    mom2D[case] = xr.open_dataarray(path+sims[i]+'/data/Momentum2D/Data_Momentum_2D_'+str(time_ext)+'.nc').data
    sc2D[case] = xr.open_dataarray(path+sims[i]+'/data/Scalar2D/Data_Scalar_2D_'+str(time_ext)+'.nc').data

aniso_C = dict(); tke_C = dict(); mom_C = dict()

for i,case in enumerate(cases):
    aniso_C[case] = read_checkpoint_aniso(path+sims[i]+'/output_checkpoint/',[step],nx,ny,nz)
    tke_C[case] = read_checkpoint_tke(path+sims[i]+'/output_checkpoint/',[step],nx,ny,nz)
    # mom2D[case] = read_checkpoint_sfc_L(path+sims[i]+'/output_checkpoint/',[step],nx,ny)
    mom_C[case] = read_checkpoint(path+sims[i]+'/output_checkpoint/',[step],nx,ny,nz,bools[i])
    
#%%Vertical Derivative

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

#%%Boundary layer height

zbl = dict()
for i,case in enumerate(cases):
    dTdz = vertical_derivative(sc3D[case][:,:,:,0], dz/zi)
    zbl[case] = np.argmax(dTdz[:,:,1:],axis=(2))*dz
    print(f'Mean BL height for {case}:', np.mean(zbl[case]))

#%%Mean dimensional heat flux at the surface

for i,case in enumerate(cases):
    print(f'Mean surface wT for {case}:',np.mean(sc2D[case][:,:,-1])*uscale*Tscale*1000)

#%%Computing convective velocity scale

wstar = dict()
for i,case in enumerate(cases):
    wstar[case] = np.cbrt(9.81*sc2D[case][:,:,-1]*uscale*Tscale*zbl[case]/(sc3D[case][:,:,0,0]*Tscale))
    # wstar[case] = sc2D[case][:,:,0]*uscale
    print(f'Mean w* at the surface for {case}:',np.mean(wstar[case]))
    
#%%Computing Shear velocity at the surface

ustar = dict()
for i,case in enumerate(cases):
    ustar[case] = (((mom3D[case][:,:,0,20])**2 + (mom3D[case][:,:,0,21])**2)**(1/4))*uscale
    print(f'Mean u* at the surface for {case}:',np.mean(ustar[case]))

#%%Computing Temperature scale

Tstar = dict()
for i,case in enumerate(cases):
    Tstar[case] = sc2D[case][:,:,-1]*uscale*Tscale/wstar[case]
    print(f'Mean T* at the surface for {case}:',np.mean(Tstar[case]))

#%%Pdf plotting function

def plot_pdfs(fields, points=1000, bw_method=None, xlabel="Var", labels=None):
    """Plot Gaussian KDEs for any number of (possibly 2D) fields."""
    fig, ax = plt.subplots(figsize=(7, 4))

    if labels is None:
        labels = [f"Field {i + 1}" for i in range(len(fields))]

    if len(labels) != len(fields):
        raise ValueError("labels must have the same length as fields")

    for field, label in zip(fields, labels):
        values = np.asarray(field).ravel()      # turns 2D (or higher-D) into 1D
        values = values[np.isfinite(values)]    # excludes NaN and inf

        if values.size < 2 or np.ptp(values) == 0:
            raise ValueError(
                f"{label} must contain at least two distinct finite values"
            )

        kde = gaussian_kde(values, bw_method=bw_method)
        x = np.linspace(values.min(), values.max(), points)
        ax.plot(x, kde(x), linewidth=2, label=label)

    ax.set(
        xlabel=xlabel,
        ylabel="PDF",
        title="Gaussian KDE of field values",
    )
    ax.legend(title="Field")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig, ax

#%%Plot pdf of surface heat flux

fig, ax = plot_pdfs(
    [sc2D['NA'][:,:,-1]*uscale*Tscale*1000,sc2D['A'][:,:,-1]*uscale*Tscale*1000],
    labels=['NA','A'],
    xlabel=r"$\overline{wT}$ $[W/m^2]$",
)

plt.show()

#%%Plot pdf of surface shear stress

fig, ax = plot_pdfs(
    [(mom3D['NA'][:,:,0,20]**2 + mom3D['NA'][:,:,0,21]**2)**(1/4)*uscale,(mom3D['A'][:,:,0,20]**2 + mom3D['A'][:,:,0,21]**2)**(1/4)*uscale],
    labels=['NA','A'],
    xlabel=r"$u_*$ [m/s]",
)

plt.show()

#%%Plot PDF of wstar

fig, ax = plot_pdfs(
    [wstar['NA'],wstar['A']],
    labels=['NA','A'],
    xlabel=r"$w_*$ $[m/s]$",
)

plt.show()

#%%Computing a surface integral value of heatflux and shear stress

total_heat_rate = np.trapz(np.trapz(- sc3D['NA'][:,:,0,7]*uscale*Tscale, x=x, axis=1),x=y,axis=0)
print('Total heat at the surface for NA:',total_heat_rate)
total_heat_rate = np.trapz(np.trapz(- sc3D['A'][:,:,0,7]*uscale*Tscale, x=x, axis=1),x=y,axis=0)
print('Total heat at the surface for A:',total_heat_rate)

total_shear_rate = np.trapz(np.trapz((mom3D['NA'][:,:,0,20]**2 + mom3D['NA'][:,:,0,21]**2)**(1/4)*uscale, x=x, axis=1),x=y,axis=0)
print('Total shear at the surface for NA:',total_shear_rate)
total_shear_rate = np.trapz(np.trapz((mom3D['A'][:,:,0,20]**2 + mom3D['A'][:,:,0,21]**2)**(1/4)*uscale, x=x, axis=1),x=y,axis=0)
print('Total shear at the surface for A:',total_shear_rate)

#%%Plot velocity profiles

fig,axs = plt.subplots(1,1,tight_layout=True)

for i,case in enumerate(cases):
    axs.plot(np.mean(mom3D[case][:,:,:,0]*uscale,axis=(0,1))/(np.mean(wstar[case])),z_uvp/np.mean(zbl[case]),c='k',label='u',ls=ls[i])
    axs.plot(np.mean(mom3D[case][:,:,:,1]*uscale,axis=(0,1))/(np.mean(wstar[case])),z_uvp/np.mean(zbl[case]),c='r',label='v',ls=ls[i])
    axs.plot(np.mean(mom3D[case][:,:,:,2]*uscale,axis=(0,1))/(np.mean(wstar[case])),z_w/np.mean(zbl[case]),c='g',label='w',ls=ls[i])
    # axs.legend()

axs.set_xlabel(r'$u_i/w_*$',fontsize=12)
axs.set_ylabel(r'$z/z_i$',fontsize=12)
axs.set_ylim(0,1.5)
axs.set_title(f'NA {ls[0]} and A {ls[1]}',fontsize=12)
plt.show()

#%%Plot variances profiles

fig,axs = plt.subplots(1,6,tight_layout=True,figsize=(14,4),sharey=True)

for i,case in enumerate(cases):
    uu = mom3D[case][:,:,:,4] - mom3D[case][:,:,:,0]**2 - mom3D[case][:,:,:,16] + (2/3)*tke3D[case][:,:,:,1]
    vv = mom3D[case][:,:,:,5] - mom3D[case][:,:,:,1]**2 - mom3D[case][:,:,:,17] + (2/3)*tke3D[case][:,:,:,1]
    ww = (mom3D[case][:,:,:,6] - mom3D[case][:,:,:,2]**2) - uvpnode2wnode(mom3D[case][:,:,:,18]) + uvpnode2wnode((2/3)*tke3D[case][:,:,:,1])
    uv = mom3D[case][:,:,:,13] - mom3D[case][:,:,:,0]*mom3D[case][:,:,:,1] - mom3D[case][:,:,:,19]
    uw = (mom3D[case][:,:,:,14] - uvpnode2wnode(mom3D[case][:,:,:,0])*mom3D[case][:,:,:,2] - mom3D[case][:,:,:,20])
    vw = (mom3D[case][:,:,:,15] - uvpnode2wnode(mom3D[case][:,:,:,1])*mom3D[case][:,:,:,2] - mom3D[case][:,:,:,21])
    
    axs[0].plot(np.mean(uu*(uscale**2),axis=(0,1))/np.mean(wstar[case]**2),z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[1].plot(np.mean(vv*(uscale**2),axis=(0,1))/np.mean(wstar[case]**2),z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[2].plot(np.mean(ww*(uscale**2),axis=(0,1))/np.mean(wstar[case]**2),z_w/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[3].plot(np.mean(uv*(uscale**2),axis=(0,1))/np.mean(wstar[case]**2),z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[4].plot(np.mean(uw*(uscale**2),axis=(0,1))/np.mean(wstar[case]**2),z_w/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[5].plot(np.mean(vw*(uscale**2),axis=(0,1))/np.mean(wstar[case]**2),z_w/np.mean(zbl[case]),c='k',ls=ls[i])

axs[0].set_ylim(0,1.5)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_xlabel(r'$uu/w_*^2$',fontsize=12)
axs[1].set_xlabel(r'$vv/w_*^2$',fontsize=12)
axs[2].set_xlabel(r'$ww/w_*^2$',fontsize=12)
axs[3].set_xlabel(r'$uv/w_*^2$',fontsize=12)
axs[4].set_xlabel(r'$uw/w_*^2$',fontsize=12)
axs[5].set_xlabel(r'$vw/w_*^2$',fontsize=12)
fig.suptitle(f'NA {ls[0]} and A {ls[1]}',fontsize=12)
plt.show()

#%%Plot temperature variance and covariance

fig,axs = plt.subplots(1,3,tight_layout=True,sharey=True)

for i,case in enumerate(cases):
    TT = sc3D[case][:,:,:,1] - sc3D[case][:,:,:,0]*sc3D[case][:,:,:,0]
    wT = sc3D[case][:,:,:,4] - mom3D[case][:,:,:,2]*uvpnode2wnode(sc3D[case][:,:,:,0]) - sc3D[case][:,:,:,7]
    
    axs[0].plot(np.mean(sc3D[case][:,:,:,0],axis=(0,1))*Tscale,z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[1].plot(np.mean(TT,axis=(0,1))/np.mean(Tstar[case]**2),z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[2].plot(np.mean(wT,axis=(0,1))/np.mean(sc2D[case][:,:,-1]),z_w/np.mean(zbl[case]),c='k',ls=ls[i])

axs[0].set_ylim(0,1.5)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_xlabel(r'$\theta$ [K]',fontsize=12)
axs[1].set_xlabel(r'$\theta\theta/T_*^2$',fontsize=12)
axs[2].set_xlabel(r'$w\theta/Q_s$',fontsize=12)
fig.suptitle(f'NA {ls[0]} and A {ls[1]}',fontsize=12)
plt.show()

#%%Plot TKE profile

fig,axs = plt.subplots(1,1,tight_layout=True)

for i,case in enumerate(cases):
    tke_res = 0.5*((mom3D[case][:,:,:,4] - mom3D[case][:,:,:,0]**2 + mom3D[case][:,:,:,5] - mom3D[case][:,:,:,1]**2 + wnode2uvpnode(mom3D[case][:,:,:,6] - 
                                                                                                                               mom3D[case][:,:,:,2]**2))*(uscale**2))
    tke_sgs = tke3D[case][:,:,:,1]*(uscale**2)
    tke_tot = tke_res + tke_sgs
    
    axs.plot(np.mean(tke_res,axis=(0,1))/np.mean(wstar[case]**2),z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    axs.plot(np.mean(tke_sgs,axis=(0,1))/np.mean(wstar[case]**2),z_uvp/np.mean(zbl[case]),c='r',ls=ls[i])
    axs.plot(np.mean(tke_tot,axis=(0,1))/np.mean(wstar[case]**2),z_uvp/np.mean(zbl[case]),c='g',ls=ls[i])

axs.set_xlabel(r'TKE/$w_*^2$',fontsize=12)
axs.set_ylabel(r'$z/z_i$',fontsize=12)
axs.set_ylim(0,1.5)
fig.suptitle(f'NA {ls[0]} and A {ls[1]}',fontsize=12)
plt.show()

#%%Plot histograms of velocity fluctuations

def plot_pdfs(fields, points=1000, bw_method=None, xlabel="Var", labels=None, yscale="linear"):
    """Plot Gaussian KDEs for any number of (possibly 2D) fields."""
    if yscale not in ("linear", "log"):
        raise ValueError("yscale must be 'linear' or 'log'")

    fig, ax = plt.subplots(figsize=(7, 4))

    if labels is None:
        labels = [f"Field {i + 1}" for i in range(len(fields))]

    if len(labels) != len(fields):
        raise ValueError("labels must have the same length as fields")

    for field, label in zip(fields, labels):
        values = np.asarray(field).ravel()
        values = values[np.isfinite(values)]

        if values.size < 2 or np.ptp(values) == 0:
            raise ValueError(f"{label} must contain at least two distinct finite values")

        kde = gaussian_kde(values, bw_method=bw_method)
        x = np.linspace(values.min(), values.max(), points)
        ax.plot(x, kde(x), linewidth=2, label=label)

    ax.set(xlabel=xlabel, ylabel="PDF", title="Gaussian KDE of field values")
    ax.set_yscale(yscale)
    ax.legend(title="Field")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig, ax

level = 8
u_prime = []; v_prime = []; w_prime = []
for i,case in enumerate(cases):
    u_prime.append(mom3D[case][:,:,level,0]*uscale - np.mean(mom3D[case][:,:,level,0])*uscale)
    v_prime.append(mom3D[case][:,:,level,1]*uscale - np.mean(mom3D[case][:,:,level,1])*uscale)
    w_prime.append(mom3D[case][:,:,level,2]*uscale - np.mean(mom3D[case][:,:,level,2])*uscale)

fig, axs = plot_pdfs(u_prime,xlabel=r"$u'$",labels=cases,yscale='log')
fig, axs = plot_pdfs(v_prime,xlabel=r"$v'$",labels=cases,yscale='log')
fig, axs = plot_pdfs(w_prime,xlabel=r"$w'$",labels=cases,yscale='log')

#%%Plot third order vertical velocity moment

fig,axs = plt.subplots(1,2,tight_layout=True,sharey=True)

w3 = dict(); sk = dict()
for i,case in enumerate(cases):
    w3[case] = mom3D[case][:,:,:,9] - 3*mom3D[case][:,:,:,2]*mom3D[case][:,:,:,6] + 2*(mom3D[case][:,:,:,2]**3)
    ww = (mom3D[case][:,:,:,6] - mom3D[case][:,:,:,2]**2)
    sk[case] = w3[case]/(ww**(3/2))
    
    axs[0].plot(np.mean(w3[case]*(uscale**3),axis=(0,1))/np.mean(wstar[case]**3),z_w/np.mean(zbl[case]),c='k',ls=ls[i])
    axs[1].plot(np.mean(w3[case],axis=(0,1))/(np.mean(ww,axis=(0,1))**(3/2)),z_w/np.mean(zbl[case]),c='k',ls=ls[i])
    # axs[1].plot(np.mean(sk[case],axis=(0,1)),z_w/np.mean(zbl[case]),c='k',ls=ls[i])

axs[0].set_ylim(0,1.5)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_xlabel(r"$w'^3/w_*^3$",fontsize=12)
axs[1].set_xlabel(r'$Sk_w$',fontsize=12)

plt.show()

#%%Compute the area fraction occupied by thermals taf (thermal-area-fraction)

area_total = lx * ly
taf = dict()
for i,case in enumerate(cases):
    taf[case] = np.empty(nz)

    for k in range(nz):
        positive_area = np.sum(mom3D[case][:, :, k, 2] > 0) * dx * dy
        taf[case][k] = positive_area / area_total

fig,axs = plt.subplots(1,1,tight_layout=True)

for i,case in enumerate(cases):
    axs.plot(taf[case][1:],z_w[1:]/np.mean(zbl[case]),c='k',ls=ls[i])

axs.set_ylim(0,1.5)
axs.set_xlabel(r'$\alpha$',fontsize=12)
axs.set_ylabel(r'$z/z_i$',fontsize=12)
plt.show()

#%%

# wprime = {}

# # Your original plot has two panels.
# if len(cases) != 2:
#     raise ValueError("This plotting section expects exactly two cases.")

# # Coordinates must correspond to the three axes of wprime.
# x_coords = np.asarray(x)
# y_coords = np.asarray(y)
# z_coords = np.asarray(z_w)

# plotter = BackgroundPlotter(
#     shape=(1, 2),
#     window_size=(1600, 800),
#     title="Positive vertical-velocity fluctuations",
# )

# for i, case in enumerate(cases):

#     # Calculate vertical-velocity fluctuations.
#     wprime[case] = (
#         mom_C[case]["w"][:, :, :nz]
#         - mom3D[case][:, :, :, 2]
#     )

#     expected_shape = (len(x_coords), len(y_coords), len(z_coords))
#     if wprime[case].shape != expected_shape:
#         raise ValueError(
#             f"{case}: wprime has shape {wprime[case].shape}, "
#             f"but the coordinates imply {expected_shape}."
#         )

#     # Calculate the same threshold as in your original plot.
#     positive_values = wprime[case][
#         np.isfinite(wprime[case]) & (wprime[case] > 0)
#     ]

#     plotter.subplot(0, i)
#     plotter.add_text(str(case), font_size=12)

#     if positive_values.size == 0:
#         plotter.add_text(
#             "No positive fluctuations",
#             position="lower_left",
#             font_size=10,
#         )
#         continue

#     threshold = np.percentile(positive_values, 70)
#     vmax = positive_values.max()

#     # Set values below the threshold to zero. Zero will be transparent.
#     volume = np.where(
#         np.isfinite(wprime[case]) & (wprime[case] >= threshold),
#         wprime[case],
#         0.0,
#     ).astype(np.float32)

#     # RectilinearGrid supports nonuniformly spaced x, y, and z coordinates.
#     grid = pv.RectilinearGrid(x_coords, y_coords, z_coords)

#     # VTK expects x to vary fastest in the flattened array.
#     grid.point_data["wprime"] = volume.ravel(order="F")

#     # Build an opacity transfer function over the range [0, vmax].
#     # Values below the threshold are transparent; stronger values become
#     # progressively more opaque.
#     scalar_levels = np.linspace(0.0, vmax, 256)
#     opacity = np.zeros_like(scalar_levels)

#     if vmax > threshold:
#         above = scalar_levels >= threshold
#         opacity[above] = (
#             0.08
#             + 0.52 * (scalar_levels[above] - threshold)
#             / (vmax - threshold)
#         )
#     else:
#         # Handles the special case where all positive values are equal.
#         opacity[-1] = 0.6

#     plotter.add_volume(
#         grid,
#         scalars="wprime",
#         cmap="plasma",
#         clim=(0.0, vmax),
#         opacity=opacity,
#         shade=True,
#         scalar_bar_args={
#             "title": f"w′ ({case})",
#             "vertical": True,
#         },
#     )

#     plotter.show_bounds(
#         xtitle="x",
#         ytitle="y",
#         ztitle="z",
#         grid="back",
#         location="outer",
#     )
#     plotter.view_isometric()

# # Rotate and zoom both panels together.
# plotter.link_views()
# plotter.show()

#%%3D plot of vertical velocity fluctuations

wprime = dict()

fig = plt.figure(figsize=(16, 8))
axes = [
    fig.add_subplot(1, 2, 1, projection="3d"),
    fig.add_subplot(1, 2, 2, projection="3d"),
]
for i,case in enumerate(cases):
    # wprime[case] = mom3D[case][:,:,:,2] - np.mean(mom3D[case][:,:,:,2], axis=(0,1))
    wprime[case] = mom_C[case]['w'][:,:,:nz] - mom3D[case][:,:,:,2]
    X, Y, Z = np.meshgrid(x, y, z_w, indexing="ij")
    # Retain positive fluctuations only
    positive = wprime[case] > 0
    # Optional: omit very small positives so the plot is readable
    threshold = np.percentile(wprime[case][positive], 70)
    positive &= wprime[case] >= threshold
    
    points = axes[i].scatter(
        X[positive], Y[positive], Z[positive],
        c=wprime[case][positive],
        cmap="plasma",
        s=3,
        alpha=0.6,
        linewidths=0
    )

    axes[i].set_xlabel("x")
    axes[i].set_ylabel("y")
    axes[i].set_zlabel("z")
    colorbar = fig.colorbar(points, ax=axes[i], pad=0.1)
    colorbar.set_label("Vertical velocity fluctuation, w′")
    
fig.suptitle("Positive vertical-velocity fluctuations")

plt.tight_layout()
plt.show()

#%%Plot horizontal slices of wprime at a few heights

from matplotlib.colors import TwoSlopeNorm

wprime = {}
levels = [5, 10, 15]  # Vertical indices

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9),
    constrained_layout=True,
)

# Calculate the field for both cases.
for case in cases:
    wprime[case] = (
        mom_C[case]["w"][:, :, :nz]
        - mom3D[case][:, :, :, 2]
    )

# Use the same symmetric color scale in every panel so the cases
# and levels can be compared directly.
max_abs = max(
    np.nanmax(np.abs(wprime[case][:, :, levels]))
    for case in cases
)
norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

for i, case in enumerate(cases):
    for j, k in enumerate(levels):

        # Transpose because pcolormesh expects data shaped (len(y), len(x)).
        mesh = axes[i, j].pcolormesh(
            x,
            y,
            wprime[case][:, :, k].T,
            cmap="RdBu_r",
            norm=norm,
            shading="auto",
        )

        axes[i, j].set_title(f"{case}: z = {z_w[k]:.2f} (index {k})")
        axes[i, j].set_xlabel("x")
        axes[i, j].set_ylabel("y")
        axes[i, j].set_aspect("equal")

fig.colorbar(
    mesh,
    ax=axes,
    label="Vertical velocity fluctuation, w′",
    shrink=0.85,
)

fig.suptitle("Horizontal slices of vertical-velocity fluctuations")
plt.show()

#%%Save wprime

# ds = xr.Dataset({name:(('nx','ny','nz'), values) for name,values in wprime.items()})
# ds.to_netcdf(path+'4PV/wprime9.nc')

#%%Load time series

def read_tower(path, nz):
    """Read a twr_ts_*.out file; return an array shaped (nz, nt)."""
    from pathlib import Path
    nz = int(nz)
    if nz <= 0:
        raise ValueError("nz must be positive")

    record = np.dtype([
        ("step", np.int32),
        ("profile", np.float64, (nz,)),
    ])

    path = Path(path)
    if path.stat().st_size % record.itemsize:
        raise ValueError("File size is not a whole number of tower records; check nz")

    data = np.fromfile(path, dtype=record)
    return data["profile"].T.copy()

npoints = 1
nsteps = 72000
nz = 64

idx = [16,48]
idy = [16,48]

u_ts = dict()
v_ts = dict()
w_ts = dict()
T_ts = dict()

for i,case in enumerate(cases):
    u_ts[case] = read_tower(path + sims[i] + '/output_twr/twr_ts_0'+str(idx[0])+'_0'+str(idy[0])+'_u.out', nz)*uscale #in m/s
    v_ts[case] = read_tower(path + sims[i] + '/output_twr/twr_ts_0'+str(idx[0])+'_0'+str(idy[0])+'_v.out', nz)*uscale #in m/s
    w_ts[case] = read_tower(path + sims[i] + '/output_twr/twr_ts_0'+str(idx[0])+'_0'+str(idy[0])+'_w.out', nz)*uscale #in m/s
    T_ts[case] = read_tower(path + sims[i] + '/output_twr/twr_ts_0'+str(idx[0])+'_0'+str(idy[0])+'_sc_001.out', nz)*Tscale #in K

dt = 0.1 #in s
freq = 1/dt
time = np.arange(0,nsteps)*dt # in s

for i,case in enumerate(cases):
    w_ts[case][:-1,:] = (w_ts[case][1:,:] - w_ts[case][:-1,:])/(2)

#%%Computing DeltaS_0 from Heisel 2020

block_size = 18000

up_ts = dict()
vp_ts = dict()
wp_ts = dict()
tp_ts = dict()

for case in cases:
    def block_fluctuations(field, block_size=18000):
        fluct = np.empty_like(field)
        nt = field.shape[1]

        for start in range(0, nt, block_size):
            end = min(start + block_size, nt)
            block_mean = field[:, start:end].mean(axis=1, keepdims=True)
            fluct[:, start:end] = field[:, start:end] - block_mean

        return fluct

    up_ts[case] = block_fluctuations(u_ts[case], block_size)
    vp_ts[case] = block_fluctuations(v_ts[case], block_size)
    wp_ts[case] = block_fluctuations(w_ts[case], block_size)
    tp_ts[case] = block_fluctuations(T_ts[case], block_size)

#%%

block_for_case = {case: 1 for case in cases}

# To choose a different block for a particular case, for example:
# block_for_case["case_name"] = 3

uw_mean = {}; uu_mean = {}; ww_mean = {}; uww_mean = {}; uuw_mean = {}; www_mean = {}; uuu_mean = {}; sigma_u = {}; sigma_w = {}
M11 = {}; M12 = {}; M21 = {}; M30 = {}; M03 = {}; dS0 = {}

for case in cases:
    block = block_for_case[case]

    if block not in (1, 2, 3, 4):
        raise ValueError(f"Choose a block from 1 to 4 for {case}")

    start = (block - 1) * block_size
    end = start + block_size

    if up_ts[case].shape != wp_ts[case].shape:
        raise ValueError(f"u and w arrays have different shapes for {case}")
    if end > up_ts[case].shape[1]:
        raise ValueError(f"Block {block} is incomplete for {case}")

    # Selected fluctuations have shape (nz, 18000)
    u = up_ts[case][:, start:end]
    w = wp_ts[case][:, start:end]

    # Average along the time axis, leaving one value per height
    uw_mean[case] = np.mean(u * w, axis=1)
    uu_mean[case] = np.mean(u * u, axis=1)
    ww_mean[case] = np.mean(w * w, axis=1)
    uww_mean[case] = np.mean(u * w * w, axis=1)
    uuw_mean[case] = np.mean(u * u * w, axis=1)
    www_mean[case] = np.mean(w * w * w, axis=1)
    uuu_mean[case] = np.mean(u * u * u, axis=1)
    sigma_u[case] = np.sqrt(np.mean(u**2, axis=1))
    sigma_w[case] = np.sqrt(np.mean(w**2, axis=1))
    
    M11[case] = uw_mean[case]/(sigma_u[case]*sigma_w[case])
    M12[case] = uww_mean[case]/(sigma_u[case]*sigma_w[case]**2)
    M21[case] = uuw_mean[case]/(sigma_u[case]**2*sigma_w[case])
    M03[case] = www_mean[case]/(sigma_w[case]**3)
    M30[case] = uuu_mean[case]/(sigma_u[case]**3)
    
    dS0[case] = (1/(M11[case]*2*np.sqrt(2*np.pi)))*((M11[case]/3)*(M03[case]-M30[case]) + (M21[case] - M12[case]))

fig,axs = plt.subplots(1,1,tight_layout=True)

for i,case in enumerate(cases):
    axs.plot(dS0[case],z_uvp/np.mean(zbl[case]),c='k',ls=ls[i])
    
plt.show()

#%%

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# SPECTRAL ANALYSIS

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Spatial Spectra for a 2D plane at a given height, can average over multiple snapshots to smooth the curves. The spectra is expected to show the -5/3
# close to the surface, but as one moves further up the spectra starts to show the -1 regime for the large scale motions too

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

def load_output3_snapshots(path, nx, ny, nz, num_snapshots, start_iteration):
    """Load u, v, w snapshots created by output3 in IO_main.f90."""
    from pathlib import Path
    import re
    import numpy as np
    pattern = re.compile(r"^snapshots_(\d+)\.dat$")
    path = Path(path)

    files = sorted(
        (
            (int(match.group(1)), file)
            for file in path.iterdir()
            if (match := pattern.match(file.name))
            and int(match.group(1)) >= start_iteration
        ),
        key=lambda item: item[0],
    )

    if len(files) < num_snapshots:
        raise FileNotFoundError(
            f"Found only {len(files)} snapshots at or after iteration "
            f"{start_iteration}; requested {num_snapshots}."
        )

    shape = (nx, ny, nz)
    npoints = nx * ny * nz
    u = np.empty((*shape, num_snapshots))
    v = np.empty((*shape, num_snapshots))
    w = np.empty((*shape, num_snapshots))

    for t, (_, filename) in enumerate(files[:num_snapshots]):
        data = np.fromfile(filename, dtype=np.float64)

        if data.size != 3 * npoints:
            raise ValueError(f"Unexpected size for snapshot file: {filename}")

        # output3 writes u, then v, then w in Fortran array order.
        u[..., t] = data[:npoints].reshape(shape, order="F")
        v[..., t] = data[npoints : 2 * npoints].reshape(shape, order="F")
        w[..., t] = data[2 * npoints :].reshape(shape, order="F")

    return u, v, w

def radial_power_spectrum(var_snap, zref, dx, dy, nbins=None):
    signal = var_snap[:, :, zref]
    signal = signal - signal.mean()

    nx, ny = signal.shape
    F = np.fft.fft2(signal, norm="forward")
    power2d = np.abs(F)**2

    kx = np.fft.fftfreq(nx, d=dx)
    ky = np.fft.fftfreq(ny, d=dy)
    kx2, ky2 = np.meshgrid(kx, ky, indexing="ij")
    kr = np.hypot(kx2, ky2)

    # Exclude only the actual DC component.
    valid = kr > 0
    k_values = kr[valid]
    power_values = power2d[valid]

    if nbins is None:
        nbins = min(nx, ny) // 2

    edges = np.linspace(0, k_values.max(), nbins + 1)
    power_shell, _ = np.histogram(k_values, bins=edges, weights=power_values)
    counts, _ = np.histogram(k_values, bins=edges)

    k_radial = 0.5 * (edges[:-1] + edges[1:])
    power_mean = np.divide(
        power_shell, counts,
        out=np.full(nbins, np.nan),
        where=counts > 0,
    )

    return power_mean, k_radial  # or return power_mean, k_radial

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

#%%Load Snapshot data

nsnap = 10
snap_start = 120000
fig,axs = plt.subplots(1,1,tight_layout=True)
for n,case in enumerate(cases):
    u,v,w,sc = load_output4_snapshots(path+sims[n]+'/output_snap/', nx, ny, nz, nsnap, snap_start)
    
    # ustar = np.mean((((mom3D[case][:,:,:,14] - uvpnode2wnode(mom3D[case][:,:,:,0])*mom3D[case][:,:,:,2] - mom3D[case][:,:,:,20])**2 + \
    #     (mom3D[case][:,:,:,15] - uvpnode2wnode(mom3D[case][:,:,:,1])*mom3D[case][:,:,:,2] - mom3D[case][:,:,:,21])**2)**(1/4))[:,:,0])
    
    # #%%Plot pcolor ofsnapshot fields
    
    # fig,axs = plt.subplots(1,3,tight_layout=True,figsize=(14,4))
    
    # axs[0].pcolormesh(x,z_uvp,u[:,ny//2,:,0].T,cmap='viridis')
    # axs[1].pcolormesh(x,z_uvp,v[:,ny//2,:,0].T,cmap='viridis')
    # axs[2].pcolormesh(x,z_w,w[:,ny//2,:,0].T,cmap='viridis')
    
    # axs[0].set_title(r'u',fontsize=12)
    # axs[1].set_title(r'v',fontsize=12)
    # axs[2].set_title(r'w',fontsize=12)
    
    # axs[0].set_ylabel(r'z [m]',fontsize=12)
    
    # for i in range(len(axs)):
    #     axs[i].set_xlabel(r'x [m]',fontsize=12)
    
    # plt.show()
    
    Spectra = 0
    levels = [5,9,13,17,21,25,29]#,33]#,37,41,45,49,53,57,61]#,63]
    # levels = [5,30,50]
    cmap = plt.colormaps['viridis']
    c = cmap(np.linspace(0,1,len(levels)))
    
    for i in range(len(levels)):
        for j in range(0,nsnap):
            spectra, k_rad = RadialPowerSpectra(w[:,:,:,j]*uscale, levels[i], nx, ny, dx, dy)
            # spectra, k_rad = radial_power_spectrum(u[:,:,:,j], levels[i], dx, dy)
            # print(k_rad)
            Spectra = spectra if j == 0 else np.vstack((Spectra, spectra))
        axs.loglog(k_rad*(levels[i]*dz + dz/2),np.mean(Spectra,axis=0)/(np.mean(wstar[case])**2*(levels[i]*dz + dz/2)),linewidth=2,c=c[i],label=str(levels[i]*dz + dz/2),ls=ls[n])
        # axs.loglog(k_rad,np.mean(Spectra,axis=0),linewidth=2,c=c[i],label=str(levels[i]*dz + dz/2),ls=ls[n])
        # axs.loglog(k_rad*(levels[i]*(dz/zi) + (dz/zi)/2),spectra/(ustar**2*(levels[i]*(dz/zi) + (dz/zi)/2)),linewidth=2,c=c[i],label=str(levels[i]*dz + dz/2),ls=ls[n])
    
axs.set_xlabel(r'$kz$')
axs.set_ylabel(r'E/$w_*^2$z')

# coef = 1e1 #This is a coefficient that can be adjusted to fit the $k^{-5/3}$ line to the data. You can change this value to see how it affects the fit.
# axs.loglog(k_rad[5:]*(levels[i]*(dz/zi) + (dz/zi)/2),coef*k_rad[5:]**(-5/3)/(ustar**2*(levels[i]*(dz/zi) + (dz/zi)/2)),label=r'$k^{-5/3}$',linestyle='--',color='black')
# coef = 1.5e-5
# axs.loglog(k_rad[:11]*(levels[i]*dz + dz/2),coef*k_rad[:11]**(-1)/(ustar**2*(levels[i]*dz + dz/2)),label=r'$k^{-1}$',linestyle=':',color='black')
axs.legend()

plt.show()

#%%Streamwise spectrum function

def streamwise_spectrum(field_a, dx, level, field_b=None):
    """
    Compute a one-sided streamwise spectrum or cospectrum at one height.

    Parameters
    ----------
    field_a : array_like, shape (nx, ny, nz, nsnap)
        First field, for example u or w.
    dx : float
        Uniform grid spacing in the x direction.
    level : int
        Index of the desired height in the z direction.
    field_b : array_like, shape (nx, ny, nz, nsnap), optional
        Second field. If omitted, compute the autospectrum of field_a.
        If supplied, compute the cospectrum of field_a and field_b.

    Returns
    -------
    k : ndarray, shape (nx // 2 + 1,)
        Streamwise wavenumber in rad per unit of distance.
    spectrum_avg : ndarray, shape (nx // 2 + 1,)
        Spectrum or cospectrum, averaged over y and snapshots.
    spectrum_by_snapshot : ndarray, shape (nx // 2 + 1, nsnap)
        Spectrum or cospectrum averaged over y for each snapshot.
    """
    a = np.asarray(field_a)

    if a.ndim != 4:
        raise ValueError("field_a must have shape (nx, ny, nz, nsnap).")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("dx must be finite and positive.")

    nx, ny, nz, nsnap = a.shape

    if nx < 2 or ny == 0 or nsnap == 0:
        raise ValueError("Need at least 2 x points, 1 y point, and 1 snapshot.")
    if not 0 <= level < nz:
        raise ValueError(f"level must be between 0 and {nz - 1}.")

    if field_b is None:
        b = None
    else:
        b = np.asarray(field_b)
        if b.shape != a.shape:
            raise ValueError("field_b must have the same shape as field_a.")

    # Select the height: resulting shape is (nx, ny, nsnap).
    a_level = a[:, :, level, :]

    # Remove the x mean separately for each y point and snapshot.
    a_prime = a_level - np.mean(a_level, axis=0, keepdims=True)
    A = np.fft.rfft(a_prime, axis=0)

    if b is None:
        cross_power = np.abs(A) ** 2
    else:
        b_level = b[:, :, level, :]
        b_prime = b_level - np.mean(b_level, axis=0, keepdims=True)
        B = np.fft.rfft(b_prime, axis=0)
        cross_power = np.real(np.conj(A) * B)

    # Wavenumbers and one-sided weights.
    Lx = nx * dx
    dk = 2 * np.pi / Lx
    k = 2 * np.pi * np.fft.rfftfreq(nx, d=dx)

    weights = np.full(k.size, 2.0)
    weights[0] = 1.0
    if nx % 2 == 0:
        weights[-1] = 1.0  # Nyquist mode

    # Shape: (n_wavenumbers, ny, nsnap).
    spectrum = weights[:, None, None] * cross_power / (nx**2 * dk)

    spectrum_by_snapshot = np.mean(spectrum, axis=1)
    spectrum_avg = np.mean(spectrum_by_snapshot, axis=1)

    return k, spectrum_avg, spectrum_by_snapshot

#%%Compute streamwise spectrum for multiple heights

nsnap = 30
snap_start = 120000
fig,axs = plt.subplots(1,1,tight_layout=True)
for n,case in enumerate(cases):
    u,v,w,sc = load_output4_snapshots(path+sims[n]+'/output_snap/', nx, ny, nz, nsnap, snap_start)
    
    ustar = np.mean((((mom3D[case][:,:,:,14] - uvpnode2wnode(mom3D[case][:,:,:,0])*mom3D[case][:,:,:,2] - mom3D[case][:,:,:,20])**2 + \
        (mom3D[case][:,:,:,15] - uvpnode2wnode(mom3D[case][:,:,:,1])*mom3D[case][:,:,:,2] - mom3D[case][:,:,:,21])**2)**(1/4))[:,:,0])*uscale
    
    Spectra = 0
    levels = [5,9,13,17,21,25]#,29]#,33]#,37,41,45,49,53,57,61]#,63]
    # levels = [5,30,50]
    cmap = plt.colormaps['viridis']
    c = cmap(np.linspace(0,1,len(levels)))
    
    for i in range(len(levels)):
        k, Suu, Suu_snapshots = streamwise_spectrum(u*uscale, dx, levels[i])
        # axs.loglog(k[:-1],Suu[:-1],linewidth=1,c=c[i],label=str(levels[i]*dz + dz/2),ls=ls[n])
        axs.loglog(k[:-1]*(levels[i]*dz + dz/2),Suu[:-1]/((levels[i]*dz + dz/2)*ustar**2),linewidth=1,c=c[i],label=str(levels[i]*dz + dz/2),ls=ls[n])
        # axs.loglog(k_rad*(levels[i]*(dz/zi) + (dz/zi)/2),spectra/(ustar**2*(levels[i]*(dz/zi) + (dz/zi)/2)),linewidth=2,c=c[i],label=str(levels[i]*dz + dz/2),ls=ls[n])
    
axs.set_xlabel(r'$kz$')
axs.set_ylabel(r'E/$u_*^2$z')

# Adjust these coefficients to position the lines vertically
coef_53 = 1e2
coef_1 = 1e1
kz_ref = np.logspace(0, 1, 200)
axs.loglog(
    kz_ref, coef_53 * kz_ref**(-5/3),
    label=r'$(kz)^{-5/3}$',
    linestyle='--', color='black'
)
kz_ref = np.logspace(-1, 0, 200)
axs.loglog(
    kz_ref, coef_1 * kz_ref**(-1),
    label=r'$(kz)^{-1}$',
    linestyle=':', color='black'
)
axs.legend()
axs.set_ylim(1e-2,1e2)

plt.show()

#%%























