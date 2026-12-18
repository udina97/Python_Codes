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
sims = ['H_1_64','H_4_64','H_9_64']#,'P_1_64','P_4_64','P_9_64']
simsA = ['H_1_64_A','H_4_64_A','H_9_64_A']#,'P_1_64_A','P_4_64_A','P_9_64_A']

step = 216000
time_ext = '30_v2min'
bools = [False,False]
c = ['lightcoral','firebrick','red','lightgreen','limegreen','green']

#%%Velocity profile plots

wstar = {}; zbl = {}; ustar = {}; wT0 = {}; Tstar = {}

for i,case in enumerate(sims):
    
    mom3D = xr.open_dataarray(path+sims[i]+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
    sc3D = xr.open_dataarray(path+sims[i]+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc').data
    mom2D = xr.open_dataarray(path+sims[i]+'/data/Momentum2D/Data_Momentum_2D_'+str(time_ext)+'.nc').data
    sc2D = xr.open_dataarray(path+sims[i]+'/data/Scalar2D/Data_Scalar_2D_'+str(time_ext)+'.nc').data
    
    dTdz = vertical_derivative(sc3D[:,:,:,0], dz/zi)
    zbl[case] = np.mean(np.argmax(dTdz[:,:,1:],axis=(2))*dz)
    # print(f'Mean BL height for {case}:', zbl[case])
    wT0[case] = np.mean(sc2D[:,:,-1]*uscale*Tscale)
    # print(f'Mean surface wT for {case}:',wT0[case])
    wstar[case] = (np.cbrt(9.81*((wT0[case]))*zbl[case]/(np.mean(sc2D[:,:,-2])*Tscale)))
    # wstar = sc2D[:,:,0]*uscale
    # print(f'Mean w* at the surface for {case}:',np.mean(wstar))
    ustar[case] = np.mean((((mom3D[:,:,0,20])**2 + (mom3D[:,:,0,21])**2)**(1/4))*uscale)
    # print(f'Mean u* at the surface for {case}:',np.mean(ustar[case]))
    Tstar[case] = np.mean(sc2D[:,:,-1]*uscale*Tscale)/wstar[case]
    # print(f'Mean T* at the surface for {case}:',np.mean(Tstar[case]))
    
for i,case in enumerate(simsA):
    
    mom3D = xr.open_dataarray(path+simsA[i]+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
    sc3D = xr.open_dataarray(path+simsA[i]+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc').data
    mom2D = xr.open_dataarray(path+simsA[i]+'/data/Momentum2D/Data_Momentum_2D_'+str(time_ext)+'.nc').data
    sc2D = xr.open_dataarray(path+simsA[i]+'/data/Scalar2D/Data_Scalar_2D_'+str(time_ext)+'.nc').data
    
    dTdz = vertical_derivative(sc3D[:,:,:,0], dz/zi)
    zbl[case] = np.mean(np.argmax(dTdz[:,:,1:],axis=(2))*dz)
    # print(f'Mean BL height for {case}:', zbl[case])
    wT0[case] = np.mean(sc2D[:,:,-1]*uscale*Tscale)
    # print(f'Mean surface wT for {case}:',wT0[case])
    wstar[case] = (np.cbrt(9.81*((wT0[case]))*zbl[case]/(np.mean(sc2D[:,:,-2])*Tscale)))
    # wstar = sc2D[:,:,0]*uscale
    # print(f'Mean w* at the surface for {case}:',np.mean(wstar))
    ustar[case] = np.mean((((mom3D[:,:,0,20])**2 + (mom3D[:,:,0,21])**2)**(1/4))*uscale)
    # print(f'Mean u* at the surface for {case}:',np.mean(ustar[case]))
    Tstar[case] = np.mean(sc2D[:,:,-1]*uscale*Tscale)/wstar[case]
    # print(f'Mean T* at the surface for {case}:',np.mean(Tstar[case]))

#%% Surface temperature

fig,axs = plt.subplots(1,1,tight_layout=True)

axs.pcolormesh(x,y,sc2D[:,:,-2]*Tscale,cmap='hot_r', vmin=280,vmax=300)

plt.show()

#%%wstar over ustar indicates the relative importance of buoyancy to shear

for cases in (sims, simsA):
    for i,case in enumerate(cases):
        print(f'w*/u* for {case}:',wstar[case]/ustar[case])

#%%Plot velocity profiles

fig,axs = plt.subplots(1,3,tight_layout=True,sharey=True)

for i,case in enumerate(sims):
    ls = '--' if case.endswith('A') else '-'
    mom3D = xr.open_dataarray(path+sims[i]+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
    
    axs[0].plot(np.mean(mom3D[:,:,:,0]*uscale,axis=(0,1))/wstar[case],z_uvp/zbl[case],c=c[i],label='u',ls=ls)
    axs[1].plot(np.mean(mom3D[:,:,:,1]*uscale,axis=(0,1))/wstar[case],z_uvp/zbl[case],c=c[i],label='v',ls=ls)
    axs[2].plot(np.mean(mom3D[:,:,:,2]*uscale,axis=(0,1))/wstar[case],z_w/zbl[case],c=c[i],label='w',ls=ls)
    
for i,case in enumerate(simsA):
    ls = '--' if case.endswith('A') else '-'
    mom3D = xr.open_dataarray(path+simsA[i]+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
    
    axs[0].plot(np.mean(mom3D[:,:,:,0]*uscale,axis=(0,1))/wstar[case],z_uvp/zbl[case],c=c[i],label='u',ls=ls)
    axs[1].plot(np.mean(mom3D[:,:,:,1]*uscale,axis=(0,1))/wstar[case],z_uvp/zbl[case],c=c[i],label='v',ls=ls)
    axs[2].plot(np.mean(mom3D[:,:,:,2]*uscale,axis=(0,1))/wstar[case],z_w/zbl[case],c=c[i],label='w',ls=ls)

axs[0].set_xlabel(r'$u/w_*$',fontsize=12)
axs[1].set_xlabel(r'$v/w_*$',fontsize=12)
axs[2].set_xlabel(r'$w/w_*$',fontsize=12)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_ylim(0,1.5)
for i in range(len(axs)):
    axs[i].axhline(1,ls=':',c='k')
fig.suptitle(f'NA - and A --',fontsize=12)
plt.show()

#%%Compute variance and covariance profiles

fig,axs = plt.subplots(1,6,tight_layout=True,figsize=(14,4),sharey=True)

for cases in (sims, simsA):
    for i,case in enumerate(cases):
        ls = '--' if case.endswith('A') else '-'
        mom3D = xr.open_dataarray(
            path+case+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc'
        ).data
        tke3D = xr.open_dataarray(
            path+case+'/data/TKE_SGS_3D/Data_tke_sgs_'+str(time_ext)+'.nc'
        ).data

        uu = mom3D[:,:,:,4] - mom3D[:,:,:,0]**2 - mom3D[:,:,:,16] + (2/3)*tke3D[:,:,:,1]
        vv = mom3D[:,:,:,5] - mom3D[:,:,:,1]**2 - mom3D[:,:,:,17] + (2/3)*tke3D[:,:,:,1]
        ww = (mom3D[:,:,:,6] - mom3D[:,:,:,2]**2
              - uvpnode2wnode(mom3D[:,:,:,18])
              + uvpnode2wnode((2/3)*tke3D[:,:,:,1]))
        uv = mom3D[:,:,:,13] - mom3D[:,:,:,0]*mom3D[:,:,:,1] - mom3D[:,:,:,19]
        uw = (mom3D[:,:,:,14] - uvpnode2wnode(mom3D[:,:,:,0])*mom3D[:,:,:,2]
              - mom3D[:,:,:,20])
        vw = (mom3D[:,:,:,15] - uvpnode2wnode(mom3D[:,:,:,1])*mom3D[:,:,:,2]
              - mom3D[:,:,:,21])

        scale = wstar[case]**2
        axs[0].plot(np.mean(uu*uscale**2,axis=(0,1))/scale,z_uvp/zbl[case],c=c[i],ls=ls)
        axs[1].plot(np.mean(vv*uscale**2,axis=(0,1))/scale,z_uvp/zbl[case],c=c[i],ls=ls)
        axs[2].plot(np.mean(ww*uscale**2,axis=(0,1))/scale,z_w/zbl[case],c=c[i],ls=ls)
        axs[3].plot(np.mean(uv*uscale**2,axis=(0,1))/scale,z_uvp/zbl[case],c=c[i],ls=ls)
        axs[4].plot(np.mean(uw*uscale**2,axis=(0,1))/scale,z_w/zbl[case],c=c[i],ls=ls)
        axs[5].plot(np.mean(vw*uscale**2,axis=(0,1))/scale,z_w/zbl[case],c=c[i],ls=ls)

axs[0].set_ylim(0,1.5)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_xlabel(r'$uu/w_*^2$',fontsize=12)
axs[1].set_xlabel(r'$vv/w_*^2$',fontsize=12)
axs[2].set_xlabel(r'$ww/w_*^2$',fontsize=12)
axs[3].set_xlabel(r'$uv/w_*^2$',fontsize=12)
axs[4].set_xlabel(r'$uw/w_*^2$',fontsize=12)
axs[5].set_xlabel(r'$vw/w_*^2$',fontsize=12)
for i in range(len(axs)):
    axs[i].axhline(1,ls=':',c='k')
fig.suptitle('NA - and A --',fontsize=12)
plt.show()

#%%Plot temperature variance and covariance

fig,axs = plt.subplots(1,3,tight_layout=True,sharey=True)

for cases in (sims, simsA):
    for i,case in enumerate(cases):
        ls = '--' if case.endswith('A') else '-'
        mom3D = xr.open_dataarray(
            path+case+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc'
        ).data
        sc3D = xr.open_dataarray(
            path+case+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc'
        ).data
        sc2D = xr.open_dataarray(
            path+case+'/data/Scalar2D/Data_Scalar_2D_'+str(time_ext)+'.nc'
        ).data

        TT = sc3D[:,:,:,1] - sc3D[:,:,:,0]**2
        wT = (sc3D[:,:,:,4] - mom3D[:,:,:,2]*uvpnode2wnode(sc3D[:,:,:,0])
              - sc3D[:,:,:,7])

        axs[0].plot(np.mean(sc3D[:,:,:,0],axis=(0,1))*Tscale,z_uvp/zbl[case],c=c[i],ls=ls)
        axs[1].plot(np.mean(TT,axis=(0,1))*(Tscale**2)/Tstar[case]**2,z_uvp/zbl[case],c=c[i],ls=ls)
        axs[2].plot(np.mean(wT,axis=(0,1))/np.mean(sc2D[:,:,-1]),z_w/zbl[case],c=c[i],ls=ls)

axs[0].set_ylim(0,1.5)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_xlabel(r'$\theta$ [K]',fontsize=12)
axs[1].set_xlabel(r'$\theta^{\prime 2}/T_*^2$',fontsize=12)
axs[2].set_xlabel(r"$\overline{w'\theta'}/Q_s$",fontsize=12)
for i in range(len(axs)):
    axs[i].axhline(1,ls=':',c='k')
fig.suptitle('NA - and A --',fontsize=12)
plt.show()

#%%Plot third order vertical velocity moment

fig,axs = plt.subplots(1,2,tight_layout=True,sharey=True)

for cases in (sims, simsA):
    for i,case in enumerate(cases):
        ls = '--' if case.endswith('A') else '-'
        mom3D = xr.open_dataarray(
            path+case+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc'
        ).data

        w3 = (mom3D[:,:,:,9] - 3*mom3D[:,:,:,2]*mom3D[:,:,:,6]
              + 2*mom3D[:,:,:,2]**3)
        ww = mom3D[:,:,:,6] - mom3D[:,:,:,2]**2

        axs[0].plot(np.mean(w3*uscale**3,axis=(0,1))/wstar[case]**3,
                    z_w/zbl[case],c=c[i],ls=ls)
        axs[1].plot(np.mean(w3,axis=(0,1))/np.mean(ww,axis=(0,1))**(3/2),
                    z_w/zbl[case],c=c[i],ls=ls)

axs[0].set_ylim(0,1.5)
axs[0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0].set_xlabel(r"$w'^3/w_*^3$",fontsize=12)
axs[1].set_xlabel(r'$Sk_w$',fontsize=12)
for i in range(len(axs)):
    axs[i].axhline(1,ls=':',c='k')
fig.suptitle('NA - and A --',fontsize=12)
plt.show()

#%%Using snapshots and RAV to compute fluctuations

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

#%%Recreate Figure 3 from Ghannam 2017

nsnap = 15
snap_start = 273000
fig,axs = plt.subplots(3,2,tight_layout=True,sharey=True,figsize=(8,10))
for cases in (sims,simsA):
    for n,case in enumerate(cases):
        ls = '--' if case.endswith('A') else '-'
        mom3D = xr.open_dataarray(path+case+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
        sc3D = xr.open_dataarray(path+case+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc').data
        u,v,w,sc = load_output4_snapshots(path+case+'/output_snap/', nx, ny, nz, nsnap, snap_start)
        
        up = np.zeros((nx,ny,nz,nsnap))
        vp = np.zeros_like(up)
        wp = np.zeros_like(up)
        scp = np.zeros_like(up)
        for s in range(nsnap):
            up[:,:,:,s] = u[:,:,:,s] - mom3D[:,:,:,0]
            vp[:,:,:,s] = v[:,:,:,s] - mom3D[:,:,:,1]
            wp[:,:,:,s] = w[:,:,:,s] - mom3D[:,:,:,2]
            scp[:,:,:,s] = sc[:,:,:,0,s] - sc3D[:,:,:,0]

        w2 = wp**2
        sc2 = scp**2
        w3 = wp**3
        sc3 = scp**3
        w2sc = wp**2*scp
        sc2w = scp**2*wp
        
        axs[0,0].plot(np.mean(np.mean(w2*uscale**2,axis=(3)),axis=(0,1))/wstar[case]**2,z_w/zbl[case],c=c[n],ls=ls)
        axs[0,1].plot(np.mean(np.mean(sc2*Tscale**2,axis=(3)),axis=(0,1))/Tstar[case]**2,z_uvp/zbl[case],c=c[n],ls=ls)
        axs[1,0].plot(np.mean(np.mean(w3*uscale**3,axis=(3)),axis=(0,1))/wstar[case]**3,z_w/zbl[case],c=c[n],ls=ls)
        axs[1,1].plot(np.mean(np.mean(sc3*Tscale**3,axis=(3)),axis=(0,1))/Tstar[case]**3,z_uvp/zbl[case],c=c[n],ls=ls)
        axs[2,0].plot(np.mean(np.mean(w2sc*uscale**2*Tscale,axis=(3)),axis=(0,1))/wstar[case]**2/Tstar[case],z_w/zbl[case],c=c[n],ls=ls)
        axs[2,1].plot(np.mean(np.mean(sc2w*Tscale**2*uscale,axis=(3)),axis=(0,1))/Tstar[case]**2/wstar[case],z_uvp/zbl[case],c=c[n],ls=ls)

axs[0,0].set_ylim(0,1.5)
axs[0,1].set_xlim(0,50)
axs[1,1].set_xlim(-100,100)
axs[0,0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[1,0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[2,0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0,0].set_xlabel(r"$w'^2/w_*^2$",fontsize=12)
axs[0,1].set_xlabel(r"$T'^2/T_*^2$",fontsize=12)
axs[1,0].set_xlabel(r"$w'^3/w_*^3$",fontsize=12)
axs[1,1].set_xlabel(r"$T'^3/T_*^3$",fontsize=12)
axs[2,0].set_xlabel(r"$w'^2T'/w_*^2T_*$",fontsize=12)
axs[2,1].set_xlabel(r"$T'^2w'/T_*^2w_*$",fontsize=12)
axes = axs.flatten()
for ax in axes:
    ax.axhline(1,ls=':',c='k')

fig.suptitle('NA - and A --',fontsize=12)
plt.show()

#%%Recreating Figure 4 from Ghannam 2017

nsnap = 15
snap_start = 273000
fig,axs = plt.subplots(2,2,tight_layout=True,sharey=True,figsize=(8,10))
for cases in (sims,simsA):
    for n,case in enumerate(cases):
        ls = '--' if case.endswith('A') else '-'
        mom3D = xr.open_dataarray(path+case+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
        sc3D = xr.open_dataarray(path+case+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc').data
        u,v,w,sc = load_output4_snapshots(path+case+'/output_snap/', nx, ny, nz, nsnap, snap_start)
        
        up = np.zeros((nx,ny,nz,nsnap))
        vp = np.zeros_like(up)
        wp = np.zeros_like(up)
        scp = np.zeros_like(up)
        for s in range(nsnap):
            up[:,:,:,s] = u[:,:,:,s] - mom3D[:,:,:,0]
            vp[:,:,:,s] = v[:,:,:,s] - mom3D[:,:,:,1]
            wp[:,:,:,s] = w[:,:,:,s] - mom3D[:,:,:,2]
            scp[:,:,:,s] = sc[:,:,:,0,s] - sc3D[:,:,:,0]
        
        w3 = wp**3
        sc3 = scp**3
        w2sc = wp**2*scp
        sc2w = scp**2*wp
        sigma2_w = wp**2
        sigma2_T = scp**2
        
        axs[0,0].plot(np.mean(np.mean(w3,axis=(3)),axis=(0,1))/np.mean(np.mean(sigma2_w,axis=(3)),axis=(0,1))**(3/2),z_w/zbl[case],c=c[n],ls=ls)
        axs[0,1].plot(np.mean(np.mean(sc3,axis=(3)),axis=(0,1))/np.mean(np.mean(sigma2_T,axis=(3)),axis=(0,1))**(3/2),z_w/zbl[case],c=c[n],ls=ls)
        axs[1,0].plot(np.mean(np.mean(w2sc,axis=(3)),axis=(0,1))/np.mean(np.mean(sigma2_w*np.sqrt(sigma2_T),axis=(3)),axis=(0,1)),z_w/zbl[case],c=c[n],ls=ls)
        axs[1,1].plot(np.mean(np.mean(sc2w,axis=(3)),axis=(0,1))/np.mean(np.mean(sigma2_T*np.sqrt(sigma2_w),axis=(3)),axis=(0,1)),z_w/zbl[case],c=c[n],ls=ls)
        
        
axs[0,0].set_ylim(0,1.5)
# axs[0,1].set_xlim(0,50)
# axs[1,1].set_xlim(-100,100)
axs[0,0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[1,0].set_ylabel(r'$z/z_i$',fontsize=12)
axs[0,0].set_xlabel(r"$M_{03}$",fontsize=12)
axs[0,1].set_xlabel(r"$M_{30}$",fontsize=12)
axs[1,0].set_xlabel(r"$M_{12}$",fontsize=12)
axs[1,1].set_xlabel(r"$M_{21}$",fontsize=12)
axes = axs.flatten()
for ax in axes:
    ax.axhline(1,ls=':',c='k')
fig.suptitle('NA - and A --',fontsize=12)
plt.show()

#%%Dissipation profile

fig,axs = plt.subplots(1,1,tight_layout=True,figsize=(4,6))

for cases in (sims,simsA):
    for n,case in enumerate(cases):
        tke3D = xr.open_dataarray(path+case+'/data/TKE_SGS_3D/Data_tke_sgs_'+str(time_ext)+'.nc').data
        # diss = 0.93*(tke3D[:,:,:,1]*uscale**2)**(3/2)/((1.5*(dx)*1.5*(dy)*(dz))**(1/3))
        diss = tke3D[:,:,:,4]*uscale**3/zi
        axs.plot(np.mean(diss,axis=(0,1))*zbl[case]/wstar[case]**3,z_uvp/zbl[case],c=c[n],ls='--' if case.endswith('A') else '-')
axs.set_ylim(0,1.5)
axs.set_xlim(0,1)
axs.set_xlabel(r'$\epsilon z_i/w_*^3$',fontsize=12)
axs.set_ylabel(r'$z/z_i$',fontsize=12)
plt.show()

#%%Kurtosis

fig,axs = plt.subplots(1,1,tight_layout=True,figsize=(4,6))

for cases in (sims,simsA):
    for n,case in enumerate(cases):
        mom3D = xr.open_dataarray(path+case+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
        w2 = mom3D[:,:,:,6] - mom3D[:,:,:,2]**2
        w4 = mom3D[:,:,:,12] - 4*mom3D[:,:,:,2]*mom3D[:,:,:,9] + 6*mom3D[:,:,:,2]**2*mom3D[:,:,:,6] - 3*mom3D[:,:,:,2]**4
        axs.plot(np.mean(w4,axis=(0,1))/np.mean(w2,axis=(0,1))**2,z_w/zbl[case],c=c[n],ls='--' if case.endswith('A') else '-')
axs.set_ylim(0,1.5)
axs.set_xlim(0,10)
axs.set_xlabel(r'$Ku_w$',fontsize=12)
axs.set_ylabel(r'$z/z_i$',fontsize=12)
plt.show()

#%%
# mom3D = dict(); tke3D = dict(); mom2D = dict(); aniso3D = dict(); sc3D = dict(); sc2D = dict()

# for i,case in enumerate(cases):
#     aniso3D[case] = xr.open_dataarray(path+sims[i]+'/data/Anisotropy/Data_Anisotropy_'+str(step)+'.nc').data
#     mom3D[case] = xr.open_dataarray(path+sims[i]+'/data/Momentum3D/Data_Momentum_'+str(time_ext)+'.nc').data
#     sc3D[case] = xr.open_dataarray(path+sims[i]+'/data/Scalar3D/Data_Scalar_'+str(time_ext)+'.nc').data
#     tke3D[case] = xr.open_dataarray(path+sims[i]+'/data/TKE_SGS_3D/Data_tke_sgs_'+str(time_ext)+'.nc').data
#     mom2D[case] = xr.open_dataarray(path+sims[i]+'/data/Momentum2D/Data_Momentum_2D_'+str(time_ext)+'.nc').data
#     sc2D[case] = xr.open_dataarray(path+sims[i]+'/data/Scalar2D/Data_Scalar_2D_'+str(time_ext)+'.nc').data

# aniso_C = dict(); tke_C = dict(); mom_C = dict()

# for i,case in enumerate(cases):
#     aniso_C[case] = read_checkpoint_aniso(path+sims[i]+'/output_checkpoint/',[step],nx,ny,nz)
#     tke_C[case] = read_checkpoint_tke(path+sims[i]+'/output_checkpoint/',[step],nx,ny,nz)
#     # mom2D[case] = read_checkpoint_sfc_L(path+sims[i]+'/output_checkpoint/',[step],nx,ny)
#     mom_C[case] = read_checkpoint(path+sims[i]+'/output_checkpoint/',[step],nx,ny,nz,bools[i])
