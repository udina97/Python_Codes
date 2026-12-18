#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 10:10:15 2026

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

from loadData import load_momentum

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

#%%Simulation parameters

nx = 64
ny = 64
nz = 64

lx = 5120 #2000*np.pi
ly = 5120 #2000*np.pi
lz = 2048 #1000

dx = lx/nx
dy = ly/ny
dz = lz/nz

zi = 1024 #1000
# zbl = 1099
uscale = 1
# wstar = 2.05
Tscale = 300
# qstar = 0.24
x = np.arange(0,nx)*dx
y = np.arange(0,ny)*dy
z_uvp = np.arange(0,nz)*dz + dz/2
z_w = np.arange(0,nz)*dz

#%%Load time series

npoints = 4
nsteps = 36000
nz = 64

idx = [16,48]
idy = [16,48]

sim = 'test_psi23_timing_v2'
path = '/scratch/general/nfs1/u1450851/LES_Sims/'+sim+'/output_twr/'

u_ts = np.zeros((npoints,nz,nsteps))
v_ts = np.zeros((npoints,nz,nsteps))
w_ts = np.zeros((npoints,nz,nsteps))
T_ts = np.zeros((npoints,nz,nsteps))

pt = 0
stop = False

for i in range(len(idx)):
    for j in range(len(idy)):
        u_ts[pt,:,:] = read_tower(path + 'twr_ts_0'+str(idx[i])+'_0'+str(idy[j])+'_u.out', nz)*uscale #in m/s
        v_ts[pt,:,:] = read_tower(path + 'twr_ts_0'+str(idx[i])+'_0'+str(idy[j])+'_v.out', nz)*uscale #in m/s
        w_ts[pt,:,:] = read_tower(path + 'twr_ts_0'+str(idx[i])+'_0'+str(idy[j])+'_w.out', nz)*uscale #in m/s
        T_ts[pt,:,:] = read_tower(path + 'twr_ts_0'+str(idx[i])+'_0'+str(idy[j])+'_sc_001.out', nz)*Tscale #in K
        pt += 1
        if pt == npoints:
            stop = True
            break
    if stop:
        break

dt = 0.1 #in s
freq = 1/dt
time = np.arange(0,u_ts.shape[2])*dt # in s

#%%Plot time series at different heights

fig, axs = plt.subplots(1, 1, tight_layout=True,figsize=(10,3))

for i in range(npoints):
    label_u = 'u' if i == 0 else None
    label_v = 'v' if i == 0 else None
    label_w = 'w' if i == 0 else None

    axs.plot(time, u_ts[i, 0, :], c='k', ls='-', label=label_u)
    axs.plot(time, v_ts[i, 0, :], c='r', ls='-', label=label_v)
    axs.plot(time, w_ts[i, 1, :], c='g', ls='-', label=label_w)

    # axs.plot(time, u_ts[i, nz//2, :], c='k', ls='--')
    # axs.plot(time, v_ts[i, nz//2, :], c='r', ls='--')
    # axs.plot(time, w_ts[i, nz//2, :], c='g', ls='--')

axs.set_xlabel(r't [s]', fontsize=12)
axs.set_ylabel(r'$u_i$ [m/s]', fontsize=12)
axs.legend()
axs.set_xlim(time[0], time[-1])

plt.show()


#%%Plot time averaged vertical profiles

ls = ['--',':','-','-.']

fig,axs = plt.subplots(1,1,tight_layout=True)

for i in range(0,npoints):
    axs.plot(np.mean(u_ts[i,:,:],axis=(1)),z_uvp,c='k',ls=ls[i])
    axs.plot(np.mean(v_ts[i,:,:],axis=(1)),z_uvp,c='g',ls=ls[i])
    axs.plot(np.mean(w_ts[i,:,:],axis=(1)),z_w,c='r',ls=ls[i])

axs.set_ylim(0,z_uvp[-1])
axs.set_xlabel(r'$u_i$',fontsize=12)
axs.set_ylabel(r'$z$',fontsize=12)

plt.show()
















































































