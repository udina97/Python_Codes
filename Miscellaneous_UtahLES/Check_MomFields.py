#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 10:38:20 2026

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
uscale = 0.043
# wstar = 2.05
Tscale = 300
# qstar = 0.24
x = np.arange(0,nx)*dx
y = np.arange(0,ny)*dy
z_uvp = np.arange(0,nz)*dz + dz/2
z_w = np.arange(0,nz)*dz

#%%Load data

path = '/scratch/general/nfs1/u1450851/LES_Sims/'
sims = 'precursor64_1ms'

step = 1500000
bools = False

# aniso = read_checkpoint_aniso(path+sims+'/output_checkpoint/',[step],nx,ny,nz)
tke = read_checkpoint_tke(path+sims+'/output_checkpoint/',[step],nx,ny,nz)
# mom2D[case] = read_checkpoint_sfc_L(path+sims[i]+'/output_checkpoint/',[step],nx,ny)
mom = read_checkpoint_mom(path+sims+'/output_checkpoint/',[step],nx,ny,nz,bools)

#%%Plot profiles of u,v,w

fig,axs = plt.subplots(1,3,tight_layout=True,figsize=(8,4),sharey=True)

axs[0].plot(np.mean(mom['u'][:,:,:nz]*uscale,axis=(0,1)),z_uvp,c='k')
axs[1].plot(np.mean(mom['v'][:,:,:nz]*uscale,axis=(0,1)),z_uvp,c='k')
axs[2].plot(np.mean(mom['w'][:,:,:nz]*uscale,axis=(0,1)),z_w,c='k')

axs[0].set_xlabel(r'$u$ [m/s]', fontsize=12)
axs[1].set_xlabel(r'$v$ [m/s]', fontsize=12)
axs[2].set_xlabel(r'$w$ [m/s]', fontsize=12)

axs[0].set_ylabel(r'$z$ [m]', fontsize=12)

axs[0].set_ylim(0,z_uvp[-1])
fig.suptitle(sims + ' - timestep:' + str(step),fontsize=12)

plt.show()

#%%Plot pcolormesh of u,v,w

fig,axs = plt.subplots(1,3,tight_layout=True,figsize=(14,4),sharey=True)

p1 = axs[0].pcolormesh(x,z_uvp,np.mean(mom['u'][:,:,:nz]*uscale,axis=(1)).T,cmap='viridis')
p2 = axs[1].pcolormesh(x,z_uvp,np.mean(mom['v'][:,:,:nz]*uscale,axis=(1)).T,cmap='viridis')
p3 = axs[2].pcolormesh(x,z_w,np.mean(mom['w'][:,:,:nz]*uscale,axis=(1)).T,cmap='viridis')

axs[0].set_xlabel(r'$x$ [m]', fontsize=12)
axs[1].set_xlabel(r'$x$ [m]', fontsize=12)
axs[2].set_xlabel(r'$x$ [m]', fontsize=12)

axs[0].set_ylabel(r'$z$ [m]', fontsize=12)
axs[0].set_ylim(0,z_uvp[-1])

cbar1 = plt.colorbar(p1)
cbar2 = plt.colorbar(p2)
cbar3 = plt.colorbar(p3)

axs[0].set_title(r'$u$ [m/s]', fontsize=12)
axs[1].set_title(r'$v$ [m/s]', fontsize=12)
axs[2].set_title(r'$w$ [m/s]', fontsize=12)

fig.suptitle(sims + ' - timestep:' + str(step),fontsize=12)

plt.show()




























































