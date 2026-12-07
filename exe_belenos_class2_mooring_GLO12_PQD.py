#!/usr/bin/env python
#SBATCH -J CLASS2_MOOR
#SBATCH -A cmems
#SBATCH -p normal256 
#SBATCH -N 12
#SBATCH -e NEW_CLASS2_MOOR_hourly_PQD_GLO12V4_202610_job%j.e
#SBATCH -o NEW_CLASS2_MOOR_hourly_PQD_GLO12V4_202610_job%j.o
#SBATCH --ntasks-per-node=12
#SBATCH --time=4:30:00

import shlex,subprocess
import os,sys,getopt
import resource

# ********************** Set Stack unlimited **********************************

resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))


# ********************** Source environnement *********************************

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
pbsworkdir = "/home/ext/mr/smer/regnierc/SAVE/INSTALL/TEP_CLASS2/"
date = 202610
time_step = 'hourly'
system = 'GLO12V4'
old_obs = 'new'

# **************************** Environnement ***********************************
os.chdir(pbsworkdir)
EXE = os.path.join(pbsworkdir,'./exe_colloc_mooring_multi.py')
try : os.remove(os.path.join(pbsworkdir,"OK.flag"))
except : pass
dir_bin="/home/ext/mr/smer/regnierc/anaconda3/envs/env_py38_bis/bin/"
#dir_bin="/home/ext/mr/smer/regnierc/anaconda3/envs/lagrangian_parcels4/bin/"
#dir_bin="/home/ext/mr/smer/regnierc/anaconda3/envs/env_py311/bin/"
# **************************** Python launcher *********************************
nb_process=144
#nb_process=120
os.system(dir_bin+"mpirun -np "+str(nb_process)+" "+dir_bin+"python %s %s %s %s %s" \
        %(EXE, system, date, time_step, old_obs))
