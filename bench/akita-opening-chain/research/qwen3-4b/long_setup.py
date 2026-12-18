"""Build the extended phases and both exact mass tables for the forward audit."""
import math
from pathlib import Path
import numpy as np

def configure(files):
    theta = np.arange(16384)[:,None]*5000000**(-np.arange(0,128,2)/128)
    phase = np.floor(256*np.stack([np.cos(theta),np.sin(theta)])+.5).astype('<i2')
    tau=64*math.sqrt(128)*(26/16)**2
    tables=np.array([[math.floor(m*math.exp(-g/tau)+.5) for g in range(131072)]
                     for m in [4096,32768]],dtype='<u2')
    assert phase[:,:1024].tobytes()==files['device.reg'][287472-262144:287472]
    assert tables[0].tobytes()==files['device.reg'][287472:287472+262144]
    assert not tables[:,32768:].any()
    assert list((tables==0).argmax(axis=1))==[17230,21205]
    assert np.all(tables[:,1:]<=tables[:,:-1])
    files['phase.dat']=phase.tobytes()
    files['mass.dat']=tables.tobytes()
    files['app/main.cu']=Path(__file__).with_name('long.cu').read_bytes()
    k='app/inference.cuh'
    files[k]=(files[k].replace(b'const B* redo){',b'const B* redo,int scale=64){')
                      .replace(b'inc=I(y[i])*64;',b'inc=I(y[i])*scale;'))
    k='app/core.cuh'
    files[k]=files[k].replace(b'D I down(I',b'D double down(double x,unsigned d){return __shfl_down_sync(FULL,x,d);}\nD I down(I')
    files['h100.py']=files['h100.py'].split(b'if proofs:\n')[0]+b"""
os.environ.update(Q4_NPACK='1',Q4_NSPLIT='1',Q4_NFOLD='1')
assert run("long",["./author",source,out])
"""
