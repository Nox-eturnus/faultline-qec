"""Matching with persistent faults in its priors: unpacking edge-level predictions into logical answers."""
import numpy as np


def unpack(g,packed,s):
    # Work only on occupied bytes. Check every endpoint, including boundaries.
    r,b = np.nonzero(packed)
    i,shift = np.nonzero(np.unpackbits(packed[r,b,None],axis=1,bitorder="little"))
    row,edge=r[i],b[i]*8+shift
    u,v=g.ends[edge].T
    syndrome=np.zeros((len(s),g.n+1),np.uint8)
    np.bitwise_xor.at(syndrome,(row,u),1)
    np.bitwise_xor.at(syndrome,(row,v),1)
    assert np.array_equal(syndrome[:,:-1],s)
    return np.bincount(row[g.logical[edge]>0],minlength=len(s))%2==1


