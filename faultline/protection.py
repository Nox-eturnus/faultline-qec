"""Cheap checks on the classical path and what they cost: linear relations among syndrome bits and
their coverage, soundness of the decoder-output consistency check, SECDED and voting references,
and the gate and storage model used to price a checked decoder."""
from hashlib import sha256
import numpy as np

from faultline.decoders.interfaces import Bicycle, Surface, reduce_rows
from faultline.decoders.union_find import inspect


def parity(bits):
    # Packed error difference. Linearity cancels the payload and its original checksum.
    return (np.bitwise_count(bits).sum(axis=1)&1).astype(bool)


def vote(a,b,c):
    return (a & b) | (b & c) | (a & c)


def toric(d):
    # Periodic vertex and face boundaries on horizontal and vertical edges.
    a=np.eye(d,dtype=np.uint8)
    shift=a^np.roll(a,1,axis=1)
    u,v=np.kron(shift,a),np.kron(a,shift)
    return np.hstack((u,v)),np.hstack((v.T,u.T))


def checks(h):
    r,pivots=reduce_rows(h.T.copy())
    free=np.setdiff1d(np.arange(len(h)),pivots)
    rel=np.eye(len(h),dtype=np.uint8)[free]
    rel[:,pivots]=r[:,free].T
    assert len(free)>0 and not (rel@h%2).any()
    assert len(reduce_rows(rel)[1])==len(free)
    return rel


def coverage():
    for family,sizes in (("toric",range(3,22,2)),("bicycle",(72,144))):
        for size in sizes:
            if family=="toric":
                x,z=toric(size)
            else:
                code=Bicycle(size,20000)
                x,z=code.h,code.hz
            assert not (x@z.T%2).any()
            for sector,h in zip("XZ",(x,z)):
                r=checks(h)
                # Every check column of R is the signature of one flipped syndrome bit.
                signatures=(np.eye(len(h),dtype=np.uint8)@r.T)%2
                detected=int(signatures.any(axis=1).sum())
                blind=np.flatnonzero(h[:,0])
                assert len(blind)>1 and not np.bitwise_xor.reduce(signatures[blind],axis=0).any()
                yield dict(code=family,size=size,sector=sector,bits=len(h),relations=len(r),
                           detected=detected,coverage=detected/len(h),
                           verdict="support" if 10*detected>=9*len(h) else "miss",
                           failure=2*detected<len(h),gates=int(r.sum())-1,
                           undetected="+".join(map(str,blind)),matrix=sha256(h.tobytes()).hexdigest(),
                           basis=sha256(r.tobytes()).hexdigest())


def soundness():
    results={}
    for d in (3,5):
        for basis in "XZ":
            g=Surface(d,2000,basis)
            s,_=g.sample(8,0xD400+d)
            y=g.matching(edges=True).decode_batch(s)
            assert not inspect(g,y,s)[1].any()
            i=np.arange(g.e)
            z=y[i%8].copy()
            z[i,i]^=1
            assert inspect(g,z,s[i%8])[1].all()
            assert np.all(g.h.getnnz(axis=0)>0)
            # A logical path has no endpoints in the interior and passes consistency.
            y[:,g.line()]^=1
            assert not inspect(g,y,s)[1].any() and g.logical[g.line()].sum()%2==1
            results[f"{basis}{d}"]=g.e
    for n in (72,144):
        g=Bicycle(n,20000)
        y,_=g.decode(g.h.T.copy())
        assert np.array_equal((y@g.h.T)%2,g.h.T)
        y^=np.eye(n,dtype=np.uint8)
        assert ((y@g.h.T)%2!=g.h.T).any(axis=1).all()
        results[f"BP{n}"]=n
    return results


DATA=[i for i in range(1,72) if i&(i-1)]
PARITIES=[1<<i for i in range(7)]


def secded(data):
    word=np.zeros(72,np.uint8)
    word[DATA]=data
    for mask in PARITIES:
        word[mask]=np.bitwise_xor.reduce(word[np.arange(72)&mask!=0])
    word[0]=np.bitwise_xor.reduce(word)
    return word


def recover(word):
    z=word.copy()
    index=int(np.bitwise_xor.reduce(np.nonzero(z)[0],initial=0))
    if np.bitwise_xor.reduce(z):
        if index>71:
            raise ValueError("unrecoverable")
        z[index]^=1
    elif index:
        raise ValueError("double error")
    return z[DATA]


def redundancy():
    data=np.arange(64,dtype=np.uint8)%2
    word=secded(data)
    assert np.array_equal(recover(word),data)
    for i in range(72):
        z=word.copy()
        z[i]^=1
        assert np.array_equal(recover(z),data)
        for j in range(i):
            bad=z.copy()
            bad[j]^=1
            try:
                recover(bad)
            except ValueError:
                continue
            raise AssertionError((i,j))
    for a in (0,1):
        for i in range(3):
            copies=[a]*3
            copies[i]^=1
            assert vote(*copies)==a
    for w in (24,120,9240,27720):
        # Includes the checksum bit itself.
        for i in range(0,w+1,512):
            ix=np.arange(i,min(w+1,i+512))
            mask=np.zeros((len(ix),(w+8)//8),np.uint8)
            mask[np.arange(len(ix)),ix//8]=1<<(ix%8)
            assert parity(mask).all()
    return dict(secded_single=72,secded_double=2556,votes=6,parity=24+120+9240+27720+4)


def cost(family,v,e,incidence,logical):
    # v trusted input bits, e output bits. Gate figures are incremental.
    if family=="UF":
        state=v*((v-1).bit_length()+2)+2*e
    elif family=="BP":
        state=12*incidence+6*e
    elif family=="matching":
        state=16*e
    else:
        raise ValueError(family)
    storage=v+state+e
    decoder=6*storage
    logic=incidence+v-1+int(family=="UF")
    checker=logic+6*(v+1)
    words=(storage+63)//64
    # 7 Hamming reductions, overall parity and independent read check.
    parity_taps=sum(i.bit_count() for i in DATA)
    enc=parity_taps-7+70
    read=parity_taps+71+7+64*8
    return dict(decoder=family,syndrome=v,correction=e,logical=logical,storage=storage,
                gates=decoder,check_logic=logic,check_inclusive=checker,
                logic_fraction=logic/decoder,fraction=checker/decoder,
                double_fraction=checker/(2*decoder),min_decoder=20*checker+1,
                core_bits=v+2+3*logical,unreplicated_bits=v+2,
                parity_extra=2*v+6,frame_extra=17*logical,
                combined_extra=checker+2*v+6+17*logical,
                tmr_extra=2*decoder+5*e,ecc_extra=words*(48+enc+read),
                ecc_extra_bits=words*8,word_padding=words*64-storage)
