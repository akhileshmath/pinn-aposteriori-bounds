#!/usr/bin/env python3
"""Finite element alternative of Section 4.6: ||u - u_h||_a of the P1 solution on the evaluation meshes.

No network is involved.  Prints the energy error of the conforming P1 finite element solution for the
Poisson and variable-coefficient benchmarks on the unit-square meshes with 32, 64 and 128 cells per side.
    python experiments/fem_reference_error.py
"""
import os
import sys

import numpy as np
import scipy.sparse.linalg as spla

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.a_energy.mesh import unit_square_mesh
from src.a_energy.fem import cell_average, assemble_stiffness, residual_vector, p1_geometry, triangle_rule
PI=np.pi
def a1(p): return np.ones(len(p))
def a2(p): return 1+0.5*np.sin(PI*p[:,0])*np.sin(PI*p[:,1])
def gu1(p):
    x,y=p[:,0],p[:,1]; return np.stack([PI*np.cos(PI*x)*np.sin(PI*y),PI*np.sin(PI*x)*np.cos(PI*y)],1)
def gu2(p):
    x,y=p[:,0],p[:,1]; sx,cx,sy,cy=np.sin(PI*x),np.cos(PI*x),np.sin(PI*y),np.cos(PI*y)
    return np.stack([PI*cx*sy*(1+x**2*y)+sx*sy*2*x*y, PI*sx*cy*(1+x**2*y)+sx*sy*x**2],1)
def f1(p): return 2*PI**2*np.sin(PI*p[:,0])*np.sin(PI*p[:,1])
def f2(p,h=1e-5):
    # f = -div(a grad u) by central differences of flux
    out=np.zeros(len(p))
    for d in range(2):
        e=np.zeros(2); e[d]=h
        out-= (a2(p+e)*gu2(p+e)[:,d]-a2(p-e)*gu2(p-e)[:,d])/(2*h)
    return out
zero=lambda pts:(np.zeros(len(pts)),np.zeros((len(pts),2)))
for name,a,f,gu in [('poisson',a1,f1,gu1),('varcoef',a2,f2,gu2)]:
    for n in [32,64,128]:
        m=unit_square_mesh(n); K=assemble_stiffness(m,cell_average(m,a,4)).tocsr()
        b=residual_vector(m,a,f,zero,6)
        I=m.interior; uh=np.zeros(m.n_nodes)
        uh[I]=spla.spsolve(K[I][:,I].tocsc(),b[I])
        area,grads=p1_geometry(m)
        guh=np.einsum('ckd,ck->cd',grads,uh[m.tris])
        lam,w=triangle_rule(6); P=m.nodes[m.tris]; pts=np.einsum('qk,ckd->cqd',lam,P).reshape(-1,2)
        W=(2*area[:,None]*w[None,:]).reshape(-1)
        diff=gu(pts)-np.repeat(guh,len(w),0)
        print(name,n,'||u-u_h||_a = %.3e'%np.sqrt(np.sum(W*a(pts)*np.sum(diff**2,1))))
