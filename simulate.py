"""Reproduce nine 1D ADE-FDTD plasma slab studies. SI units throughout.
Numba only accelerates the explicit field update loops; it is not a Maxwell solver.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import epsilon_0,mu_0,c,elementary_charge as e,electron_mass as me
from numba import njit
ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
FIG=ROOT/'figures'; DATA=ROOT/'results'
FIG.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
F=1.5e9; W=2*np.pi*F; NE=1e16; NU=2e9; L=.4; Z0=np.sqrt(mu_0/epsilon_0)
NC=epsilon_0*me*W**2/e**2; FP=np.sqrt(NE*e**2/(epsilon_0*me))/(2*np.pi)
def save(name,values,header):
    np.savetxt(DATA/name,values,delimiter=',',header=header,comments='')
def table(name,header,rows):
    with (DATA/name).open('w',newline='') as out:
        w=csv.writer(out); w.writerow(header.split(',')); w.writerows(rows)
def figsave(fig,name):
    fig.tight_layout(); fig.savefig(FIG/name,dpi=170,bbox_inches='tight'); plt.close(fig)
@njit
def march(N,nt,sample,dx,dt,f,density,nu,source,lo,hi,probe,ramp_cycles,steps):
    E=np.zeros(N); H=np.zeros(N-1); J=np.zeros(N)
    ph=np.zeros(N,np.complex128); heat=np.zeros(N); sq=np.zeros(N); sig=np.zeros(nt)
    wp2=density*e**2/(epsilon_0*me); a=(1-nu*dt/2)/(1+nu*dt/2); b=epsilon_0*wp2*dt/(1+nu*dt/2)
    S=c*dt/dx; mur=(S-1)/(S+1); ch=dt/(mu_0*dx); ce=dt/epsilon_0
    for n in range(1,nt+1):
        oldL,oldR=E[0],E[-1]; oldL1,oldR1=E[1],E[-2]
        # Faraday update, with H staggered in space and time.
        for i in range(N-1): H[i]-=ch*(E[i+1]-E[i])
        # Drude auxiliary differential equation and independent heating.
        for i in range(lo,hi):
            jnew=a*J[i]+b*E[i]
            if n>nt-sample and wp2>0 and nu>0:
                heat[i]+=nu/(epsilon_0*wp2)*((jnew+J[i])/2)**2
            J[i]=jnew
        # Ampere update including electron current density.
        for i in range(1,N-1): E[i]-=ce*((H[i]-H[i-1])/dx+J[i])
        phase=2*np.pi*(n%steps)/steps if steps>0 else 2*np.pi*f*n*dt
        ramp=np.sin(np.pi/2*min(n*dt*f/ramp_cycles,1.0))**2
        E[source]+=ramp*np.sin(phase)
        E[0]=oldL1+mur*(E[1]-oldL); E[-1]=oldR1+mur*(E[-2]-oldR)
        sig[n-1]=E[probe]
        if n>nt-sample:
            weight=np.cos(phase)+1j*np.sin(phase)
            for i in range(N):
                ph[i]+=E[i]*weight; sq[i]+=E[i]**2
    return ph*2/sample,heat/sample,np.sqrt(2*sq/sample),sig

def simulate(f,density,nu,dx=.002,mode='power',probes=None):
    """CW source, Mur boundaries, uniform slab 0.6 <= x < 1.0 m."""
    N=round(1.6/dx)+1; x=np.arange(N)*dx; S=.95
    wp2=density*e**2/(epsilon_0*me)
    if mode=='rms':
        dt=S*dx/c; nt=int(np.ceil(60e-9/dt)); time=np.arange(1,nt+1)*dt
        sample=np.count_nonzero(time>=time[-1]-10/f); steps=0; ramp=8
    else:
        steps=int(np.ceil((1/f)/(S*dx/c))); dt=1/(f*steps)
        cycles=max(40,int(np.ceil(80e-9*f))) if mode=='cutoff' else max(60,int(np.ceil(100e-9*f)))
        nt=cycles*steps; sample=(12 if mode=='cutoff' else 16)*steps; ramp=10; time=np.arange(1,nt+1)*dt
    S=c*dt/dx
    if S*S+wp2*dt*dt/4>=1: raise ValueError('Conservative plasma stability limit exceeded')
    ph,heat,rms,sig=march(N,nt,sample,dx,dt,f,density,nu,round(.2/dx),round(.6/dx),round(1./dx),round(1.2/dx),ramp,steps)
    if mode!='power': return x,np.abs(ph) if mode=='cutoff' else rms,time,sig
    if probes is None: probes=[.34,.42,1.14,1.22]
    p=np.rint(np.array(probes)/dx).astype(int)
    k=2/dx*np.arcsin(np.sin(np.pi*f*dt)/S)
    def separate(indices):
        pos=x[indices]-x[indices[0]]
        return np.linalg.solve(np.column_stack((np.exp(1j*k*pos),np.exp(-1j*k*pos))),ph[indices])
    inc,ref=separate(p[:2]); trans,back=separate(p[2:]); P=abs(inc)**2/(2*Z0)
    vals=np.array([abs(ref/inc)**2,abs(trans/inc)**2,heat.sum()*dx/P])
    return dict(R=vals[0],T=vals[1],A=vals[2],vals=vals,error=abs(vals.sum()-1)*100,boundary=abs(back/inc)**2,heating=heat,normalized_heating=heat/P,x=x,dt=dt)

def analytical_solution(f,density,nu):
    """Exact uniform slab surrounded by vacuum; exp(-i omega t)."""
    w=2*np.pi*f; wp2=density*e**2/(epsilon_0*me)
    er=1-wp2/(w*(w+1j*nu)); delta=w/c*np.sqrt(complex(er))*L; u=w/c*L*np.sinc(delta/np.pi)
    D=np.cos(delta)-.5j*(er+1)*u
    R=abs(.5j*(er-1)*u/D)**2; T=abs(1/D)**2; A=1-R-T
    return np.array([R,T,0 if abs(A)<1e-12 else A])

def stage1():
    dx=.002; S=.99; dt=S*dx/c; x=np.arange(801)*dx; E=np.zeros(801); H=np.zeros(800)
    t=np.arange(1,int(np.ceil(5.2e-9/dt))+1)*dt; p=np.zeros((len(t),2)); mur=(S-1)/(S+1)
    idx=[np.argmin(abs(t-v*1e-9)) for v in (1.5,2.5,3.5,4.5)]; snapshots={}
    for j,tj in enumerate(t):
        old=E.copy(); H-=dt/(mu_0*dx)*np.diff(E); E[1:-1]-=dt/(epsilon_0*dx)*np.diff(H)
        E[100]+=np.exp(-.5*((tj-1.2e-9)/.25e-9)**2)
        E[0]=old[1]+mur*(E[1]-old[0]); E[-1]=old[-2]+mur*(E[-2]-old[-1]); p[j]=E[[250,450]]
        if j in idx: snapshots[j]=E.copy()
    def peak(y):
        i=np.argmax(y); return t[i]+.5*(y[i-1]-y[i+1])/(y[i-1]-2*y[i]+y[i+1])*dt
    t1,t2=map(peak,p.T); v=.4/(t2-t1); err=abs(v-c)/c*100
    fig,ax=plt.subplots(2,1,figsize=(10,7))
    for j in idx: ax[0].plot(x,snapshots[j],label=f'{t[j]*1e9:.2f} ns')
    ax[0].axvline(.2,ls=':',color='gray'); ax[0].set(xlabel='Position (m)',ylabel='E (V/m)',title='Vacuum pulse propagation')
    for i in range(2): ax[1].plot(t*1e9,p[:,i],label=f'Probe {i+1}'); ax[1].axvline([t1,t2][i]*1e9,ls='--',color='gray')
    ax[1].set(xlabel='Time (ns)',ylabel='E (V/m)',title='Probe arrival times')
    for a in ax: a.grid(alpha=.3); a.legend()
    figsave(fig,'01_vacuum_fdtd.png'); save('01_vacuum_probe_signals.csv',np.column_stack((t,p)),'time_s,probe1_V_per_m,probe2_V_per_m')
    save('01_vacuum_snapshots.csv',np.column_stack((x,*[snapshots[j] for j in idx])),'position_m,E_1p5ns,E_2p5ns,E_3p5ns,E_4p5ns')
    print('Stage 1 speed, error:',v,err); return err

def stage2():
    runs=[simulate(F,d,n,mode='rms') for d,n in [(0,0),(NE,0),(NE,NU)]]
    x,_,t,_=runs[0]; labels=['Vacuum','Collisionless','Collisional']; fig,ax=plt.subplots(2,1,figsize=(10,7))
    for label,(_,amp,_,sig) in zip(labels,runs):
        ax[0].plot(x,amp,label=label); mask=t>=t[-1]-5/F; ax[1].plot(t[mask]*1e9,sig[mask],label=label)
    ax[0].axvspan(.6,1,alpha=.1,color='purple'); ax[0].set(xlabel='Position (m)',ylabel='Field amplitude (V/m)',title='Drude plasma profiles')
    ax[1].set(xlabel='Time (ns)',ylabel='E (V/m)',title='Transmitted wave')
    for a in ax: a.grid(alpha=.3); a.legend()
    figsave(fig,'02_drude_plasma.png'); save('02_plasma_field_profiles.csv',np.column_stack((x,*[r[1] for r in runs])),'position_m,vacuum,collisionless,collisional')
    save('02_transmitted_signals.csv',np.column_stack((t,*[r[3] for r in runs])),'time_s,vacuum,collisionless,collisional')
    amps=np.array([r[1][600] for r in runs]); print('Stage 2 amplitudes and T:',amps,(amps/amps[0])**2)

def stage3():
    ratios=np.array([.5,.65,.75,.85,.90,.95,1,1.05,1.1,1.2,1.35,1.5,1.67,1.8,2]); trans=[]; profiles={}
    for r in ratios:
        x,v,_,_=simulate(r*FP,0,0,mode='cutoff'); _,s,_,_=simulate(r*FP,NE,0,mode='cutoff'); trans.append((s[600]/v[600])**2)
        if r in [.65,1,1.67]: profiles[r]=s/v[600]
    trans=np.array(trans); fig,ax=plt.subplots(2,1,figsize=(10,8))
    for r,s in profiles.items(): ax[0].plot(x,s,label=f'f/fp = {r}')
    ax[0].axvspan(.6,1,alpha=.1,color='purple'); ax[0].set(xlabel='Position (m)',ylabel='Normalized field amplitude',title='Fields below, at and above cutoff')
    ax[1].semilogy(ratios,100*trans,'o-',label='FDTD'); ax[1].axvline(1,ls='--',color='gray',label='Cutoff'); ax[1].set(xlabel='f/fp',ylabel='Transmission (%)',title='Frequency sweep')
    for a in ax: a.grid(alpha=.3,which='both'); a.legend()
    figsave(fig,'03_plasma_cutoff.png'); save('03_frequency_sweep.csv',np.column_stack((ratios,ratios*FP,trans,100*trans)),'frequency_ratio,frequency_Hz,transmission_fraction,transmission_percent')
    save('03_cutoff_field_profiles.csv',np.column_stack((x,*profiles.values())),'position_m,below_cutoff,at_cutoff,above_cutoff'); print('Stage 3 T:',trans)

def stage4():
    cases=[('Vacuum',F,0,0),('Below cutoff',.65*FP,NE,0),('Above cutoff',F,NE,0),('Collisional',F,NE,NU)]
    runs=[simulate(f,d,n) for _,f,d,n in cases]; vals=np.array([r['vals'] for r in runs]); lab=[r[0] for r in cases]; fig,ax=plt.subplots(2,1,figsize=(10,7)); bottom=np.zeros(len(cases))
    for j,label in enumerate(['Reflection','Transmission','Absorption']): ax[0].bar(lab,100*vals[:,j],bottom=100*bottom,label=label); bottom+=vals[:,j]
    ax[0].axhline(100,ls='--',color='black'); ax[0].set(ylabel='Power fraction (%)',title='Independent power balance')
    r=runs[-1]; ax[1].plot(r['x'],r['normalized_heating'],label='Collisional'); ax[1].axvspan(.6,1,alpha=.1,color='purple'); ax[1].set(xlabel='Position (m)',ylabel='Normalized absorption (1/m)',title='Spatial collisional dissipation')
    for a in ax: a.grid(alpha=.3); a.legend()
    figsave(fig,'04_energy_balance.png'); table('04_energy_balance.csv','case,frequency_Hz,density_m-3,collision_frequency_s-1,R,T,A,balance,balance_error_percent,right_boundary_reflection',[(*case,*r['vals'],sum(r['vals']),r['error'],r['boundary']) for case,r in zip(cases,runs)])
    save('04_power_absorption_profile.csv',np.column_stack((r['x'],r['heating'],r['normalized_heating'])),'position_m,power_density_W_per_m3,normalized_power_density_per_m'); print('Stage 4 collisional:',r['vals'],r['error'])

def sweeps(runs,axis_name,filename,log_trans=False):
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for i,(label,rows) in enumerate(runs.items()):
        for j,name in enumerate(['Reflection','Transmission','Absorption']): ax[0,i].plot(rows[:,0],100*rows[:,j+2],'o-',ms=3,label=name)
        best=np.argmax(rows[:,4]); ax[0,i].scatter(rows[best,0],100*rows[best,4],marker='*',s=90,label='Sampled maximum'); ax[0,i].set(title=label,ylabel='Power fraction (%)')
        ax[1,0].plot(rows[:,0],100*rows[:,3 if log_trans else 4],'o-',ms=3,label=label); ax[1,1].plot(rows[:,0],rows[:,5],'o-',ms=3,label=label)
    ax[1,0].set(title='Transmission comparison' if log_trans else 'Absorption comparison',ylabel='Transmission (%)' if log_trans else 'Absorption (%)')
    if log_trans: ax[1,0].set_yscale('log')
    ax[1,1].set(title='Power balance',ylabel='Energy balance error (%)')
    for a in ax.flat:
        a.axvline(1,color='gray',ls='--'); a.set_xlabel(axis_name); a.grid(alpha=.3); a.legend(fontsize=8)
        if not log_trans: a.set_xscale('symlog',linthresh=.05); a.set_xlim(left=0)
    figsave(fig,filename)

def stage5():
    ratios=np.sort([0,.1,.25,NE/NC,.5,.75,.9,1,1.1,1.25,1.5,2,3]); runs={}
    for nu,label in [(0,'Collisionless'),(NU,'Collisional')]:
        rows=[]
        for r in ratios:
            s=simulate(F,r*NC,nu); rows.append([r,r*NC,*s['vals'],s['error']])
        runs[label]=np.array(rows); save('05_'+label.lower()+'_density_sweep.csv',rows,'density_ratio,density_m-3,R,T,A,balance_error_percent')
    sweeps(runs,'ne/nc','05_density_study.png',True); print('Stage 5 best:',runs['Collisional'][np.argmax(runs['Collisional'][:,4])])

def stage6():
    ratios=np.sort([0,.025,.05,.1,NU/W,.35,.5,.75,1,1.5,2,3,5,10]); runs={}
    for i,d in enumerate([NE,.75*NC],1):
        rows=[]
        for r in ratios:
            s=simulate(F,d,r*W); rows.append([r,r*W,*s['vals'],s['error']])
        runs[f'ne = {d:.3e} m^-3']=np.array(rows); save(f'06_collision_sweep_density_{i}.csv',np.column_stack((np.full(len(rows),d),rows)),'density_m-3,collision_ratio,collision_frequency_s-1,R,T,A,balance_error_percent')
    sweeps(runs,'nu/omega','06_collision_study.png')
    for label,rows in runs.items(): print('Stage 6',label,'best:',rows[np.argmax(rows[:,4])])

def stage7():
    cases=[('Vacuum',F,0,0),('Below cutoff',.65*FP,NE,0),('At cutoff',FP,NE,0),('Above cutoff',F,NE,0),('Collisional',F,NE,NU),('High absorption',F,.75*NC,1.5*W),('Overdense',F,1.5*NC,NU)]
    num=np.array([simulate(f,d,n)['vals'] for _,f,d,n in cases]); exact=np.array([analytical_solution(f,d,n) for _,f,d,n in cases]); errors=100*abs(num-exact)
    table('07_analytical_validation.csv','case,frequency_Hz,density_m-3,collision_frequency_s-1,R_num,T_num,A_num,R_exact,T_exact,A_exact,R_error_pp,T_error_pp,A_error_pp',[(*case,*a,*b,*err) for case,a,b,err in zip(cases,num,exact,errors)])
    fig,ax=plt.subplots(2,2,figsize=(11,8)); pos=np.arange(len(cases)); labels=[r[0] for r in cases]
    for i,a in enumerate(ax.flat[:3]):
        a.bar(pos-.18,100*num[:,i],.36,label='ADE-FDTD'); a.bar(pos+.18,100*exact[:,i],.36,label='Analytical'); a.set(title=['Reflection','Transmission','Absorption'][i],ylabel='Power fraction (%)'); a.legend()
    ax[1,1].bar(pos,errors.max(axis=1)); ax[1,1].axhline(.1,ls='--',color='red',label='0.1 pp target'); ax[1,1].set(title='Maximum absolute error',ylabel='Error (pp)'); ax[1,1].legend()
    for a in ax.flat: a.set_xticks(pos,labels,rotation=30,ha='right'); a.grid(axis='y',alpha=.3)
    figsave(fig,'07_analytical_validation.png'); print('Stage 7 maximum and mean errors (pp):',errors.max(),errors.mean()); return errors.max()

def stability_test(S,strength,N=128,nsteps=120):
    dx=.002; dt=S*dx/c; wp=strength*c/dx; E=1e-6*(-1.)**np.arange(N); H=np.zeros(N); J=np.zeros(N); h=[1.]
    for _ in range(nsteps):
        H-=dt/(mu_0*dx)*(np.roll(E,-1)-E); J+=epsilon_0*wp**2*dt*E; E-=dt/epsilon_0*((H-np.roll(H,1))/dx+J); h.append(np.max(abs(E))/1e-6)
    return np.maximum.accumulate(h),S**2+(wp*dt/2)**2

def grid_solver(f,d,n,dx): return simulate(f,d,n,dx=dx,probes=[.32,.40,1.12,1.20])

def stage8():
    grids=np.array([.008,.004,.002,.001]); cases=[('Standard collisional',NE,NU),('High absorption',.75*NC,1.5*W)]; runs={}; orders=[]
    for i,(label,d,n) in enumerate(cases,1):
        exact=analytical_solution(F,d,n); rows=[]
        for dx in grids:
            s=grid_solver(F,d,n,dx); rows.append([dx,s['dt'],*s['vals'],100*max(abs(s['vals']-exact)),s['error']])
        rows=np.array(rows); runs[label]=rows; order=np.polyfit(np.log(grids),np.log(rows[:,5]),1)[0]; orders.append(order)
        save(f'08_grid_convergence_case_{i}.csv',rows,'dx_m,dt_s,R,T,A,max_error_pp,balance_error_percent'); print('Stage 8',label,'order:',order)
    tests=[('Vacuum S=.95',.95,0),('Vacuum S=1.05',1.05,0),('Plasma S=.90',.90,.8),('Plasma S=.95',.95,.8)]; hist=[]; stab_rows=[]
    for label,S,p in tests:
        h,k=stability_test(S,p); hist.append(h); stab_rows.append([label,S,p,k,h[-1],k<1]); print(label,k,h[-1])
    save('08_stability_results.csv',np.column_stack((np.arange(121),*hist)),'step,vacuum_S095,vacuum_S105,plasma_S090,plasma_S095'); table('08_stability_summary.csv','case,S,wp_dx_over_c,criterion,peak_amplification,predicted_stable',stab_rows)
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for label,rows in runs.items():
        ax[0,0].loglog(1000*grids,rows[:,5],'o-',label=label); ax[0,1].loglog(1000*grids,rows[:,6],'o-',label=label)
    ax[0,0].loglog(1000*grids,runs['High absorption'][-1,5]*(grids/grids[-1])**2,'--',label='Second order')
    ax[0,0].set(title='Grid convergence',ylabel='Maximum error (pp)'); ax[0,1].set(title='Energy balance convergence',ylabel='Balance error (%)')
    for a in ax[0]: a.set_xlabel('Spatial step (mm)')
    for i,((label,_,_),h) in enumerate(zip(tests,hist)): ax[1,i//2].semilogy(h,label=label)
    for a,title in zip(ax[1],['Vacuum stability','Plasma stability']): a.set(title=title,xlabel='Time step',ylabel='Running peak amplification')
    for a in ax.flat: a.grid(alpha=.3,which='both'); a.legend(fontsize=8)
    figsave(fig,'08_convergence_stability.png'); return orders

def stage9():
    dens=np.linspace(.1,3,121); coll=np.geomspace(.025,10,121); rho,nu=np.meshgrid(dens,coll)
    er=1-rho/(1+1j*nu); delta=W/c*np.sqrt(er.astype(complex))*L; u=W/c*L*np.sinc(delta/np.pi); D=np.cos(delta)-.5j*(er+1)*u
    R=abs(.5j*(er-1)*u/D)**2; T=abs(1/D)**2; A=1-R-T
    i,j=np.unravel_index(np.argmax(A),A.shape); lowj=np.where(np.any(A>=.981,axis=0))[0][0]; lowi=np.argmax(A[:,lowj]); designs=[('Previous best',.75,1.5),('Maximum sampled absorption',dens[j],coll[i]),('Lower-density alternative',dens[lowj],coll[lowi])]
    profiles=[]; rows=[]
    for name,r,v in designs:
        exact=analytical_solution(F,r*NC,v*W); coarse=simulate(F,r*NC,v*W); fine=grid_solver(F,r*NC,v*W,.001); x=coarse['x']; p=coarse['normalized_heating']; profiles.append(p)
        front=p[(x>=.6)&(x<.8)].sum()/p.sum(); err=100*max(abs(fine['vals']-exact))
        rows.append([name,r,v,r*NC,v*W,exact[2],coarse['A'],fine['A'],err,fine['error'],front]); print('Stage 9',rows[-1])
    save('09_optimization_map.csv',np.column_stack((rho.ravel(),nu.ravel(),R.ravel(),T.ravel(),A.ravel())),'density_ratio,collision_ratio,R,T,A')
    table('09_design_verification.csv','case,density_ratio,collision_ratio,density_m-3,collision_frequency_s-1,analytical_absorption,FDTD_absorption_2mm,FDTD_absorption_1mm,max_analytical_error_pp,energy_balance_error_percent,front_half_absorption_fraction',rows)
    save('09_power_deposition_profiles.csv',np.column_stack((x,*profiles)),'position_m,previous_best,maximum_absorption,lower_density')
    fig,ax=plt.subplots(2,2,figsize=(12,9))
    for a,values,title,cmap in zip(ax.flat,[A,R,T],['Absorption','Reflection','Transmission'],['viridis','magma','plasma']):
        mesh=a.pcolormesh(dens,coll,100*values,shading='auto',cmap=cmap,vmin=0,vmax=100); fig.colorbar(mesh,ax=a,label='Power fraction (%)')
        for (name,r,v),marker,color in zip(designs,['o','*','D'],['red','white','cyan']): a.scatter(r,v,s=65,marker=marker,c=color,edgecolors='black',label=name)
        a.axvline(1,ls='--',color='white',alpha=.7); a.set(yscale='log',xlabel='ne/nc',ylabel='nu/omega',title=title)
    ax[0,0].legend(fontsize=7,loc='lower right')
    for (name,_,_),p in zip(designs,profiles): ax[1,1].plot(x,p,label=name)
    ax[1,1].axvspan(.6,1,alpha=.1,color='purple'); ax[1,1].axvline(.8,ls='--',color='gray'); ax[1,1].set(xlim=(.55,1.05),xlabel='Position (m)',ylabel='Normalized absorption (1/m)',title='Power deposition'); ax[1,1].legend(fontsize=7); ax[1,1].grid(alpha=.3)
    figsave(fig,'09_plasma_optimization.png'); return rows

def main():
    err=stage1(); stage2(); stage3(); stage4(); stage5(); stage6(); maxerr=stage7(); orders=stage8(); designs=stage9()
    assert err<.001
    assert maxerr<.1
    assert all(1.95<o<2.05 for o in orders)
    assert abs(designs[1][7]-.98374878318)<.0001
    assert designs[1][9]<.03
    print('All five benchmark regression checks passed.')

if __name__=='__main__': main()
