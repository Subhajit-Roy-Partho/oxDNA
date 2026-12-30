# round-2 weights and campaigns (amendment A-R2)
import numpy as np, math
import os, sys
W=os.environ['VMMC_R1']+'/'   # round-1 analysis outputs
def p_of(path):
    for l in open(path):
        if l.startswith('p '): return np.array([float(x) for x in l.split()[1:]])
fd=np.array([0.00546723,0.02796098,0.09025271,0.87631908])   # P(d | bond=0), pilot B1r2/dist
A=W+'analysis/'
r72=1.98
for T in (66,72,78):
    pn=p_of(A+'B1_T%d.out'%T)[1:]; pn=pn/pn.sum()
    lnr=math.log(r72)+64600/1.9872*(1/(273.15+T)-1/345.15)
    r=math.exp(lnr); P0=1/(1+r); Pb=1-P0
    with open('B1/weights_T%d.txt'%T,'w') as f:
        f.write('# A-R2: inverse of pre-production P(bond,dist); P(bound)/P(unbound) prior %.3g\n'%r)
        ref=1/(P0*fd[3])
        for d in range(4):
            for n in range(9):
                w=1/(P0*fd[d]) if n==0 else 1/(Pb*pn[n-1])
                f.write('%d %d %.8g\n'%(n,d,w/ref))
D=W+'r2/round1_B3/'
p67=p_of(D+'B3_T67.out'); p73=p_of(D+'B3_T73.out')
for T,p in ((67,p67),(70,np.exp((np.log(p67)+np.log(p73))/2)),(73,p73)):
    p=p/p.sum()
    open('B3/weights_T%d.txt'%T,'w').write('# A-R2: inverse of round-1 state probabilities\n'+''.join('%d %.8g\n'%(n,p[0]/p[n]) for n in range(7)))
def camp(sysn,extra,runs,workers):
    L=['oxdna = '+os.environ['OXDNA']+'','workers = %d'%workers,'chunk_steps = 2000000','print_every = 500','check_every = 50000',
       'print_conf_interval = 2000000','base.interaction_type = DNA','base.delta_translation = 0.22','base.delta_rotation = 0.22','base.verlet_skin = 1.0',
       'base.small_system = 1','base.use_average_seq = 0','base.check_energy_every = 100000','base.check_energy_threshold = 1e-4',
       'file.topology = '+extra,'file.op_file = op.txt','file.seq_dep_file = seq.txt']
    open(sysn+'/camp.txt','w').write('\n'.join(L+runs)+'\n')
camp('B1','duplex8.top',['run = prod/T%d_%s_s%d %dC %d start_%s.conf weights_T%d.txt %s 60000000 2000000'%(T,sd,s,T,s+T*100,sd,T,sd) for s in range(61,67) for T in (72,66,78) for sd in ('assoc','dissoc')],36)
camp('B3','hairpin18.top',['run = prod/T%d_%s_s%d %dC %d start_%s.conf weights_T%d.txt %s 60000000 2000000'%(T,sd,s,T,s+T*100,sd,T,sd) for s in range(61,67) for T in (67,70,73) for sd in ('folded','unfolded')],36)
