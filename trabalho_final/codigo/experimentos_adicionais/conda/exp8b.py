# Experimento 8b: o experimento 8 sem o sinal do lexico. python3 exp8b.py <semente inicial> <semente final>
from base import *
from multiprocessing import Pool
from itertools import product
D=pd.read_csv(os.environ.get('CONDA_MIN','conda_min.csv')).rename(columns={'nota':'nota_bertweetbr','termo':'termo_catalogo'})
D['termo_catalogo']=0   # lexico desligado
D['tipo']=np.where(D.toxica==1,'explicito','legitima');D['codificada']=0;D['explicita']=D.toxica;D['u_revisor']=0.;D['implicita']=(D.intentClass=='I').astype(int)
AL=('q_learning','sarsa','q_learning_g0','bandido_ucb','bandido_sem_fila','q_diferencial','sarsa_lambda');GF,GQ=grade(2),grade(2,True)
def run(s):
    R=[]
    for prev,(ex,imp) in (('natural',('publica',0)),('4,5%',('oculta',0))):
        rng=np.random.default_rng(s);pt=rng.permutation(D.matchId.unique());te_=D.matchId.isin(pt[:int(.3*len(pt))])   # partidas inteiras no teste
        P=replace(Config(),expira=ex);cj=[]
        for q in(~te_,te_):
            x=D[q]
            if prev!='natural':leg,tox=x[x.toxica==0],x[x.toxica==1];x=pd.concat([leg,tox.iloc[rng.choice(len(tox),int(round(len(leg)*157/3343)),replace=False)]])
            if imp:x=x.assign(codificada=x.implicita,explicita=x.toxica-x.implicita)   # implicita custa o dobro, como a codificada do artigo
            cj.append(preparar(x.reset_index(drop=True),P))
        tr,te=cj;n,m_=len(tr.nota),len(te.nota)
        O=np.array([rng.permutation(m_) for _ in range(5)]);to=np.tile(np.arange(m_,dtype=float),(5,1));r=np.random.default_rng([s,31]);Ot=np.array([r.permutation(n) for _ in range(2)]);tt=np.tile(np.arange(n,dtype=float),(2,1))
        pol={'flex':melhor(GF,tr,Ot,tt,P),'flex_fila':melhor(GQ,tr,Ot,tt,P),'publicar_tudo':np.array([1.01,1.01,0,0,99])}
        for j,a in enumerate(AL):
            m,u,ar=sorteios(np.random.default_rng([s,32,j]),n,3000,200,2);M=Mem(2);treinar(a,M,m,np.tile(np.arange(201.),(3000,1)),u,ar,tr.estado_base,tr.recompensa,tr.recompensa_expira,P,tr.custo_fila);pol[a]=M.Q
        for k,z in pol.items():v=avaliar(z,te,O,to,P);R.append(dict(s=s,prev=prev,expira=ex,implicita_dobro=imp,met=k,rec=v[0],frac_expirada=v[1],tox_publicada=v[2],retida=v[3],fila=v[4],n_teste=m_,tox_teste=int(te.toxica.sum()),par=str(z.round(2).tolist()) if k.startswith('flex') else ''))
    return R
if __name__=='__main__':
    a,b=map(int,sys.argv[1:3])
    with Pool(4) as q:pd.DataFrame(sum(q.map(run,range(a,b),chunksize=1),[])).to_csv(f'exp8b_{a}_{b}.csv',index=False)
