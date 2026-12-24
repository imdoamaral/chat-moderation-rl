from base import *
from scipy import stats
pd.set_option('display.width',250);MARG=1.452
def comp(d):
    d=np.asarray(d,float);se=np.sqrt((1/30+3/7)*d.var(ddof=1));h=stats.t.ppf(.975,29)*se
    return dict(dif=d.mean(),lo=d.mean()-h,hi=d.mean()+h,v=int((d>1e-9).sum()),p=t_corrigido(d,np.zeros(len(d)),.3) if se>0 else 1.,pw=wilcoxon_exato(d,0*d)[0],tost=max(stats.t.sf((d.mean()+MARG)/se,29),stats.t.sf((MARG-d.mean())/se,29)) if se>0 else 0.)
def tab(L,pr):
    T=pd.DataFrame(L);k=np.asarray(pr,bool)
    for q in('p','pw','tost'):T.loc[k,q+'h']=holm(T[k][q])
    return T
def e2(na):
    D=pd.read_csv(f'exp2_a{na}_0_30.csv');assert D.groupby(['mud','met']).s.nunique().eq(30).all();L=[]
    for mu,x in D.groupby('mud'):
        P=x.pivot(index='s',columns='met',values='pos');O=x.pivot(index='s',columns='met',values='on')
        c=x.set_index(['met','s'])[[f'c{i}' for i in range(100)]].groupby('met').mean()
        for m in P:
            u=c.loc[m].to_numpy();est=u[90:].mean();rec=next((i+1 for i in range(50) if u[50+i]>=est-.05*abs(est)),None)
            L.append(dict(mud=mu,met=m,pos=P[m].mean(),on=O[m].mean(),fim=est,rec_mil=rec,**comp(P[m]-P.regra_reajustada),d_cong=(P[m]-P.regra_congelada).mean(),d_on=(O[m]-O.regra_reajustada).mean()))
    T=tab(L,pd.DataFrame(L).met.isin(['q_learning','sarsa']));return D,T
if __name__=='__main__':
    for na in(2,3):
        D,T=e2(na);print('== exp2 acoes',na);print(T.round(3).to_string());T.to_csv(f'tabela_exp2_a{na}.csv',index=False)
        print(D[D.mud==D.mud.iloc[0]].groupby('met').cfg.value_counts().to_string()) if na==2 else 0
    D=pd.read_csv('exp3_0_30.csv');L=[]
    for (e,t,x),z in D.groupby(['emb','tempo','expira']):
        P=z.pivot(index='s',columns='met',values='rec');M=z.groupby('met')[['tox_publicada','fila','frac_expirada','retida']].mean()
        for m in P:L.append(dict(emb=e,tempo=t,expira=x,met=m,rec=P[m].mean(),**comp(P[m]-P.flex_fila),d_flex=(P[m]-P.flex).mean(),p_flex=comp(P[m]-P.flex)['p'],d_ucb=(P[m]-P.bandido_ucb).mean(),p_ucb=comp(P[m]-P.bandido_ucb)['p'],**M.loc[m]))
    T=pd.DataFrame(L);T=tab(L,(T.emb==0)&T.met.isin(['q_learning','sarsa']));print(T.round(3).to_string());T.to_csv('tabela_exp3.csv',index=False)
    for t in(0,1):
        for x in('oculta','publica'):
            f=lambda e:D[(D.emb==e)&(D.tempo==t)&(D.expira==x)].pivot(index='s',columns='met',values='rec')
            for m in('q_learning','sarsa'):r=comp((f(0)[m]-f(0).flex_fila)-(f(1)[m]-f(1).flex_fila));print('interacao',t,x,m,round(r['dif'],2),round(r['p'],3))
