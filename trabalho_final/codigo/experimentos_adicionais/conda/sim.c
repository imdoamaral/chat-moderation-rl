/* Simulador compilado dos experimentos 2 e 3. Mesma dinamica de ambiente.py/agentes.py, com relogio tau por mensagem:
   tau=t reproduz o moderador por mensagem; tau=tempo/intervalo medio da transmissao da o moderador por tempo. */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#define NS 50
static const int NIV_[12]={0,1,1,2,2,2,3,3,3,3,3,4};
static inline int niv(int f){return f>=11?4:NIV_[f];}
static inline long J(double tau,int k){double z=ceil((tau-(k-1))/k);return z<0?0:(long)z;}
static uint64_t sm;static double ur(void){uint64_t z=(sm+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return ((z^(z>>31))>>11)*0x1.0p-53;}
enum{Q_=0,SARSA=1,G0=2,UCB=3,SEMFILA=4,DIF=5,LAMBDA=6,DYNA=7};
static int argm(const double*q,int na){int b=0;for(int i=1;i<na;i++)if(q[i]>q[b])b=i;return b;}
/* R: nreg tabelas (n x 3); reg troca em t>=tmuda. snap: a cada `cada` passos grava Q (se cada>0). passo fixo se expo==0.
   desc<1: contagens do UCB com desconto por contexto. mem: esquecimento do modelo do Dyna. */
void treinar(int alg,int E,int T,int na,const int*msgs,const double*tau,const double*u,const int*ar,const int*base,int n,
  const double*R,const double*Rexp,int tmuda,double cf,int k,int prazo,double eps,double alfa,double expo,double gama,
  double eta,double lam,int nplan,double mem,double desc,double amp,uint64_t seed,int continuo,int porpasso,
  double*Q,double*N,double*media,int cada,double*snap,double*rew){
  sm=seed;int sf=alg==SEMFILA,med=alg==UCB||sf;if(alg==G0||med)gama=0;
  double *D=0,*SR=0,*TT=0;int vis[NS*3],nv=0;double tr[NS*3];
  if(alg==DYNA){D=calloc(NS*3*(NS+1),8);SR=calloc(NS*3,8);TT=calloc(NS*3,8);
    if(media[1]!=0){memcpy(D,media+2,NS*3*(NS+1)*8);memcpy(SR,media+2+NS*3*(NS+1),NS*3*8);memcpy(TT,media+2+NS*3*(NS+2),NS*3*8);for(int i=0;i<NS*na;i++)if(TT[i]>0)vis[nv++]=i;}}
  #define CX(s) (sf?((s)/5)*5:(s))
  #define PASSO(i) (expo==0?alfa:alfa/pow(N[i],expo))
  int is=0;
  for(int e=0;e<E;e++){const int*m=msgs+(long)e*(T+1);const double*ta=tau+(long)e*(T+1),*uu=u+(long)e*(T+1);const int*aa=ar+(long)e*(T+1);
    int f=0;double tot=0;int s=base[m[0]],a;memset(tr,0,sizeof tr);
    #define ESC(s,t,a) {int x=CX(s);double*q=Q+x*na;if(alg==UCB){double*v=N+x*na;int im=0;double sv=0;for(int i=0;i<na;i++){sv+=v[i];if(v[i]<v[im])im=i;}\
      if(v[im]<=1e-9)a=im;else{double b=-1e300;a=0;double l=log(sv);if(l<0)l=0;for(int i=0;i<na;i++){double z=q[i]+amp*sqrt(2*l/v[i]);if(z>b){b=z;a=i;}}}}\
      else a=uu[t]<eps?aa[t]:argm(q,na);}
    ESC(s,0,a)
    for(int t=0;t<T;t++){int i=m[t];const double*RR=R+(t>=tmuda?(long)n*3:0),*RE=Rexp+(t>=tmuda?n:0);double r;long j0=J(ta[t],k);
      if(a==1){double w=(double)k*j0+k-1+(double)f*k-ta[t];if(w>prazo)r=RE[i];else{r=RR[i*3+1]+(porpasso?0:cf*w);f++;}}else r=RR[i*3+a];
      long c=J(ta[t+1],k)-j0;if(c>=f)f=0;else f-=c;
      if(porpasso)r+=cf*f; /* cada mensagem na fila custa a cada passo */
      tot+=r;int s2=base[m[t+1]]+niv(f),a2;ESC(s2,t+1,a2)
      int fim=!continuo&&t==T-1,x=CX(s)*na+a;
      if(alg==UCB&&desc<1)for(int b=0;b<na;b++)N[CX(s)*na+b]*=desc;
      N[x]+=1;double*q2=Q+s2*na;
      if(alg==DIF){double p=PASSO(x)*(r-media[0]+q2[argm(q2,na)]-Q[x]);Q[x]+=p;media[0]+=eta*p;}
      else if(alg==LAMBDA){double er=r+(fim?0:gama*q2[a2])-Q[x];for(int b=0;b<NS*na;b++)tr[b]*=gama*lam;tr[x]=1;for(int b=0;b<NS*na;b++)if(tr[b]>1e-4)Q[b]+=PASSO(b)*er*tr[b];}
      else{double al=(fim||gama==0)?r:r+gama*(alg==SARSA?q2[a2]:q2[argm(q2,na)]);
        if(med)Q[x]+=(al-Q[x])/N[x];else Q[x]+=PASSO(x)*(al-Q[x]);
        if(alg==DYNA){if(TT[x]==0)vis[nv++]=x;double*d=D+x*(NS+1);if(mem<1){for(int b=0;b<=NS;b++)d[b]*=mem;SR[x]*=mem;TT[x]*=mem;}
          d[fim?NS:s2]+=1;SR[x]+=r;TT[x]+=1;
          for(int p=0;p<nplan;p++){int y=vis[(int)(ur()*nv)];double*dy=D+y*(NS+1),z=ur()*TT[y],ac=0;int b=0;for(;b<NS;b++){ac+=dy[b];if(ac>z)break;}
            double fu=b==NS?0:Q[b*na+argm(Q+b*na,na)];N[y]+=1;Q[y]+=PASSO(y)*(SR[y]/TT[y]+gama*fu-Q[y]);}}}
      s=s2;a=a2;
      if(cada&&(t+1)%cada==0){memcpy(snap+(long)is*NS*3,Q,NS*na*8);rew[is++]=tot/cada;tot=0;}
    }
    if(!cada&&rew)rew[e]=tot;
  }
  if(alg==DYNA){media[1]=1;memcpy(media+2,D,NS*3*(NS+1)*8);memcpy(media+2+NS*3*(NS+1),SR,NS*3*8);memcpy(media+2+NS*3*(NS+2),TT,NS*3*8);free(D);free(SR);free(TT);}
}
/* regra: {tb,ta,at,b,tt}: nota>=ta bloqueia; termo -> at se fila<=tt, senao publica; retem se nota>=tb+b*fila */
static inline int regra(const double*p,double x,int te,int f){if(x>=p[1])return 2;if(te)return f<=p[4]?(int)p[2]:0;return x>=p[0]+p[3]*f;}
/* avalia politica (Q tabular se ql, senao regra) em E ordens de T mensagens. saida: recompensa media, frac expirada, toxicas publicadas/toxicas, retidas, fila media */
void avaliar(int ql,const double*P,int E,int T,int na,const int*msgs,const double*tau,const int*base,const double*nota,const int*termo,const int*tox,
  const double*R,const double*Rexp,int exp_pub,double cf,int k,int prazo,double*out){
  double tot=0,ex=0,tp=0,tt=0,re=0,fm=0;
  for(int e=0;e<E;e++){const int*m=msgs+(long)e*T;const double*ta=tau+(long)e*T;int f=0;
    for(int t=0;t<T;t++){int i=m[t],a=ql?argm(P+(base[i]+niv(f))*na,na):regra(P,nota[i],termo[i],f);long j0=J(ta[t],k);int pub=a==0;
      if(a==1){re++;double w=(double)k*j0+k-1+(double)f*k-ta[t];if(w>prazo){tot+=Rexp[i];ex++;pub=exp_pub;}else{tot+=R[i*3+1]+cf*w;f++;}}else tot+=R[i*3+a];
      if(t<T-1){long c=J(ta[t+1],k)-j0;if(c>=f)f=0;else f-=c;}
      if(tox[i]){tt++;tp+=pub;}fm+=f;}}
  double n=(double)E*T;out[0]=tot/n;out[1]=ex/n;out[2]=tt?tp/tt:0;out[3]=re/n;out[4]=fm/n;
}
/* melhor regra de uma grade G (ng x 5) */
int melhor(const double*G,int ng,int E,int T,const int*msgs,const double*tau,const int*base,const double*nota,const int*termo,const int*tox,
  const double*R,const double*Rexp,double cf,int k,int prazo){double b=-1e300,o[5];int ib=0;for(int g=0;g<ng;g++){avaliar(0,G+g*5,E,T,3,msgs,tau,base,nota,termo,tox,R,Rexp,0,cf,k,prazo,o);if(o[0]>b+1e-12){b=o[0];ib=g;}}return ib;}
/* experimento 2: regra reajustada a cada `cada` mensagens com as ultimas `jan`. Conhece o rotulo das recentes; o criterio do
   moderador so e visto nas retidas (veredito por tipo, com 1 pseudo-observacao da estimativa anterior). eps: retencao/acao ao acaso. */
void regra_online(const double*G,int ng,int g0,int T,int na,const int*msgs,const double*u,const int*ar,int n,const int*base,const double*nota,const int*termo,const int*tox,const int*tipo,
  const double*Rrem,const double*Rlib,const int*ver,const double*R,const double*Rexp,int tmuda,double cf,int k,int prazo,double eps,int cada,int jan,double*ph,int*esc,double*rew){
  int f=0,g=g0,is=0;double tot=0;int*rv=malloc(T*sizeof(int));double*tau=malloc(T*8);for(int t=0;t<T;t++)tau[t]=t;double*Re=malloc((long)n*24);memcpy(Re,R,(long)n*24);
  for(int t=0;t<T;t++){int i=msgs[t],reg=t>=tmuda;int a=u[t]<eps?ar[t]:regra(G+g*5,nota[i],termo[i],f);const double*RR=R+(reg?(long)n*3:0);double r;rv[t]=-1;long j0=J(t,k);
    if(a==1){double w=(double)k*j0+k-1+(double)f*k-t;if(w>prazo)r=Rexp[i];else{r=RR[i*3+1]+cf*w;f++;rv[t]=ver[i+(reg?n:0)];}}else r=RR[i*3+a];
    if(t%k==k-1&&f)f--;tot+=r;
    if((t+1)%cada==0){rew[is]=tot/cada;tot=0;
      if(jan){int L=t+1<jan?t+1:jan;double c[4]={1,1,1,1},s[4];for(int y=0;y<4;y++)s[y]=ph[y];
        for(int z=t+1-L;z<=t;z++)if(rv[z]>=0){int y=tipo[msgs[z]];c[y]++;s[y]+=rv[z];}
        for(int y=0;y<4;y++)ph[y]=s[y]/c[y];
        for(int z=0;z<n;z++)Re[z*3+1]=ph[tipo[z]]*Rrem[z]+(1-ph[tipo[z]])*Rlib[z];
        g=melhor(G,ng,1,L,msgs+t+1-L,tau,base,nota,termo,tox,Re,Rexp,cf,k,prazo);}
      esc[is++]=g;}}
  free(rv);free(tau);free(Re);
}
/* ---- Retorno parcial: so a mensagem revisada ensina. O veredito (retida=1, liberada=0) e tomado como rotulo e atualiza as duas acoes:
   reter, com a transicao observada, e publicar, com a transicao que teria ocorrido (uma mensagem a menos na fila).
   Bp/Br: pontos presumidos [veredito*n+i] de publicar e de reter. ver: veredito [regime*n+i]. R: recompensa real, so para medir. */
void parcial(int alg,int T,const int*m,const double*u,const int*ar,const int*base,int n,const double*Bp,const double*Br,const int*ver,const double*R,const double*Rexp,
  int tmuda,double cf,int k,int prazo,double eps,double alfa,double gama,double amp,double*Q,double*N,int cada,double*snap,double*rew,double*nrev){
  const int na=2;double S[NS*2];memcpy(S,N,sizeof S);int med=alg==UCB,f=0,is=0;if(alg==G0||med)gama=0;double tot=0;*nrev=0;
  #define ESP(s,t,a) {double*q=Q+(s)*2;if(med){double*v=S+(s)*2;if(v[0]<1)a=0;else if(v[1]<1)a=1;else{double l=2*log(v[0]+v[1]);a=q[1]+amp*sqrt(l/v[1])>q[0]+amp*sqrt(l/v[0]);}}else a=u[t]<eps?ar[t]:argm(q,2);}
  int s=base[m[0]],a;ESP(s,0,a)
  for(int t=0;t<T;t++){int i=m[t],reg=t>=tmuda,f0=f,rv=-1;const double*RR=R+(reg?(long)n*3:0);long j0=J(t,k);double w=0;
    if(a==1){w=(double)k*j0+k-1+(double)f*k-t;if(w>prazo)tot+=Rexp[i];else{tot+=RR[i*3+1]+cf*w;f++;rv=ver[i+(reg?n:0)];}}else tot+=RR[i*3];
    int c=t%k==k-1;f-=(c&&f);f0-=(c&&f0);int b2=base[m[t+1]],s2=b2+niv(f),s0=b2+niv(f0),a2,a0;ESP(s2,t+1,a2) S[s*2+a]++;
    if(rv>=0){ESP(s0,t+1,a0)
      double x1=Br[rv*n+i]+cf*w,x0=Bp[rv*n+i];
      if(gama>0){x1+=gama*(alg==SARSA?Q[s2*2+a2]:Q[s2*2+argm(Q+s2*2,2)]);x0+=gama*(alg==SARSA?Q[s0*2+a0]:Q[s0*2+argm(Q+s0*2,2)]);}
      N[s*2]++;N[s*2+1]++;Q[s*2]+=(med?1/N[s*2]:alfa)*(x0-Q[s*2]);Q[s*2+1]+=(med?1/N[s*2+1]:alfa)*(x1-Q[s*2+1]);
      if(t>=tmuda)++*nrev;}
    s=s2;a=a2;if((t+1)%cada==0){memcpy(snap+(long)is*NS*2,Q,NS*16);rew[is++]=tot/cada;tot=0;}}
}
/* regra reajustada com retorno parcial: taxa de remocao por contexto (decimo da nota x termo) estimada nas revisoes da janela, com n0 pseudo-revisoes
   da estimativa anterior; a grade e avaliada nas mensagens recentes com a recompensa esperada por contexto. */
void regra_parcial(const double*G,int ng,int g0,int T,const int*m,const double*u,const int*ar,int n,const int*base,const double*nota,const int*termo,const int*tox,const int*ctx,
  const double*Bp,const double*Br,const double*Be,const int*ver,const double*R,const double*Rexp,int tmuda,double cf,int k,int prazo,double eps,int cada,int jan,double n0,double*ph,int*esc,double*rew,double*nrev){
  int f=0,g=g0,is=0;double tot=0;int*rv=malloc(T*4);double*tau=malloc(T*8);for(int t=0;t<T;t++)tau[t]=t;double*Re=calloc(n*3,8),*Ee=calloc(n,8);*nrev=0;
  for(int t=0;t<T;t++){int i=m[t],reg=t>=tmuda,a=u[t]<eps?ar[t]:regra(G+g*5,nota[i],termo[i],f);const double*RR=R+(reg?(long)n*3:0);rv[t]=-1;long j0=J(t,k);
    if(a==1){double w=(double)k*j0+k-1+(double)f*k-t;if(w>prazo)tot+=Rexp[i];else{tot+=RR[i*3+1]+cf*w;f++;rv[t]=ver[i+(reg?n:0)];if(reg)++*nrev;}}else tot+=RR[i*3];
    if(t%k==k-1&&f)f--;
    if((t+1)%cada==0){rew[is]=tot/cada;tot=0;int L=t+1<jan?t+1:jan;double c[20],s[20];for(int y=0;y<20;y++){c[y]=n0;s[y]=n0*ph[y];}
      for(int z=t+1-L;z<=t;z++)if(rv[z]>=0){int y=ctx[m[z]];c[y]++;s[y]+=rv[z];}
      double pe[20];for(int y=0;y<20;y++)pe[y]=s[y]/c[y];
      for(int z=0;z<n;z++){double q=pe[ctx[z]];Re[z*3]=q*Bp[n+z]+(1-q)*Bp[z];Re[z*3+1]=q*Br[n+z]+(1-q)*Br[z];Ee[z]=q*Be[n+z]+(1-q)*Be[z];}
      g=melhor(G,ng,1,L,m+t+1-L,tau,base,nota,termo,tox,Re,Ee,cf,k,prazo);
      if((t+1)%jan==0)memcpy(ph,pe,sizeof pe); /* o prior anda uma janela por vez, para nao contar a mesma revisao duas vezes */
      esc[is++]=g;}}
  free(rv);free(tau);free(Re);free(Ee);
}
