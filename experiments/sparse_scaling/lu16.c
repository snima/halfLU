/* FP16 blocked right-looking LU (panel-local pivoting) with optional dynamic scaling.
 * Every product and every subtraction is rounded to binary16 separately.
 * Column-major. rule: 0 DP 1 GP 2 ScaP 3 PP 4 ScPP 5 RP 6 CP
 * ds is a bit mask: 1 = diagonal trigger (Algorithm 4), 2 = pre-update guard (Algorithm 5), 4 = diagonal trigger may also scale up.
 * Built by run.py. */
#include <math.h>
#include <stdlib.h>
typedef _Float16 h;
#define A(i,j) a[(size_t)(j)*n+(i)]
static inline float ab(h x){return fabsf((float)x);}
static void axpy(h*restrict y,const h*restrict l,h u,int m){
  for(int i=0;i<m;i++){h p=l[i]*u; y[i]=y[i]-p;}
}
/* largest two magnitudes in column j, rows k..n-1 */
static void top2(const h*a,int n,int k,int j,float*M1,float*M2,int*r1,int*r2){
  float m1=-1,m2=-1;int a1=k,a2=-1;
  for(int i=k;i<n;i++){float v=ab(A(i,j)); if(v>m1){m2=m1;a2=a1;m1=v;a1=i;} else if(v>m2){m2=v;a2=i;}}
  if(m2<0)a2=-1;
  *M1=m1<0?0:m1;*M2=m2<0?0:m2;*r1=a1;*r2=a2;
}
static int near(float M1,float M2,double tau){return M2>0 && (double)M1/M2<tau;}
#define TR 60000.0f
#define TB 32768.0f
static float colmax(const h*x,int lo,int hi){float m=0;for(int i=lo;i<hi;i++){float v=ab(x[i]);if(v>m)m=v;}return m;}
/* divide a whole column by the smallest power of two that brings c to at most T; returns 1 if it did */
static int guard(h*x,int n,double c,double T,double*Pi){
  if(!(c>T)||!isfinite(c))return 0;
  double s=exp2(ceil(log2(c/T)));*Pi*=s;for(int i=0;i<n;i++)x[i]=(h)((double)x[i]/s);return 1;}
static double maj(double c,double a){const double u=1.0/2048;return (1+u)*(1+u)*(c+a)+0x1p-24;}
/* returns number of rescaled panels; ev[0]=first column at whose elimination a nonfinite pivot was met (-1 none) */
int lu16(int n,h*a,int w,int rule,double tau,int wl,int ds,double t,int*p,int*q,double*Pi,int*ev){
  int nres=0; int*piv=malloc(n*sizeof(int)); float*sc=malloc(n*sizeof(float));
  ev[0]=-1;ev[1]=0;
  for(int i=0;i<n;i++){p[i]=q[i]=i;Pi[i]=1;sc[i]=0;}
  if(rule==4) for(int j=0;j<n;j++)for(int i=0;i<n;i++){float v=ab(A(i,j));if(v>sc[i])sc[i]=v;}
  for(int j0=0;j0<n;j0+=w){
    int j1=j0+w<n?j0+w:n;            /* panel = [j0,j1) */
    for(int k=j0;k<j1;k++){
      float M1,M2;int r1,r2,js=k,r;
      top2(a,n,k,k,&M1,&M2,&r1,&r2); r=r1;
      if(rule==0 && near(M1,M2,tau)){
        for(int j=k+1;j<=k+wl&&j<j1;j++){float x,y;int u,v;top2(a,n,k,j,&x,&y,&u,&v);
          if(x>0&&!near(x,y,tau)){js=j;r=u;break;}}
      } else if(rule==1 && near(M1,M2,tau)){
        double s1=0,s2=0;for(int j=k;j<j1;j++){double x=A(r1,j),y=A(r2,j);s1+=x*x;s2+=y*y;}
        if(M2/sqrt(s2)>M1/sqrt(s1))r=r2;
      } else if(rule==2){
        int c[2]={k+(j1-1-k)/2,j1-1};
        for(int z=0;z<2;z++){float x,y;int u,v;top2(a,n,k,c[z],&x,&y,&u,&v);if(x>M1){M1=x;js=c[z];r=u;}}
      } else if(rule==4){
        float best=-1;for(int i=k;i<n;i++){float v=sc[i]>0?ab(A(i,k))/sc[i]:0;if(v>best){best=v;r=i;}}
      } else if(rule==5){
        for(int it=0;it<2*w;it++){float m=ab(A(r,js));int jn=js;
          for(int j=k;j<j1;j++)if(ab(A(r,j))>m){m=ab(A(r,j));jn=j;}
          if(jn==js)break; js=jn; float x,y;int u,v;top2(a,n,k,js,&x,&y,&u,&v);
          if(!(x>m))break; r=u;}
      } else if(rule==6){
        for(int j=k+1;j<j1;j++){float x,y;int u,v;top2(a,n,k,j,&x,&y,&u,&v);if(x>M1){M1=x;js=j;r=u;}}
      }
      if(js!=k){for(int i=0;i<n;i++){h x=A(i,k);A(i,k)=A(i,js);A(i,js)=x;}
        int x=q[k];q[k]=q[js];q[js]=x;double y=Pi[k];Pi[k]=Pi[js];Pi[js]=y;}
      piv[k]=r;
      if(r!=k){for(int j=j0;j<j1;j++){h x=A(k,j);A(k,j)=A(r,j);A(r,j)=x;}
        int x=p[k];p[k]=p[r];p[r]=x;float y=sc[k];sc[k]=sc[r];sc[r]=y;}
      h d=A(k,k);
      if(!isfinite((float)d)&&ev[0]<0)ev[0]=k;
      if(d!=0)for(int i=k+1;i<n;i++)A(i,k)=A(i,k)/d;
      for(int j=k+1;j<j1;j++)if(A(k,j)!=0){
        if(ds&2)ev[1]+=guard(&A(0,j),n,maj(colmax(&A(0,j),k+1,n),ab(A(k,j))),TR,&Pi[j]);
        axpy(&A(k+1,j),&A(k+1,k),A(k,j),n-k-1);}
    }
    #pragma omp parallel for schedule(static)
    for(int j=0;j<n;j++){ if(j>=j0&&j<j1)continue;
      for(int k=j0;k<j1;k++)if(piv[k]!=k){h x=A(k,j);A(k,j)=A(piv[k],j);A(piv[k],j)=x;}}
    double s=1;
    if((ds&5)&&j1<n){float dm=0;for(int k=j0;k<j1;k++){float v=ab(A(k,k));if(isfinite(v)&&v>dm)dm=v;}
      if(dm>t||((ds&4)&&dm>0&&dm<=t/2)){s=exp2(ceil(log2(dm/t)));nres++;}}
    #pragma omp parallel for schedule(dynamic,8)
    for(int j=j1;j<n;j++){
      if(s!=1){Pi[j]*=s;for(int i=0;i<n;i++)A(i,j)=(h)((double)A(i,j)/s);}
      if(!(ds&2)){for(int k=j0;k<j1;k++)if(A(k,j)!=0)axpy(&A(k+1,j),&A(k+1,k),A(k,j),n-k-1);}
      else{ int g=0;                 /* U12 rows with the rank-1 guard, then the block envelope for A22 */
        for(int k=j0;k<j1;k++)if(A(k,j)!=0){
          g+=guard(&A(0,j),n,maj(colmax(&A(0,j),k+1,j1),ab(A(k,j))),TR,&Pi[j]);
          axpy(&A(k+1,j),&A(k+1,k),A(k,j),j1-k-1);}
        double B=colmax(&A(0,j),j1,n);for(int k=j0;k<j1;k++)B+=ab(A(k,j));
        g+=guard(&A(0,j),n,B,TB,&Pi[j]);
        for(int k=j0;k<j1;k++)if(A(k,j)!=0)axpy(&A(j1,j),&A(j1,k),A(k,j),n-j1);
        #pragma omp atomic
        ev[1]+=g;}
    }
  }
  free(piv);free(sc);return nres;
}
