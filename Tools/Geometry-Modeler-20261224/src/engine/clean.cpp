#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;
using Cost=array<int,3>;
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
void optimize(int S,int H,int V,int F,int old,double *xy,int *faces,unsigned char *mask,int *choice,int *log){
 const int B=S*S;
 vector<int> cover(H*B);
 auto tri=[&](int a,int b,int c,vector<int>&pix){
  for(int h=0;h<H;h++){
   double *p=xy+2*h*V,*A=p+2*a,*D=p+2*b,*C=p+2*c;
   double u=D[0]-A[0],v=D[1]-A[1],x=C[0]-A[0],y=C[1]-A[1],det=u*y-v*x;
   if(abs(det)<1e-12)continue;
   int l=max(0,(int)ceil(min({A[0],D[0],C[0]}))),r=min(S-1,(int)floor(max({A[0],D[0],C[0]})));
   int t=max(0,(int)ceil(min({A[1],D[1],C[1]}))),e=min(S-1,(int)floor(max({A[1],D[1],C[1]})));
   double inv=1/det;
   for(int j=t;j<=e;j++)for(int k=l;k<=r;k++){
    double m=((k-A[0])*y-(j-A[1])*x)*inv,w=((j-A[1])*u-(k-A[0])*v)*inv;
    if(m>=-1e-9&&w>=-1e-9&&m+w<=1.000000001)pix.push_back(h*B+j*S+k);
   }
  }
 };
 auto cost=[&](const vector<int>&p,int change){
  Cost d={};
  for(int i:p){
   bool was=cover[i]>0;cover[i]+=change;bool now=cover[i]>0;
   if(was!=now)d[i<B?0:1+((i/B)%2)]+=(int(now)-int(was))*(mask[i]?-1:1);
  }
  return d;
 };
 auto error=[&](int *dst){
  for(int i=0;i<B*H;i++)dst[i<B?0:1+((i/B)%2)]+=((cover[i]>0)!=bool(mask[i]));
 };

 vector<int> pix;
 auto change=[&](int i,int sign){
  pix.clear();int *f=faces+3*i;
  tri(f[0],f[1],f[2],pix);
  return cost(pix,sign);
 };

 for(int i=0;i<F;i++){change(i,1);choice[i]=1;}
 error(log);
 for(int i=0;i<old;i++){
  auto d=change(i,-1);
  if(d[0]<=0&&d[1]<=0&&d[2]<=0)choice[i]=0;
  else cost(pix,1);
 }
 error(log+3);
 for(int i=old;i<F;i++){
  auto d=change(i,-1);
  if(d[0]<0&&d[1]<=0&&d[2]<=0)choice[i]=0;
  else cost(pix,1);
 }
 error(log+6);
}
