#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdio>
using namespace std;
struct P{double x,y,z;};
extern "C" void run(int T,int N,int M,int K,int F,P *data,int *f,double *rots,unsigned char *vis, unsigned char *take){
#pragma omp parallel
{
 const int W=32;
 vector<P> p(N);vector<int> head(W*W),next(N);
 auto b=[](double x){return int(x*4+16);};
#pragma omp for schedule(dynamic,2)
 for(int t=0;t<T;t++){
 P *v=data+size_t(t)*N;double*r=rots+9*t;unsigned char*a=vis+size_t(t)*N;
 fill(head.begin(),head.end(),-1);
 for(int i=0;i<N;i++){
 auto [x,y,z]=v[i];P q={x*r[0]+y*r[1]+z*r[2],x*r[3]+y*r[4]+z*r[5],x*r[6]+y*r[7]+z*r[8]};p[i]=q;
 if(!take[i])continue; int h=b(q.x)+W*b(q.y);next[i]=head[h];head[h]=i;a[i]=1;
 }
 for(int j=0;j<F;j++){
 auto [x,y,z]=p[f[3*j]];auto [u,w,l]=p[f[3*j+1]];auto [i,k,h]=p[f[3*j+2]];
 int left=b(min({x,u,i})),right=b(max({x,u,i})),bottom=b(min({y,w,k})),top=b(max({y,w,k}));
 u-=x;w-=y;l-=z;i-=x;k-=y;h-=z;double det=u*k-i*w;if(abs(det)<1e-15)continue;
 double A=k/det,B=-i/det,C=-w/det,D=u/det;
 for(int yy=bottom;yy<=top;yy++)for(int xx=left;xx<=right;xx++)
 for(int s=head[xx+W*yy];s>=0;s=next[s]){
 if(!a[s])continue;
 double dx=p[s].x-x,dy=p[s].y-y;
 double m=A*dx+B*dy,n=C*dx+D*dy;
 if(m>=-1e-10&&n>=-1e-10&&m+n<=1+1e-10&&z+m*l+n*h>p[s].z+1e-7)a[s]=0;
 }
 }
 }
}
}
