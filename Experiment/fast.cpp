#include <cmath>
#include <vector>
#include <algorithm>
extern "C" void project(int T,int N,double *D,float *uv,unsigned char *m,float *out){
 double Q[9]={1,0,0,0,1,0,0,0,1},a=exp(-.022);
 std::vector<double> mem(13*N);
 for(int t=0;t<T;t++,D+=9){
  auto r=Q+6;
  for(int v=0;v<N;v++,m++,uv+=2,out+=3){
   double *b=mem.data()+13*v;
   for(int j=0;j<13;j++)b[j]*=a;
   if(!*m){out[0]=out[1]=out[2]=NAN;continue;}
   double den=++b[12],num=0;
   for(int j=0;j<3;j++){
    double u=uv[0]*Q[j]+uv[1]*Q[j+3],s=0;
    b[j]+=u;
    for(int k=0;k<3;k++)s+=(b[3+3*j+k]+=r[j]*r[k])*r[k];
    den-=r[j]*s;num+=r[j]*b[j]+s*u;
   }
   double z=num/(std::max(den,0.)+.002);
   for(int j=0;j<3;j++)out[j]=D[j*3]*uv[0]+D[j*3+1]*uv[1]+D[j*3+2]*z;
  }
  double tmp[9]={};
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)tmp[3*i+j]+=D[3*i+k]*Q[3*k+j];
  std::copy(tmp,tmp+9,Q);
 }
}
