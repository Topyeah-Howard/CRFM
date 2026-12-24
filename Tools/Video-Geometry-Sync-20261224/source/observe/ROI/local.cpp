#include <cmath>
#include <algorithm>
using namespace std;
// One pass. Fit through observed support on both sides; do not reuse accepted samples.
extern "C" void local(int H,int W,const unsigned char *e,const unsigned char *strength,unsigned char *add,int cut,float tolerance){
 const int dx[]={1,0,1,1},dy[]={0,1,1,-1};
 for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    int k=y*W+x;
    if(e[k]||strength[k]<cut)continue;
    for(int d=0;d<4;d++){
      int ux=dx[d],uy=dy[d]; float a[6];bool ok=true;
      // Three observed samples on each side, within one transverse pixel.
      for(int j=0;j<6;j++){
        int t=(j<3?j-3:j-2),X=x+t*ux,Y=y+t*uy;
        int r=2;
        for(int v:{0,1,-1}){
          int xx=X-(d==0?0:v),yy=Y+(d==0?v:0);
          if(xx>=0&&yy>=0&&xx<W&&yy<H&&e[yy*W+xx]){r=v;break;}
        }
        if(r==2){ok=false;break;}
        a[j]=r;
      }
      if(!ok)continue;
      // Least squares on [-3,-2,-1,+1,+2,+3], y = b + m*t + c*t*t
      float sum=0,lin=0,quad=0;
      for(int j=0;j<6;j++){int t=j<3?j-3:j-2; sum+=a[j];lin+=a[j]*t;quad+=a[j]*t*t;}
      float b=(196*sum-28*quad)/392,m=lin/28,c=(6*quad-28*sum)/392;
      if(fabs(b)>tolerance||fabs(c)>.20f)continue;
      float loss=0;
      for(int j=0;j<6;j++){int t=j<3?j-3:j-2;float err=a[j]-b-m*t-c*t*t;loss+=err*err;}
      if(loss>1.50f)continue;
      add[k]=1;break;
    }
 }
}
