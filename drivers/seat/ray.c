// nearest crossing of the way o -> o+d[i] with m triangles (parts of the way, inf = none)
#include <math.h>
void cross(const float* o,const float* d,int n,const float* T,int m,float* best,int* who){
 for(int i=0;i<n;i++){ best[i]=INFINITY; who[i]=-1; }
 for(int j=0;j<m;j++){ const float*a=T+9*j; float e1[3],e2[3],s[3],q[3]; for(int k=0;k<3;k++){e1[k]=a[3+k]-a[k];e2[k]=a[6+k]-a[k];s[k]=o[k]-a[k];}
  q[0]=s[1]*e1[2]-s[2]*e1[1]; q[1]=s[2]*e1[0]-s[0]*e1[2]; q[2]=s[0]*e1[1]-s[1]*e1[0]; float te=e2[0]*q[0]+e2[1]*q[1]+e2[2]*q[2];
  for(int i=0;i<n;i++){ const float*D=d+3*i; float hx=D[1]*e2[2]-D[2]*e2[1],hy=D[2]*e2[0]-D[0]*e2[2],hz=D[0]*e2[1]-D[1]*e2[0]; float A=e1[0]*hx+e1[1]*hy+e1[2]*hz; if(fabsf(A)<1e-12f) continue; float f=1/A,u=f*(s[0]*hx+s[1]*hy+s[2]*hz); if(u<-1e-5f||u>1.00001f) continue; float v=f*(D[0]*q[0]+D[1]*q[1]+D[2]*q[2]); if(v<-1e-5f||u+v>1.00001f) continue; float t=f*te; if(t>1e-6f&&t<best[i]){best[i]=t;who[i]=j;} } } }
