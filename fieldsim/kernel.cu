// 显卡版本；和 kernel.c 是同一组公式
#define ID(i,j,k) ((size_t)(i)+(size_t)NX*((j)+(size_t)NY*(k)))
extern "C" __global__ void upE(float*Ex,float*Ey,float*Ez,const float*Hx,const float*Hy,const float*Hz,const unsigned*M,const float*CA,const float*CB,const float*idzh,const float*sx,const float*sy,const float*sz){
 int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z; if(i>=NX||j>=NY)return;
 size_t q=ID(i,j,k); unsigned m=M[q]; int a=m&255,b=(m>>8)&255,c=(m>>16)&255; float s=sx[i]*sy[j]*sz[k];
 float hx=Hx[q],hy=Hy[q],hz=Hz[q];
 float hzj=j>0?Hz[q-NX]:0.f,hzi=i>0?Hz[q-1]:0.f,hyk=k>0?Hy[q-NXY]:0.f,hxk=k>0?Hx[q-NXY]:0.f,hyi=i>0?Hy[q-1]:0.f,hxj=j>0?Hx[q-NX]:0.f;
 Ex[q]=s*(CA[a]*Ex[q]+CB[a]*((hz-hzj)*IDX-(hy-hyk)*idzh[k]));
 Ey[q]=s*(CA[b]*Ey[q]+CB[b]*((hx-hxk)*idzh[k]-(hz-hzi)*IDX));
 Ez[q]=s*(CA[c]*Ez[q]+CB[c]*((hy-hyi)*IDX-(hx-hxj)*IDX));
}
extern "C" __global__ void upH(const float*Ex,const float*Ey,const float*Ez,float*Hx,float*Hy,float*Hz,const unsigned*M,const float*idz,const float*sx,const float*sy,const float*sz,const int*PN,const int*PC,const float*LX,const float*LY,const float*IA,const float*IX,const float*IY){
 int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z; if(i>=NX||j>=NY)return;
 size_t q=ID(i,j,k); float s=sx[i]*sy[j]*sz[k],ex=Ex[q],ey=Ey[q],ez=Ez[q];
 int I=i<NX-1,J=j<NY-1,K=k<NZ-1; float exj=J?Ex[q+NX]:0.f,exk=K?Ex[q+NXY]:0.f,eyi=I?Ey[q+1]:0.f,eyk=K?Ey[q+NXY]:0.f,ezi=I?Ez[q+1]:0.f,ezj=J?Ez[q+NX]:0.f;
 if(!(M[q]>>24)){
  Hx[q]=s*(Hx[q]-DTM*((ezj-ez)*IDX-(eyk-ey)*idz[k]));
  Hy[q]=s*(Hy[q]-DTM*((exk-ex)*idz[k]-(ezi-ez)*IDX));
  Hz[q]=s*(Hz[q]-DTM*((eyi-ey)*IDX-(exj-ex)*IDX));
 }else{
  size_t r=i+(size_t)NX*j,n0=(size_t)PN[k]*NXY+r,n1=(size_t)PN[k+1]*NXY+r,c0=(size_t)PC[k]*NXY+r;
  Hx[q]=s*(Hx[q]-DTM*IX[c0]*((ezj-ez)*IDX-(eyk*LY[n1]-ey*LY[n0])*idz[k]));
  Hy[q]=s*(Hy[q]-DTM*IY[c0]*((exk*LX[n1]-ex*LX[n0])*idz[k]-(ezi-ez)*IDX));
  Hz[q]=s*(Hz[q]-DTM*IA[n0]*((I?eyi*LY[n0+1]:0.f)*IDX-ey*LY[n0]*IDX-((J?exj*LX[n0+NX]:0.f)-ex*LX[n0])*IDX));
 }
}
extern "C" __global__ void inject(float*Ez,const long long*si,const float*sw,const float*vs,int ns,int n){
 int t=blockIdx.x*blockDim.x+threadIdx.x; if(t<ns) Ez[si[t]]+=sw[t]*vs[n];
}
extern "C" __global__ void record(const float*Ez,const int*st,const long long*pi,const float*pw,float*out,int np,int n,int nt){
 int t=blockIdx.x*blockDim.x+threadIdx.x; if(t>=np)return; double s=0; for(int e=st[t];e<st[t+1];e++) s+=pw[e]*Ez[pi[e]]; out[(size_t)t*nt+n]=(float)s;
}
