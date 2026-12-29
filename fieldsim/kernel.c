// 处理器版本；和 kernel.cu 是同一组公式。只在 k、j 方向分块并行，i 方向交给编译器向量化
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
typedef float R;
static void rowH(int nx,int J,int K,size_t nxy,size_t q0,R s0,R dtm,R idx,R idzk,const R*restrict Ex,const R*restrict Ey,const R*restrict Ez,R*restrict Hx,R*restrict Hy,R*restrict Hz,const unsigned*restrict M,const R*restrict sx,size_t r0,size_t n0,size_t n1,size_t c0,const R*restrict LX,const R*restrict LY,const R*restrict IA,const R*restrict IX,const R*restrict IY,int cut){
 const R*ex=Ex+q0,*ey=Ey+q0,*ez=Ez+q0; R*hx=Hx+q0,*hy=Hy+q0,*hz=Hz+q0; const R jj=J?1.f:0.f,kk=K?1.f:0.f; const size_t oj=J?(size_t)nx:0,ok=K?nxy:0;
 if(!cut){
  #pragma omp simd
  for(int i=0;i<nx-1;i++){ R s=s0*sx[i],exj=jj*ex[i+oj],exk=kk*ex[i+ok],eyk=kk*ey[i+ok],ezj=jj*ez[i+oj];
   hx[i]=s*(hx[i]-dtm*((ezj-ez[i])*idx-(eyk-ey[i])*idzk)); hy[i]=s*(hy[i]-dtm*((exk-ex[i])*idzk-(ez[i+1]-ez[i])*idx)); hz[i]=s*(hz[i]-dtm*((ey[i+1]-ey[i])*idx-(exj-ex[i])*idx)); }
  int i=nx-1; R s=s0*sx[i],exj=jj*ex[i+oj],exk=kk*ex[i+ok],eyk=kk*ey[i+ok],ezj=jj*ez[i+oj];
  hx[i]=s*(hx[i]-dtm*((ezj-ez[i])*idx-(eyk-ey[i])*idzk)); hy[i]=s*(hy[i]-dtm*((exk-ex[i])*idzk+ez[i]*idx)); hz[i]=s*(hz[i]-dtm*(-ey[i]*idx-(exj-ex[i])*idx));
 }else{
  const R*lx0=LX+n0+r0,*lx1=LX+n1+r0,*ly0=LY+n0+r0,*ly1=LY+n1+r0,*ia=IA+n0+r0,*ix=IX+c0+r0,*iy=IY+c0+r0; const unsigned*m=M+q0;
  for(int i=0;i<nx;i++){ int I=i<nx-1; R s=s0*sx[i],exj=jj*ex[i+oj],exk=kk*ex[i+ok],eyi=I?ey[i+1]:0.f,eyk=kk*ey[i+ok],ezi=I?ez[i+1]:0.f,ezj=jj*ez[i+oj];
   if(!(m[i]>>24)){ hx[i]=s*(hx[i]-dtm*((ezj-ez[i])*idx-(eyk-ey[i])*idzk)); hy[i]=s*(hy[i]-dtm*((exk-ex[i])*idzk-(ezi-ez[i])*idx)); hz[i]=s*(hz[i]-dtm*((eyi-ey[i])*idx-(exj-ex[i])*idx)); }
   else{ hx[i]=s*(hx[i]-dtm*ix[i]*((ezj-ez[i])*idx-(eyk*ly1[i]-ey[i]*ly0[i])*idzk)); hy[i]=s*(hy[i]-dtm*iy[i]*((exk*lx1[i]-ex[i]*lx0[i])*idzk-(ezi-ez[i])*idx));
    hz[i]=s*(hz[i]-dtm*ia[i]*((I?eyi*ly0[i+1]:0.f)*idx-ey[i]*ly0[i]*idx-((J?exj*lx0[i+nx]:0.f)-ex[i]*lx0[i])*idx)); } }
 }
}
static void rowE(int nx,int j,int k,size_t nxy,size_t q0,R s0,R idx,R idzhk,R*restrict Ex,R*restrict Ey,R*restrict Ez,const R*restrict Hx,const R*restrict Hy,const R*restrict Hz,const unsigned*restrict M,const R*restrict CA,const R*restrict CB,const R*restrict sx){
 R*ex=Ex+q0,*ey=Ey+q0,*ez=Ez+q0; const R*hx=Hx+q0,*hy=Hy+q0,*hz=Hz+q0; const unsigned*m=M+q0; const R jj=j?1.f:0.f,kk=k?1.f:0.f; const ptrdiff_t oj=j?nx:0,ok=k?(ptrdiff_t)nxy:0;
 { int i=0; unsigned w=m[i]; int a=w&255,b=(w>>8)&255,c=(w>>16)&255; R s=s0*sx[i],hzj=jj*hz[i-oj],hxj=jj*hx[i-oj],hyk=kk*hy[i-ok],hxk=kk*hx[i-ok];
  ex[i]=s*(CA[a]*ex[i]+CB[a]*((hz[i]-hzj)*idx-(hy[i]-hyk)*idzhk)); ey[i]=s*(CA[b]*ey[i]+CB[b]*((hx[i]-hxk)*idzhk-hz[i]*idx)); ez[i]=s*(CA[c]*ez[i]+CB[c]*(hy[i]*idx-(hx[i]-hxj)*idx)); }
 #pragma omp simd
 for(int i=1;i<nx;i++){ unsigned w=m[i]; int a=w&255,b=(w>>8)&255,c=(w>>16)&255; R s=s0*sx[i],hzj=jj*hz[i-oj],hxj=jj*hx[i-oj],hyk=kk*hy[i-ok],hxk=kk*hx[i-ok];
  ex[i]=s*(CA[a]*ex[i]+CB[a]*((hz[i]-hzj)*idx-(hy[i]-hyk)*idzhk)); ey[i]=s*(CA[b]*ey[i]+CB[b]*((hx[i]-hxk)*idzhk-(hz[i]-hz[i-1])*idx)); ez[i]=s*(CA[c]*ez[i]+CB[c]*((hy[i]-hy[i-1])*idx-(hx[i]-hxj)*idx)); }
}
void fd_steps(int nx,int ny,int nz,int n0,int m,int nt,int threads,R idx,R dtm,R*Ex,R*Ey,R*Ez,R*Hx,R*Hy,R*Hz,const unsigned*M,const R*CA,const R*CB,const R*idzh,const R*idz,const R*sx,const R*sy,const R*sz,const int*PN,const int*PC,const R*LX,const R*LY,const R*IA,const R*IX,const R*IY,const long long*si,const R*sw,const R*vs,int ns,const int*st,const long long*pi,const R*pw,int np,R*out){
 size_t nxy=(size_t)nx*ny; unsigned char*cut=malloc((size_t)ny*nz);
 #pragma omp parallel for num_threads(threads)
 for(int r=0;r<ny*nz;r++){ cut[r]=0; for(int i=0;i<nx;i++) if(M[(size_t)r*nx+i]>>24){cut[r]=1;break;} }
 #pragma omp parallel num_threads(threads)
 for(int n=n0;n<n0+m;n++){
  #pragma omp for collapse(2) schedule(static)
  for(int k=0;k<nz;k++) for(int j=0;j<ny;j++) rowH(nx,j<ny-1,k<nz-1,nxy,((size_t)k*ny+j)*nx,sy[j]*sz[k],dtm,idx,idz[k],Ex,Ey,Ez,Hx,Hy,Hz,M,sx,(size_t)j*nx,PN[k]*nxy,PN[k+1]*nxy,PC[k]*nxy,LX,LY,IA,IX,IY,cut[k*ny+j]);
  #pragma omp for collapse(2) schedule(static)
  for(int k=0;k<nz;k++) for(int j=0;j<ny;j++) rowE(nx,j,k,nxy,((size_t)k*ny+j)*nx,sy[j]*sz[k],idx,idzh[k],Ex,Ey,Ez,Hx,Hy,Hz,M,CA,CB,sx);
  #pragma omp single
  { for(int a=0;a<ns;a++) Ez[si[a]]+=sw[a]*vs[n]; for(int p=0;p<np;p++){ double s=0; for(int e=st[p];e<st[p+1];e++) s+=pw[e]*Ez[pi[e]]; out[(size_t)p*nt+n]=(R)s; } }
 }
 free(cut);
}
