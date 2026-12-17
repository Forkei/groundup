#pragma once
#include <cuda_fp16.h>
__global__ void visibleTrees(Life l,Eye eye,Fragments f){
    CELL;
    if(!l.tree[i])return;
    if(fabsf(i%N-eye.x)*2>eye.alt*1.6f+55||fabsf(i/N-eye.y)*2>eye.alt+55)return;
    f.roots[atomicAdd(f.count,1)]=i;
}
// Use the actual 25 cm spatial moments. Project each occupied cell
// into the view and along the sun to the terrain. Discrete subpixel
// extinction uses an identity-based draw to stay stable across dispatches.
__global__ void crowns(const __grid_constant__ Scene scene,Fragments f,Grove g,int start){
    int i=f.roots[start+blockIdx.x];
    Eye a=scene.eye;
    Surface b=scene.nearby;
    Form t=g.forms[b.l.tree[i]-1];
    V root=rgb((i%N-a.x)*2,(i/N-a.y)*2,scene.ground(i%N,i/N)-a.z);
    V sun=solar(-3.65f);
    for(int k=threadIdx.x;k<t.n;k+=blockDim.x){
        auto cell=g.cloud[t.offset+k];
        V d=rgb((cell.xy&65535)/2048.f-16,(cell.xy>>16)/2048.f-16,(cell.za&65535)/2048.f);
        V p=root+d;
        float area=__half2float(__ushort_as_half(cell.za>>16));
        float leaf=(cell.material&255)/255.f;
        float sx=(cell.tensor>>24)*(.125f/255);
        float sy=(cell.spread&255)*(.125f/255);
        float sz=((cell.spread>>8)&255)*(.125f/255);
        V q=a.project(p);
        if(q.z>.1f){
            float scale=640*AA/(a.lens*q.z);
            float rx=fminf(52,.55f+scale*(2*sx+.008f)),ry=fminf(52,.55f+scale*(2*sy+.46f*sz+.008f));
            float x=q.x*AA,y=q.y*AA;
            if(x>-rx&&x<W*AA+rx&&y>-ry&&y<H*AA+ry){
                V normal=norm(rgb(d.x,d.y,.5f+d.z*.16f));
                V green=blend(rgb(.022f,.04f,.026f),rgb(.058f,.083f,.043f),d.z/t.height);
                V albedo=blend(rgb(.106f,.064f,.036f),green,leaf);
                float opening=sat(d.z/t.height);
                unsigned dye=packColor(light(albedo,normal,b.c.shade[i]*(.31f+.46f*opening),
                    .62f+.34f*opening,scene.localSky.at(i%N,i/N)));
                float tau=.34f*area*scale*scale/(pi*rx*ry);
                for(int v=max(0,int(y-ry));v<=min(int(y+ry),AA*H-1);v++)
                for(int u=max(0,int(x-rx));u<=min(int(x+rx),AA*W-1);u++){
                    float a1=(u+.5f-x)/rx,b1=(v+.5f-y)/ry,r=1-a1*a1-b1*b1;
                    if(r>0&&rnd(i^k*25303u^(u+v*AA*W)*8191u)<1-expf(-2*tau*r))put(f,u,v,q.z,dye);
                }
            }
        }
        // Intersect the actual sloping floor rather than a horizontal plane.
        float travel=d.z/sun.z;
        V hit=p;
        for(int iter=0;iter<5;iter++){
            hit=p-sun*travel;
            float ground=scene.ground(a.x+.5f*hit.x,a.y+.5f*hit.y)-a.z;
            travel=fmaxf(0,travel+.79f*(hit.z-ground));
        }
        q=a.project(hit);
        if(q.z<=.1f||q.x<0||q.y<0||q.x>=W||q.y>=H)continue;
        float scale=640/(a.lens*q.z);
        int r=min(28,int(scale*.082f));
        unsigned tau=unsigned(fminf(50000,2048*.44f*area*scale*scale/((2*r+1)*(2*r+1))));
        for(int v=max(0,int(q.y)-r);v<=min(H-1,int(q.y)+r);v++)
        for(int u=max(0,int(q.x)-r);u<=min(W-1,int(q.x)+r);u++){
            float dx=(u+.5f-q.x)/(r+1),dy=(v+.5f-q.y)/(r+1);
            float weight=r?2.54f*sat(1-dx*dx-dy*dy):1;
            atomicAdd(f.shadow+v*W+u,unsigned(weight*tau));
        }
    }
}
// Approximate the angular radius of the sun times a 12 m crown-to-ground
// distance. Only filter tree shadows, herb shadows start at the ground.
__global__ void penumbra(unsigned* src,unsigned* dst,int r,bool vertical,int start){
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=PX||i>=start+W*32)return;
    int x=i%W,y=i/W;
    float sum=0;
    for(int k=-r;k<=r;k++){
        int j=vertical?x+W*min(H-1,max(0,y+k)):min(W-1,max(0,x+k))+W*y;
        sum+=float(src[j])*(r+1-abs(k));
    }
    dst[i]=unsigned(sum/((r+1)*(r+1))+.5f);
}
void drawTrees(Scene scene,Fragments f,Grove grove){
    GPU(cudaMemsetAsync(f.count,0,4));GPU(cudaMemsetAsync(f.top,255,PX*AA*AA*8));
    GPU(cudaMemsetAsync(f.shadow,0,PX*4));
    if(scene.eye.alt>1000)return;
    visibleTrees<<<G,B>>>(scene.nearby.l,scene.eye,f);
    int n=copyBack(f.count,1)[0];
    for(int k=0;k<n;k+=640)crowns<<<min(640,n-k),128>>>(scene,f,grove,k);
    if(n&&scene.eye.alt<=10){
        int r=min(70,int(.082f*640/(scene.eye.alt*scene.eye.lens)));
        unsigned* tmp=reinterpret_cast<unsigned*>(f.roots);
        for(int v=0;v<=1;v++)for(int i=0;i<PX;i+=W*32)
            penumbra<<<W*32/B,B>>>(v?tmp:f.shadow,v?f.shadow:tmp,r,v,i);
    }
}
