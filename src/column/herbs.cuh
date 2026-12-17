#pragma once
// Subpixel segments share the crown fragment depth buffer. Width follows
// leaf taper and projects with distance. Shadows are on the tangent plane.
D void stroke(Fragments f,V a,V b,float radius,unsigned pigment,unsigned key,bool shadow){
    if(a.z<=.02f||b.z<=.02f)return;
    float scale=shadow?1:AA;
    a.x*=scale;a.y*=scale;b.x*=scale;b.y*=scale;
    float span=fmaxf(fabsf(b.x-a.x),fabsf(b.y-a.y));
    int steps=min(160,1+int(span));
    int rad=min(4,int(radius*scale));
    float opacity=sat(2*scale*radius);
    for(int j=0;j<=steps;j++){
        V q=blend(a,b,float(j)/steps);
        int x=floorf(q.x),y=floorf(q.y);
        if(unsigned(x)>=W*scale||unsigned(y)>=H*scale)continue;
        if(shadow)atomicAdd(f.shadow+x+y*W,unsigned(450*opacity));
        else if(rnd(key+j)<opacity)
            for(int u=-rad;u<=rad;u++)for(int v=-rad;v<=rad;v++)
                if(u*u+v*v<=rad*rad)put(f,x+u,y+v,q.z,pigment);
    }
}
D V castHerb(Eye a,V q,V origin,V n,V sun){
    return a.project(q-sun*(dot3(q-origin,n)/fmaxf(.22f,dot3(sun,n))));
}
__global__ void blades(const __grid_constant__ Scene b,Layer* ground,Fragments f,int start,int stride){
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=start+stride)return;
    Eye a=b.eye;
    Layer z=ground[i];
    float x=(i%N-499.5f)*.1f,y=(i/N-499.5f)*.1f;
    if(rnd(i^87381)>ramp(50,32,fmaxf(fabsf(x),fabsf(y))))return;
    if(fabsf(x)>a.alt*1.6f+.5f||fabsf(y)>a.alt+.5f||z.snow>.08f||z.water>.7f)return;
    // The distant grass fraction already contributes to the substrate.
    // At 100 m project only shrubs tall enough to escape that footprint.
    if(a.alt>30&&rnd(i^57621)>z.shrub*.6f)return;
    unsigned h=grainKey(i%N,i/N,38571);
    float v=rnd(h),density=sat(2.45f*z.herb+1.12f*z.shrub);
    bool shrub=v<z.shrub*.82f;
    bool litter=v>density&&rnd(h+13)<sat(z.litter*370);
    bool moss=v>density&&!litter&&rnd(h+11)<z.moss;
    if(!moss&&!litter&&v>density)return;
    x+=.099f*(rnd(h+2)-.5f);y+=.099f*(rnd(h+3)-.5f);
    float u=a.x+.5f*x,w=a.y+.5f*y;
    V o=rgb(x,y,b.ground(u,w)-a.z);
    V p=a.project(o);
    if(p.z<.1f||p.x<-340||p.y<-340||p.x>W+340||p.y>H+340)return;
    float dx=b.ground(u+.25f,w)-b.ground(u-.25f,w);
    float dy=b.ground(u,w+.25f)-b.ground(u,w-.25f);
    V n=norm(rgb(-dx,-dy,1)),sun=solar(-3.65f);
    float direct=b.localSky.beam(u,w);
    float size=640/(a.lens*p.z);
    int count=a.alt>30?3:moss?24:litter?9:shrub?33:19;
    float span=(shrub?.172f:litter?.036f:moss?.024f:.121f)*(.48f+.79f*rnd(h+4));
    V pigment=shrub?rgb(.08f,.091f,.048f):moss?rgb(.102f,.119f,.06f):rgb(.133f,.145f,.073f);
    bool dry=rnd(h+5)<.09f+.29f*(1-z.wet);
    pigment=blend(pigment,rgb(.28f,.212f,.103f),dry?.81f:.21f*rnd(h+9));
    if(litter)pigment=rgb(.235f,.119f,.043f);
    for(int k=0;k<count;k++){
        unsigned r=h+61*k;
        float angle=rnd(r+6)*2*pi;
        float breadth=rnd(r+7);
        float length=span*(.38f+.7f*rnd(r+8));
        float dx1=cosf(angle),dy1=sinf(angle);
        float scatter=.006f+(litter||moss?.054f:.024f)*rnd(r+9);
        V root=o+rgb(dx1,dy1,dx*dx1+dy*dy1)*scatter;
        V end=root;
        V right=rgb(dx1,dy1,dx*dx1+dy*dy1);
        V prev=a.project(root);
        V c=pigment*(.5f+.72f*rnd(r+10));
        int segments=litter||moss||a.alt>30?1:4;
        for(int j=1;j<=segments;j++){
            float s=float(j)/segments;
            V old=end;
            float bend=s*s*breadth;
            end=root+right*(length*(litter?s:bend))
                 +rgb(.09f*s*s,.026f*s,litter?.076f:s*(1-.63f*bend))*length;
            float radius=size*(litter?.00061f:moss?.0014f:shrub?.0023f:.00106f)*(1.2f-.73f*s);
            if(a.alt>30)radius=.095f;
            V dye=light(c,n,direct*(.42f+.66f*s),.49f+.42f*s,b.localSky.at(u,w))*(.58f+.48f*s);
            if(s==1&&rnd(r+17)<.22f)dye=dye*rgb(1.43f,1.14f,.95f);
            V q=a.project(end);
            stroke(f,prev,q,radius,packColor(dye),r+33*j,false);
            if(direct>0&&a.alt<=30)stroke(f,castHerb(a,old,o,n,sun),castHerb(a,end,o,n,sun),
                                         radius,0,r,true);
            prev=q;
        }
    }
}
void drawHerbs(Scene b,Layer* ground,Fragments f){
    if(b.eye.alt>100)return;
    int stride=b.eye.alt<5?8000:62500;
    for(int k=0;k<M;k+=stride)blades<<<(stride+B-1)/B,B>>>(b,ground,f,k,stride);
}
