#pragma once
// Radiance of a Lambertian facet as a fraction of the incoming direct
// beam. This single reflection does not feed back into neighbouring rays.
D V groundNormal(Grid g,int i){
    float sx=g.h[nb(i,0)]-g.h[nb(i,1)];
    float sy=g.h[nb(i,2)]-g.h[nb(i,3)];
    return norm(rgb(-sx,-sy,2*g.dx));
}
D float sourceLight(Grid g,Weather c,Melt snow,int i){
    // a wall is lit by the sky too, not only by the beam: sky/beam luminance
    // .23/1.34 = .17 on a horizontal face (draw.cuh:33-34), ~.12 on a 40 deg wall (OURS).
    float skylit=g.framed()&&g.dx>2?.12f:0.f;
    if(c.shade[i]<=0&&skylit==0)return 0;
    float incidence=sat(dot3(groundNormal(g,i),solar(-3.65f)));
    float open=ramp(.34f,.78f,c.slope[i]);
    float forest=thermalStand(annual(g.h[i]))*(1-open);
    float reflectance=mixf(.17f,.057f,forest);
    reflectance=mixf(reflectance,.79f,ramp(.008f,.19f,snow.snow[i]));
    return reflectance*(incidence*c.shade[i]+skylit);
}
// Integrate max(n dot ray,0) cos(elevation) de from the local horizon to
// zenith. The receiver's tangent plane clips the lower limit in each sector.
D float dome(float p,float q,float tangent){
    float a=atanf(tangent);
    return fmaxf(0,.5f*(p*(.5f*pi-a)+(q-p*tangent)/(1+tangent*tangent)));
}
__global__ void surround(Grid g,Weather c,Melt m,Surface parent,Horizon h,int start){
    int i=start+blockIdx.x*B+threadIdx.x;
    if(i>=M||i>=start+15625)return;
    V n=groundNormal(g,i);
    float z=g.h[i],sky=0,wall=0,bounce=0;
    constexpr int sectors=16;
    #pragma unroll 1
    for(int k=0;k<sectors;k++){
        float theta=2*pi*(k+.5f)/sectors;
        float u=cosf(theta),v=sinf(theta);
        float p=u*n.x+v*n.y;
        float top=-p/n.z;
        float visible=dome(p,n.z,top);
        for(float d=g.dx;d<38000;d+=fmaxf(g.dx,.21f*d)){
            float x=i%N+d*u/g.dx,y=i/N+d*v/g.dx;
            bool outside=x<0||y<0||x>=999||y>=999;
            if(outside){
                x=.01f*(g.x(i)+u*d);y=.01f*(g.y(i)+v*d);
                if(x<0||y<0||x>=999||y>=999)break;
            }
            float elevation=bilinear(outside?parent.g.h:g.h,x,y);
            float slope=(elevation-z)/d;
            if(slope<=top)continue;
            // Each newly visible strip of the opposite wall subtends
            // exactly the solid angle that it removes from the sky.
            top=slope;
            float next=dome(p,n.z,top),weight=fmaxf(0,visible-next);
            int j=ix(int(x+.5f),int(y+.5f));
            float radiance=outside?sourceLight(parent.g,parent.c,parent.m,j):sourceLight(g,c,m,j);
            wall+=weight;
            bounce+=weight*radiance;
            visible=next;
        }
        sky+=visible;
    }
    float total=fmaxf(.001f,sky+wall);
    h.sky[i]=sat(sky/total);
    h.bounce[i]=sat(bounce/total);
}
// Angular clearance relative to the sun on the final terrain. Store
// this continuous quantity so a shadow boundary can cross a cell.
// Use the same beam for reflection and for direct illumination.
__global__ void skyline(Grid g,Grid outer,Weather c,Horizon h,int start){
    int i=start+blockIdx.x*B+threadIdx.x;
    if(i>=M||i>=start+15625)return;
    V s=solar(-3.65f);
    float z=g.h[i],gap=1,at=g.dx;
    for(float d=g.dx;d<38000;d+=fmaxf(g.dx,.057f*d)){
        float x=i%N+d*s.x/g.dx,y=i/N+d*s.y/g.dx;
        bool outside=x<0||y<0||x>=999||y>=999;
        if(outside){
            x=.01f*(g.x(i)+s.x*d);y=.01f*(g.y(i)+s.y*d);
            if(x<0||y<0||x>=999||y>=999)break;
        }
        float elevation=bilinear(outside?outer.h:g.h,x,y);
        float margin=s.z-(elevation-z)/d;
        if(margin<gap){gap=margin;at=d;}
    }
    // Resolve the peak missed between the increasingly long steps.
    if(at>17*g.dx)for(int k=-4;k<=4;k++){
        float d=at*(1+.012f*k);
        float x=i%N+d*s.x/g.dx,y=i/N+d*s.y/g.dx;
        bool outside=x<0||y<0||x>=999||y>=999;
        if(outside){
            x=.01f*(g.x(i)+s.x*d);y=.01f*(g.y(i)+s.y*d);
            if(x<0||y<0||x>=999||y>=999)continue;
        }
        gap=fminf(gap,s.z-(bilinear(outside?outer.h:g.h,x,y)-z)/d);
    }
    h.clearance[i]=gap;
    c.shade[i]=ramp(-.005f,.005f,gap);
}
Horizon illumination(Grid g,Weather c,Melt m,Surface parent){
    Horizon h{device<float>(),device<float>(),device<float>()};
    for(int i=0;i<M;i+=15625)skyline<<<62,B>>>(g,parent.g,c,h,i);
    for(int i=0;i<M;i+=15625){
        if(i%125000==0)check();
        surround<<<62,B>>>(g,c,m,parent,h,i);
    }
    string tag=g.dx==100?"b0":g.dx==2?"b1":g.dx==25?"upper":"flank";
    dump(tag+"sky",h.sky);
    dump(tag+"bounce",h.bounce);
    dump(tag+"shadow",c.shade);
    return h;
}
