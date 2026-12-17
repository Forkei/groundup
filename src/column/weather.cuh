#pragma once
D float horizon(Grid g,Grid outer,int i,float3 s){
    float x=i%N,y=i/N,z=g.h[i];
    for(float d=g.dx;d<45000;d+=fmaxf(g.dx,d*.092f)){
        float u=x+s.x*d/g.dx,v=y+s.y*d/g.dx;
        float h=0;
        if(u>=0&&v>=0&&u<N-1&&v<N-1)h=bilinear(g.h,u,v);
        else {
            u=(g.x(i)+s.x*d)*.01f;v=(g.y(i)+s.y*d)*.01f;
            if(u<0||v<0||u>N-1||v>N-1)break;
            h=bilinear(outer.h,u,v);
        }
        if(h>z+d*s.z+.002f)return 0;
        if(z+d*s.z>5000)break;
    }
    return 1;
}
D float grade(Grid g,int i){
    float s=0;
    for(int k=0;k<8;k++)s=fmaxf(s,(g.h[i]-g.h[nb(i,k)])/(g.dx*len(k)));
    return s;
}
__global__ void air(Grid g,Grid outer,Weather c,Weather parent,int start){
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M||i>=start+62500)return;
    float z=g.h[i];
    float dx=(g.h[nb(i,0)]-g.h[nb(i,1)])/(2*g.dx);
    float dy=(g.h[nb(i,2)]-g.h[nb(i,3)])/(2*g.dx);
    c.slope[i]=grade(g,i);
    c.bowl[i]=(g.h[nb(i,0)]+g.h[nb(i,1)]+g.h[nb(i,2)]+g.h[nb(i,3)]-4*g.h[i])/(g.dx*g.dx);
    c.T[i]=annual(z);c.gs[i]=season(c.T[i]).x;
    float hours=0,E=0;
    for(int k=0;k<26;k++){
        float3 s=solar(.5f*k-6.25f);
        float w=s.z-dx*s.x-dy*s.y;
        if(w<=0||s.z<0)continue;
        float f=horizon(g,outer,i,s)*.5f;
        hours+=f;E+=w*rsqrtf(1+dx*dx+dy*dy)*f;
    }
    c.sun[i]=hours;c.energy[i]=E;c.shade[i]=horizon(g,outer,i,solar(-3.65f));
    // Westerly. Lift over a 2 km fetch plus drying under an upwind ridge.
    float x=g.x(i)*.01f,y=g.y(i)*.01f;
    if(g.dx==100){
        float deficit=0;
        for(int k=1;k<=300;k+=3)
            deficit=fmaxf(deficit,(float(g.h[ix(i%N-k,i/N)])-z)*expf(-k/120.f));
        float lift=fmaxf(0,z-bilinear(g.h,x-20,y));
        c.P[i]=(.82f+.00027f*z+.0009f*lift)*expf(-deficit/1950);
    }else{
        float dz=z-bilinear(outer.h,x,y);
        c.P[i]=bilinear(parent.P,x,y)*expf(.0004f*dz+.13f*dx);
    }
}
void weather(Grid g,Grid outer,Weather c,Weather parent){
    for(int i=0;i<M;i+=62500)air<<<245,B>>>(g,outer,c,parent,i);
}
// Interior of the orbital frame. Prefer relief on both sides of the
// thermal tree limit, surface water, and both sunlit and shaded slopes.
__global__ void window(Grid g,Weather c,Key* best){
    CELL;
    if(abs(i%N-500)>135||abs(i/N-500)>220||fabsf(c.gs[i]-4.96f)>g.band||g.ice[i]>1)return;
    float wet=0,light=0,cliffs=0,highWater=0;
    bool through=false;
    float largestIn=0,allIn=0,largestOut=0,allOut=0,litFlow=0,outSlope=0,section=0,alpine=0;
    for(int y=-11;y<=10;y++)for(int x=-11;x<=10;x++){
        int j=i+x+y*N;
        if(abs(x)<5&&abs(y)<5&&g.ice[j]>3)return;
        // The fine boundary transfers bed and drainage, not the water
        // stage of an impoundment straddling a rim. Use a river reach.
        if(g.area[j]>=75&&g.lake[j]>(abs(x)>=6||abs(y)>=6?.1f:2.f))return;
        if(x< -10||y< -10||x>9||y>9){
            int r=g.to[j],u=r%N-i%N,v=r/N-i/N;
            if(u>=-10&&u<10&&v>=-10&&v<10){
                largestIn=fmaxf(largestIn,g.area[j]);allIn+=g.area[j];
                through|=g.area[j]>=100;
            }
            continue;
        }
        if((x< -8||x>=8)&&(y< -8||y>=8)&&g.area[j]>100)return;
        // A diagonal exit intersects the fine rim between two coarse
        // faces. Use a transverse section across each large outlet.
        if(x==-10||x==9||y==-10||y==9){
            int r=g.to[j],u=r%N-i%N,v=r/N-i/N;
            if(u< -10||u>9||v< -10||v>9){
                if(g.area[j]>100&&u!=x&&v!=y)return;
                allOut+=g.area[j];
                if(g.area[j]>largestOut){
                    largestOut=g.area[j];
                    outSlope=(g.h[j]-g.h[r])/100;
                    int d=u==x?1:N;
                    // Look for low banks on the way out, flanked by
                    // higher ground on BOTH sides of the outlet.
                    section=.5f*(fminf(g.h[j-d]+g.h[r-d],g.h[j+d]+g.h[r+d])-g.h[j]-g.h[r]);
                }
            }
        }
        if(x>=-4&&x<4&&y>=-5&&y<5){
            light+=c.shade[j];
            cliffs+=c.slope[j]>.78f;
            if(!c.shade[j]||g.lake[j]>.03f)continue;
            wet=fmaxf(wet,g.area[j]);
            if(abs(x)<4&&abs(y)<5&&g.h[j]>g.site&&c.slope[j]<.63f)highWater=fmaxf(highWater,g.area[j]);
            float active=ramp(75,330,g.area[j])*ramp(.69f,.27f,c.slope[j]);
            litFlow+=active;
            alpine=fmaxf(alpine,active*ramp(2130,2640,g.h[j]));
        }
    }
    if(!through||highWater<75||wet<145||largestIn<.40f*allIn||!litFlow)return;
    float glacier=0,nearby=0,forest=0,head=0;
    for(int y=-48;y<=48;y+=3)for(int x=-88;x<=88;x+=3)
        {
            int j=i+x+N*y;
            float fraction=ramp(12,65,g.ice[j]);
            glacier+=fraction;
            if(abs(x)<34&&abs(y)<22){
                head+=ramp(2800,3200,g.h[j]);
                nearby+=fraction;
                forest+=ramp(6.4f,7.1f,c.gs[j]);
            }
        }
    float score=1.5f*ramp(11,54,light)+1.4f*ramp(.43f,.04f,outSlope)
               +1.4f*ramp(-2,16,section)+1.2f*ramp(0,4,litFlow)
               +1.4f*ramp(170,900,largestIn)+2.5f*ramp(.66f,.97f,largestOut/allOut)
               +5.1f*alpine+4.8f*ramp(3,68,glacier)-.032f*nearby
               +.8f*ramp(0,65,forest)-.005f*head-.022f*cliffs-.72f*fabsf(c.gs[i]-4.7f);
    if(score<=0)return;
    atomicMax(best,(Key(__float_as_uint(score))<<32)+i);
}
