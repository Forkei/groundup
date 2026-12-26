// Faults and dipping beds, in metres. Compiled as C++ by the land steps and as HLSL by the viewer,
// so the painted beds are the beds that were eroded.
GFUNC float faultA(float x,float y){return y-.36*x-1210+58*GNOISE(x,y,480);}
GFUNC float faultB(float x,float y){return y+.53*x-3860+72*GNOISE(x,y,610);}
GFUNC float horizon(float x,float y,float z){
 return z+.28*x-.13*y+118*GNOISE(x,y,510)+16*GNOISE(x,y,143)
        +(faultA(x,y)>0?86:0)-(faultB(x,y)>0?52:0);
}
GFUNC float damage(float x,float y){
 float mainZone=min(abs(faultA(x,y)),abs(faultB(x,y)));
 float a=.84*y+.32*x+48*GNOISE(x,y,330);
 float b=.77*x-.46*y+29*GNOISE(x,y,220);
 float j=min(abs(GNOISE(a,23,94)),abs(GNOISE(b,17,69)));
 float persistence=clamp(.48f+GNOISE(x+93,y,185),0.f,1.f);
 return max(clamp(1-mainZone/85,0.f,1.f),.72f*persistence*clamp(1-j*6,0.f,1.f));
}
