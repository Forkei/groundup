#pragma once
// B0 only. Distances below in km. Structures and slip histories are
// invented boundary conditions, not observations of a particular range.
D float lens(float x,float y,float a,float b,float along,float across,float az){
    float u=((x-a)*cosf(az)+(y-b)*sinf(az))/along;
    float v=((y-b)*cosf(az)-(x-a)*sinf(az))/across;
    return fmaxf(0,1-u*u-v*v);
}
D float antecedent(float x,float y){
    // Worn oblique ranges predating shortening. No channels specified.
    float old=470*lens(x,y,45,54,58,27,.56f)+760*lens(x,y,34,72,37,8,-.4f)
             +620*lens(x,y,71,26,38,12,.87f)+370*lens(x,y,19,23,26,6,.61f)
             +250*lens(x,y,74,60,25,6,-.76f)+290*lens(x,y,37,37,25,5,-.35f);
    return (35+old)*ramp(0,14,fminf(fminf(x,y),99.9f-fmaxf(x,y)));
}
// Faults record older weak zones, finite intrusions interrupt the
// country rock. Cache long-wavelength material properties, not relief.
D void country(Grid g,int i,float x,float y){
    float d=0;
    for(int k=0;k<(g.has(Shears)?117:29);k++){
        unsigned key=k*31+78021;
        float az=(k%3==0?1.36f:-.49f)+.72f*(rnd(key)-.5f);
        if(k>=29)az=rnd(key)*pi;
        float a=x-100*rnd(key+1),b=y-100*rnd(key+2);
        float along=a*cosf(az)+b*sinf(az),normal=b*cosf(az)-a*sinf(az);
        float t=along/(9+27*rnd(key+3));
        float w=.24f+1.14f*rnd(key+4);
        if(k>=29){t*=1.7f;w*=.79f;}
        if(g.has(Segments)){
            // Fractures stop at competent packages. Short overlapping
            // strands have individual offsets on entering a fold.
            t*=1.24f;
            normal+=.0016f*(stratZ(x*1000,y*1000,0,g.processes)-160*x+65*y);
        }
        d=fmaxf(d,ramp(1,.38f,fabsf(t))*ramp(w,.04f,fabsf(normal+1.8f*t*t)));
    }
    float hard=0;
    for(int k=0;k<21;k++){
        unsigned key=k*13+311;
        float a=3+12*rnd(key),b=a*(.26f+.52f*rnd(key+1));
        float body=lens(x,y,14+72*rnd(key+2),6+88*rnd(key+3),a,b,pi*rnd(key+4));
        hard=fmaxf(hard,ramp(0,.35f,body)*(.64f+.36f*rnd(key+5)));
    }
    // Unequal dipping packages, in addition to the fine beds.
    float s=stratZ(x*1000,y*1000,0,g.processes)/1370;
    int k=int(floorf(s));
    if(s-k<.82f*rnd(k^331))--k;
    float strength=mixf(.72f,1.31f,rnd(k^817));
    g.resistance[i]=mixf(strength,1.75f,hard)*(1-.42f*d);
    g.damage[i]=d;
    if(g.has(CompositeRock)){
        // At this pitch intact samples overstate contrasts. Include the
        // fractured host rock in the bulk strength of each 100 m column.
        g.resistance[i]=mixf(1,g.resistance[i],.42f);
        g.damage[i]*=.64f;
    }
    if(g.has(Segments)){
        g.damage[i]=.53f*d;
        g.resistance[i]=mixf(g.resistance[i],.76f,d);
    }else if(g.has(Shears)){
        // A connected corridor through the crystalline units beats
        // the strength of the intact clast sampled at the surface.
        g.damage[i]=d;
        g.resistance[i]=mixf(g.resistance[i],.44f,d);
    }
}
// A migrating active front. Peak throw tapers to zero at each end,
// back-tilt decreases linearly toward a fulcrum. Opposite vergences.
D float wedge(float x,float y,float a,float b,float strike,float halfLen,float width){
    float along=((x-a)*sinf(strike)+(y-b)*cosf(strike))/halfLen;
    float offset=((x-a)*cosf(strike)-(y-b)*sinf(strike))/width+.16f*along*along;
    return fmaxf(0,1-along*along)*ramp(-.16f,.08f,offset)*sat(1-offset);
}
// Alternative inherited landscape: displaced blocks on old finite faults.
// One neighbourhood search per size class, only at t=0. Draws belong to
// faults, not pixels. Offset scales with length (10.3389/feart.2022.907543).
D float faulted(float x,float y,unsigned seed){
    float z=0;
    for(float size=31;size>.45f;size*=.43f){
        int u=int(x/size),v=int(y/size);
        seed=hash32(seed);
        for(int a=u-1;a<=u+1;a++)for(int b=v-1;b<=v+1;b++){
            unsigned id=hash32(seed^hash32(a+512*b));
            float L=size*(.87f+.99f*rnd(id));
            float az=2*pi*rnd(id+1),w=L*(.12f+.21f*rnd(id+2));
            float cx=size*(a+rnd(id+3)),cy=size*(b+rnd(id+4));
            float slip=L*(6+19*rnd(id+5));
            z+=slip*wedge(x,y,cx,cy,az,.5f*L,w);
        }
    }
    return z*ramp(0,5,fminf(fminf(x,y),99.9f-fmaxf(x,y)));
}
D float history(float x,float y,int k){
    float v=.035f+.27f*ramp(0,95,k)*lens(x,y,51,49,59,39,1.27f);
    v+=1.17f*wedge(x,y,48,21,-.54f,28,25)*ramp(6,72,k)*mixf(1,.32f,ramp(187,292,k));
    v+=.83f*wedge(x,y,64,70,.46f,28,-27)*ramp(0,43,k);
    v+=1.13f*wedge(x,y,32,55,.21f,19,21)*ramp(88,123,k);
    v+=.88f*wedge(x,y,42,81,-.44f,15,19)*ramp(137,211,k);
    v+=.76f*wedge(x,y,48,37,-1.03f,24,16)*ramp(73,154,k);
    v+=.74f*wedge(x,y,70,43,-.35f,21,-24)*ramp(160,226,k);
    v+=.49f*wedge(x,y,25,27,.79f,20,12)*ramp(226,268,k);
    return .001f*v;
}
// Older, oblique uplift across today's drainage axis. Preserve the
// routed topography through a period of waning slip, then raise the
// younger blocks. Time in the two regimes is part of the same clock.
D float migrate(float x,float y,int k){
    float old=.76f*wedge(x,y,46,57,1.04f,47,19)
             +.68f*wedge(x,y,36,39,-1.23f,28,-19)
             +.42f*wedge(x,y,64,76,-.77f,32,14)
             +.55f*wedge(x,y,62,18,.83f,24,-18);
    float relict=.001f*(.013f+old);
    return mixf(relict,history(x,y,k),ramp(54,118,k));
}

// Break part of the regional slip budget into finite faults.
// Distribute throw in space and time, reversing the dipping side
// between vergences. The regional coefficient is not a mass constraint.
D float partition(float x,float y,int k){
    float slip=0;
    unsigned seed=12073;
    for(float size=16;size>1.3f;size*=.43f){
        int u=int(x/size),v=int(y/size);
        seed=hash32(seed);
        for(int a=u-1;a<=u+1;a++)for(int b=v-1;b<=v+1;b++){
            unsigned id=hash32(seed^hash32(a+512*b));
            float start=255*rnd(id+1),life=90+155*rnd(id+2);
            if(k<start||k>=start+life)continue;
            float L=size*(1+.75f*rnd(id)),w=L*(.16f+.28f*rnd(id+3));
            float cx=size*(a+rnd(id+4)),cy=size*(b+rnd(id+5));
            float az=(rnd(id+6)-.5f)*2.1f+(rnd(id+7)>.5f?pi:0.f);
            float rate=ramp(start,start+.18f*life,k)*ramp(start+life,start+.65f*life,k);
            slip+=rate*(.39f+.85f*rnd(id+8))*wedge(x,y,cx,cy,az,.5f*L,w);
        }
    }
    return .79f+slip;
}
