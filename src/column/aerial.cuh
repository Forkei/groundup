#pragma once
// Reconstruct stage inside the occupied valley. Subpixel integration is
// bounded by true wet width. Large bars above flood stage remain vegetated.
__device__ __noinline__ V corridor(Grid g,float x,float y,float pixel,V base){
    int bin=ix(int(x),int(y));
    bin=(bin%N)/4+bins*((bin/N)/4);
    Watercourse stream=g.stream;
    float bed=smoothField(g.h,x,y);
    float wet=0,bar=0,nearest=1.e7f;
    // This kernel already runs once per ray in a 3x3 or 2x2 quadrature.
    float aa=fmaxf(.09f,(g.dx==2?.29f:.18f)*pixel);
    float shoalLight=0,film=0,damp=0;
    if(g.dx==2){
        float extent=cellAverage(stream.active,x,y);
        bar=extent*(.89f-.27f*blockMargin(2*x,2*y,1.1f,73219));
    }
    // Intersect the actual still surface with the bed. Interpolating
    // depths alone turns one flooded cell into a large round pond.
    int px=ix(int(x+.5f),int(y+.5f));
    float depth=fminf(g.lake[px],g.h[px]+g.lake[px]-bed);
    int end=stream.offset[bin+1];
    for(int k=stream.offset[bin];k<end;k++){
        Reach segment=stream.channel[stream.index[k]];
        ThreadPoint a=segment.a,b=segment.b;
        float u=b.x-a.x,v=b.y-a.y;
        float t=sat(((x-a.x)*u+(y-a.y)*v)/fmaxf(.00001f,u*u+v*v));
        float d=g.dx*hypotf(x-a.x-t*u,y-a.y-t*v);
        float radius=.5f*mixf(a.width,b.width,t);
        float apron=mixf(a.apron,b.apron,t);
        float dz=bed-mixf(a.z,b.z,t);
        float loose=mixf(a.load,b.load,t);
        float cover=ramp(.21f*radius+.09f*g.dx,.02f*radius,dz);
        // Falling water exposes a bar core. Woody pioneers return
        // toward the edge above the shallow mobile bed.
        float active=ramp(apron+aa,.22f*apron-aa,d)*sat(apron/aa);
        if(g.dx>2){
            float exposed=g.dx==100?bilinear(stream.active,x,y):0;
            float bankfull=mixf(a.bankDepth,b.bankDepth,t);
            float inundated=ramp(2.4f*bankfull+.013f*g.dx,.3f*bankfull,dz);
            bar=fmaxf(bar,cover*inundated*fmaxf(active,exposed)*(.12f+.84f*loose));
        }
        float submerged=ramp(radius+aa,radius-aa,d)*sat(radius/aa);
        if(g.dx==2){

            // Assign the nearest cross section, so the upstream
            // pool does not flood the bank of a lower riffle.
            float dist=d/fmaxf(.07f,radius);
            if(dist<nearest){
                nearest=dist;

                float gravel=bilinear(g.soil,x,y);
                float mobile=sat(loose+.35f*gravel);
                float bank=ramp(.31f,.035f,dz)*ramp(apron+aa,.18f*apron,d);
                bar=fmaxf(bar,bank*(.19f+.79f*mobile)*ramp(0,.63f,radius));
                // Shallow, fast riffles expose more of the gravel bed.
                float grade=(a.z-b.z)/(g.dx*fmaxf(.32f,hypotf(u,v)));
                float centre=mixf(a.bankDepth,b.bankDepth,t);
                float rise=dist*dist;
                // Low stage exposes the high side of an asymmetric
                // section. Limit optical depth by the resolved bed.
                float head=fminf(-dz,centre*(1-rise));
                float sub=bilinear(g.scar,x,y);
                float rough=.014f+.036f*sat(sub)+.024f*blockMargin(2*x,2*y,2.1f,1871);
                float obstacle=blockMargin(2*x,2*y,.58f,6411);
                head-=rough*obstacle;
                film=fmaxf(0,head);
                // Broken whitewater at protruding blocks and steps,
                // leaving a transmitted bed between them.
                float riffle=ramp(.047f,.43f,grade)*ramp(.30f,.02f,film);
                shoalLight=riffle*(.04f+.96f*obstacle)*ramp(.115f,.028f,centre)
                            *ramp(.003f,.025f,film);
                wet=ramp(-.004f,.023f,head)*sat(radius/aa);
                damp=ramp(-.165f,.0f,head)*ramp(2,1,dist);
                bar=fmaxf(bar,ramp(1.7f,1,dist)*ramp(.33f,.08f,dz)*ramp(.01f,.45f,radius));
            }
        }
        if(g.dx>2)wet=fmaxf(wet,submerged);
    }
    V gravel=blend(rgb(.095f,.101f,.081f),rgb(.246f,.238f,.226f),bar);
    gravel=gravel*(1-.46f*damp);
    V water=blend(rgb(.058f,.109f,.114f),rgb(.024f,.062f,.068f),sat(wet+depth));
    if(g.dx==2&&wet>0){
        // Share the transmitted gravel colour and extinction of the
        // close view. Photons cross the column on the way in and out.
        float path=film*(1+1/solar(-3.65f).z);
        V trans=rgb(expf(-7*path),expf(-4*path),expf(-3*path));
        V bottom=blend(base,gravel,bar)*.57f;
        water=bottom*trans+rgb(.038f,.083f,.085f)*(rgb(1,1,1)-trans);
        water=blend(water,rgb(.326f,.371f,.368f),.041f+.34f*shoalLight);
    }
    return blend(blend(base,gravel,bar),water,fmaxf(wet,ramp(.18f,2.4f,depth)));
}
// Clamp the optically saturated part before interpolation. A several
// metre snow deposit in one pocket cannot whiten a dry adjacent wall.
D float opticalMargin(float* snow,float x,float y){
    int u=floorf(x),v=floorf(y);
    float row[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        float m[4];
        #pragma unroll
        for(int k=0;k<4;k++)m[k]=fminf(.36f,fmaxf(-.27f,snow[ix(u+k-1,v+j-1)]));
        row[j]=spline(m[0],m[1],m[2],m[3],x-u);
    }
    return spline(row[0],row[1],row[2],row[3],y-v);
}
// Coherent snow accumulates in lee recesses. Bare rock re-emerges
// when the actual inclined surface cannot support a continuous sheet.
D float retained(float margin,float grade,float energy,bool deep=false){
    float fraction=ramp(-.015f,.22f,margin);
    // unloading on a steep bed applies to a thin cover; .18-.34 m SWE fills the bed.
    float unload=ramp(.57f,1.32f,grade)*(deep?1-ramp(.18f,.34f,margin):1.f);
    float sun=ramp(1,8,energy);
    return fraction*(1-unload*.97f)*(1-.18f*sun*ramp(.28f,.02f,margin));
}
// Deposited mass per bed area and coarse fraction control both
// material coverage and block size. Use actual abrasion and scar depth.
D float3 rockDebris(Grid g,float x,float y){
    int u=floorf(x),v=floorf(y);
    float2 chips=make_float2(0,0);
    for(int j=0;j<=1;j++)for(int i=0;i<=1;i++){
        float w=(i?x-u:1-x+u)*(j?y-v:1-y+v);
        float2 t=g.talus[ix(u+i,v+j)];chips.x+=w*t.x;chips.y+=w*t.y;
    }
    float volume=chips.x+chips.y;
    float cover=1-expf(-volume/(.034f*g.dx));
    return rgb(cover,chips.y/fmaxf(.001f,volume),
               ramp(.06f,.74f,(bilinear(g.gully,x,y)+bilinear(g.scar,x,y))/g.dx));
}
D V rockPatch(Grid g,float x,float y){
    int i=floorf(x),j=floorf(y);
    V a=blend(rockColor(g.rock[ix(i,j)]),rockColor(g.rock[ix(i+1,j)]),x-i);
    V b=blend(rockColor(g.rock[ix(i,j+1)]),rockColor(g.rock[ix(i+1,j+1)]),x-i);
    return blend(a,b,y-j);
}
// Project the exposed, angular upper faces of individual clasts.
// Constrain their population to the two transported size fractions.
D V clastNormal(Grid g,float x,float y,V normal,float3 debris,float strength){
    float size=.20f+1.19f*debris.y;
    if(debris.x<.025f||strength<.001f)return normal;
    float u=g.x0+x*g.dx,v=g.y0+y*g.dx;
    float a=(.86f*u+.51f*v)/size,b=(-.51f*u+.86f*v)/size;
    int ix0=floorf(a),iy0=floorf(b);
    float z=0;
    V face=normal;
    for(int j=iy0-1;j<=iy0+1;j++)for(int i=ix0-1;i<=ix0+1;i++){
        unsigned id=hash32(i^hash32(j));
        if(rnd(id+1)>debris.x)continue;
        float dx=a-i-rnd(id+2),dy=b-j-rnd(id+3);
        float angle=pi*rnd(id+4),c=cosf(angle),s=sinf(angle);
        float q=dx*c+dy*s,r=dy*c-dx*s;
        float h=.24f+.53f*rnd(id+5)-.65f*fabsf(q)-1.09f*fabsf(r);
        if(h<=z)continue;
        float fx=c*copysignf(.65f,q)-s*copysignf(1.09f,r);
        float fy=s*copysignf(.65f,q)+c*copysignf(1.09f,r);
        face=norm(normal+rgb(.86f*fx-.51f*fy,.51f*fx+.86f*fy,0)*.62f);z=h;
    }
    return norm(blend(normal,face,strength*ramp(.36f,.88f,size)));
}
// Differential melt around englacial debris. Optical relief only.
// Metres in the ablation zone, diminishing under continuous firn.
D float meltRelief(float x,float y){
    float outcrop=variation(x,y,39,8467);
    float debris=variation(x,y,13,5519);
    float grit=variation(y,x,6.3f,34215);
    return 3.8f*outcrop+2.6f*debris+1.23f*grit;
}
// Follow the upstream characteristic from the hit, carrying the largest
// extensional opening and intercepted rockfall from adjacent bare walls.
// Convergent flow compresses the wall sources into medial debris bands.
__device__ __noinline__ V glacier(Grid g,float x,float y,float snow,float strength,V& normal){
    float rock=0,crack=0,medial=0;
    // Principal extension of the surface velocity. Project finite
    // opening traces transverse to it and move their material origins
    // back along a short history, below the resolution of the ice mesh.
    float ax=bilinear(g.iceX,x+.5f,y)-bilinear(g.iceX,x-.5f,y);
    float ay=bilinear(g.iceY,x,y+.5f)-bilinear(g.iceY,x,y-.5f);
    float cross=bilinear(g.iceX,x,y+.5f)-bilinear(g.iceX,x,y-.5f)
               +bilinear(g.iceY,x+.5f,y)-bilinear(g.iceY,x-.5f,y);
    float theta=.5f*atan2f(cross,ax-ay);
    float nx=cosf(theta),ny=sinf(theta);
    // Tensile opening normal to the principal extension. A step
    // produces a transverse rift when extension follows the flow.
    float vx=bilinear(g.iceX,x,y),vy=bilinear(g.iceY,x,y);
    float tensile=ramp(0,12,hypotf(vx,vy))*ramp(.68f,.96f,
        fabsf(vx*nx+vy*ny)/fmaxf(.01f,hypotf(vx,vy)));
    float trace=0,lip=0;
    float age=0;
    float u=x,v=y;
    for(int k=0;k<88;k++){
        float dx=bilinear(g.iceX,u,v),dy=bilinear(g.iceY,u,v);
        float speed=hypotf(dx,dy),h=bilinear(g.ice,u,v);
        if(h<2||speed<.4f||age>144)break;
        dx/=speed;dy/=speed;
        // Intersect the lateral rock wall within one mesh pitch.
        // Taper capture on a level forefield and where ice continues.
        float halfWidth=1.38f;
        float a=bilinear(g.ice,u+halfWidth*dy,v-halfWidth*dx);
        float b=bilinear(g.ice,u-halfWidth*dy,v+halfWidth*dx);
        float surface=bilinear(g.h,u,v);
        float left=bilinear(g.h,u+halfWidth*dy,v-halfWidth*dx)-surface;
        float right=bilinear(g.h,u-halfWidth*dy,v+halfWidth*dx)-surface;
        float supply=fmaxf(ramp(25,1,a)*ramp(0,49,left),ramp(25,1,b)*ramp(0,49,right));
        // Follow a band back to the end of a rocky divider. Both
        // arms must have thicker ice than the source and feed into
        // the joining flow. This is entrained dirt, not added ice.
        if(a>h&&b>h){
            float across=fminf(a,b);
            float spur=ramp(9,43,across-h)*ramp(54,12,h);
            float va=bilinear(g.iceY,u+halfWidth*dy,v-halfWidth*dx)*dx-
                     bilinear(g.iceX,u+halfWidth*dy,v-halfWidth*dx)*dy;
            float vb=bilinear(g.iceY,u-halfWidth*dy,v+halfWidth*dx)*dx-
                     bilinear(g.iceX,u-halfWidth*dy,v+halfWidth*dx)*dy;
            medial=fmaxf(medial,spur*ramp(0,2,va-vb)*ramp(144,80,age));
        }
        // Individual rockfall tracks start at the foot of the wall.
        // A finite scar feeds a small region of the passing ice.
        float plume=0;
        if(supply>.001f){
            int m=int(u/1.82f),n=int(v/1.82f);
            for(int j=n-1;j<=n+1;j++)for(int i=m-1;i<=m+1;i++){
                unsigned seed=hash32(i^hash32(j+443017));
                float rx=u-1.82f*(i+rnd(seed)),ry=v-1.82f*(j+rnd(seed+5));
                float across=fabsf(rx*dy-ry*dx),along=fabsf(rx*dx+ry*dy);
                float e=ramp(.12f+.25f*rnd(seed+91),.02f,across)*ramp(.42f,.08f,along);
                plume=fmaxf(plume,e);
            }
        }
        float side=supply*ramp(4,17,h)*ramp(.4f,2,speed)*ramp(144,108,age);
        // Accumulate supply at the margin per metre of travel.
        // Diffuse the signal of very old sources.
        rock+=side*(.14f+3.1f*plume)*expf(-.005f*age);
        float opening=ramp(.015f,.18f,bilinear(g.strain,u,v));
        crack=fmaxf(crack,opening*expf(-.06f*age));
        // Draw each opening once. The older stations already
        // contribute the strain and debris history above.
        if(k==0&&opening>.05f){
            // Project fracture sites fixed in world coordinates, not
            // the absolute position onto the changing principal frame.
            float px=100*u,py=100*v;
            int ix0=int(px/37),iy0=int(py/37);
            for(int j=iy0-1;j<=iy0+1;j++)for(int i=ix0-1;i<=ix0+1;i++){
                unsigned seed=hash32(i^hash32(j+15857));
                float a=px-37*(i+rnd(seed)),b=py-37*(j+rnd(seed+5));
                float t=ny*a-nx*b;
                float r=nx*a+ny*b+t*(.52f*rnd(seed+7)-.26f);
                r+=t*t*(rnd(seed+11)-.5f)*.017f;
                float gap=ramp(1.7f+4.1f*rnd(seed+21),.55f,fabsf(r))*
                          ramp(14+21*rnd(seed+18)+21*tensile,5,fabsf(t));
                float depth=gap*opening*(.68f+.85f*tensile)*expf(-age*.31f);
                if(depth>trace){
                    trace=depth;
                    lip=2.f*depth*ramp(.3f,2.4f,fabsf(r))*copysignf(1,r);
                }
            }
        }
        // Integrate a midpoint step in the interpolated field.
        float step=.22f;
        float mx=u-.5f*step*dx,my=v-.5f*step*dy;
        dx=bilinear(g.iceX,mx,my);dy=bilinear(g.iceY,mx,my);
        speed=fmaxf(.1f,hypotf(dx,dy));
        u-=step*dx/speed;v-=step*dy/speed;age+=step*100/speed;
    }
    // Opposite lips of a finite crevasse face opposite directions.
    // The snow bridge reduces both relief and aperture.
    float px=100*x,py=100*y;
    float sediment=variation(py,px,35,7356)*.34f+variation(px,py,12,57781)*.43f
                  +variation(py,px,5,597)*.23f;
    float loose=1-expf(-rock-3.1f*medial);
    float dirty=sat(loose+.66f*(1-strength));
    float abrasion=(.085f+.78f*dirty+.26f*crack)*(1-.72f*snow);
    float ddx=meltRelief(px-3,py)-meltRelief(px+3,py);
    float ddy=meltRelief(px,py-3)-meltRelief(px,py+3);
    normal=norm(normal+rgb(ddx,ddy,0)*(abrasion/6)-rgb(nx,ny,0)*(.39f*lip*(1-.82f*snow)));
    V ice=blend(rgb(.069f,.072f,.077f),rgb(.196f,.266f,.297f),strength);
    ice=ice*(1-.16f*crack);
    float cover=sat(loose+.93f*(sediment-.5f)*dirty);
    ice=blend(ice,rgb(.044f,.041f,.038f),.93f*cover);
    ice=ice*(1+(.17f+.56f*dirty)*(sediment-.5f));
    return blend(ice,rgb(.69f,.75f,.81f)*(.88f+.22f*sediment),snow)*(1-trace*(.58f-.41f*snow));
}
D V survey(const Scene& b,float x,float y,V normal,float pixel,float wt,float sky,float2 horizon,Facets f){
    float2 pos=f.pos(b,x,y);
    float px=pos.x,py=pos.y;
    float d=.53f;
    float east=f.sample(f.z,px+d,py)-f.sample(f.z,px-d,py);
    float north=f.sample(f.z,px,py+d)-f.sample(f.z,px,py-d);
    V localNormal=norm(rgb(-east,-north,2*d*f.dx));
    V parentNormal=normal;
    normal=norm(blend(normal,localNormal,.86f));
    float flow=f.sample(f.flow,px,py);
    float shadow=f.sample(f.sun,px,py);
    float2 t=b.coarse(x,y),mid=b.belt(x,y);
    float u=t.x,v=t.y;
    // the rock at the hit (geology.h, frame z - R with R from the parent's lift):
    // weathered face, fresh rock and its talus. Members below a 20 m pixel,
    // the formation as one body above.
    V weathered=rgb(.152f,.149f,.145f),fresh=weathered,scree=rgb(.177f,.168f,.153f);
    const bool own=b.far.g.lift!=nullptr;
    if(own){
        double R=b.far.g.raisedAt(u,v);
        geology::Stratum st=geology::rock(100.*u,100.*v,double(f.sample(f.z,px,py))-R,pixel>20);
        double r0,g0,b0,r1,g1,b1;
        geology::reflectance(st,true,pixel>20,&r0,&g0,&b0);
        geology::reflectance(st,false,pixel>20,&r1,&g1,&b1);
        weathered=rgb(r0,g0,b0);fresh=rgb(r1,g1,b1);
        scree=blend(fresh,weathered,.35f);
    }
    float grade=hypotf(normal.x,normal.y)/fmaxf(.05f,normal.z);
    // Gravitational support depends on the slope across a whole pack
    // cell. Joint faces still determine whether rock protrudes.
    float r=20/f.dx;
    float gx=f.sample(f.z,px+r,py)-f.sample(f.z,px-r,py);
    float gy=f.sample(f.z,px,py+r)-f.sample(f.z,px,py-r);
    float support=hypotf(gx,gy)/40;
    if(own){
        // only faces show their own bed. Below about 36 degrees the ground is covered by its own rubble:
        // the mean rock of the slope above, mixed, so contacts lose their edge and joints disappear.
        float wx=100*u,wy=100*v;
        float ox=150*(variation(wx,wy,170,77101)-.5f)+50*(variation(wx,wy,43,77102)-.5f);
        float oy=150*(variation(wx,wy,170,77103)-.5f)+50*(variation(wx,wy,43,77104)-.5f);
        double z=double(f.sample(f.z,px,py))-b.far.g.raisedAt(u,v)+20+45*variation(wx,wy,88,77105);
        geology::Stratum up=geology::rock(wx+ox,wy+oy,z,true);
        double r0,g0,b0,r1,g1,b1;
        geology::reflectance(up,true,true,&r0,&g0,&b0);
        geology::reflectance(up,false,true,&r1,&g1,&b1);
        V mixed=blend(rgb(r1,g1,b1),rgb(r0,g0,b0),.62f)*(.84f+.32f*variation(wx,wy,23,77106));
        float shown=fmaxf(ramp(.70f,1.12f,support),.7f*ramp(.95f,1.4f,grade));
        weathered=blend(mixed,weathered,shown);fresh=blend(mixed,fresh,shown);scree=blend(mixed,scree,.25f);
    }
    const auto& a=b.far;
    float sun=b.regional.beam(u,v);
    float energy=bilinear(a.c.energy,u,v);
    // Test whether the face extends through the observed snow.
    // The finer exposure pass resolves more of the ledge height.
    float snow=retained(opticalMargin(a.m.margin,u,v),grade,energy,own);
    if(wt>0){
        sun=mixf(sun,b.mountain.beam(mid.x,mid.y),wt);
        float e=bilinear(b.flank.c.energy,mid.x,mid.y);
        float cover=bilinear(b.flank.g.damage,mid.x,mid.y);
        float margin=opticalMargin(b.flank.m.margin,mid.x,mid.y);
        float relief=f.sample(f.ledge,px,py);
        float delta=.094f*fminf(1.1f,fmaxf(0,relief)*sqrtf(4/f.dx));
        float moisture=.68f*variation(100*u,100*v,42,58862)+.32f*variation(100*v,100*u,12,6887);
        float marginal=ramp(.0f,.08f,margin)*ramp(.42f,.23f,margin);
        margin-=.24f*(1-moisture)*marginal;
        if(own){
            // the edge of late snow follows blocks, runnels and ledges: depth varies by decimetres over metres.
            float rough=.40f*variation(100*u,100*v,64,77131)+.34f*variation(100*u,100*v,21,77132)+.26f*variation(100*v,100*u,8,77133);
            margin+=(.36f*(rough-.5f)-.10f*fminf(1.f,fabsf(relief)/6))*ramp(1.1f,.25f,margin);
        }
        float local=retained(margin-delta*ramp(.36f,.18f,margin),support,e,own);
        snow=mixf(snow,mixf(local,cover,ramp(5,24,pixel)),wt);
    }
    sun=fminf(sun,shadow);
    V albedo=cellAverage(a.lit,u,v);
    // Concentrated runoff wets the talus. Shallow snow vanishes on
    // exposed sunny steps before it melts out of their lee.
    float fall=sat(dot3(normal,solar(-3.65f)));
    snow=sat(snow*(1.18f-.42f*fall*sun)*ramp(1.46f,.68f,grade));
    float wet=ramp(1.5f,15,flow);
    float warmth=ramp(3.9f,6.6f,bilinear(a.c.gs,u,v));
    float pasture=ramp(.83f,.34f,grade)*warmth;
    V herbs=blend(rgb(.184f,.147f,.088f),rgb(.077f,.086f,.052f),wet);
    float bars=bilinear(a.l.humus,u,v);
    albedo=blend(albedo,herbs,.36f*pasture*(1-bilinear(a.l.litter,u,v))*(1-bars));
    if(wt>0){
        // The intermediate footprint resolves wet meadows and scree
        // pockets within the parent mean, before individual crowns.
        float wx=100*u,wy=100*v;
        float colony=.48f*variation(wx,wy,94,82451)+.33f*variation(wx,wy,26,8271)
                    +.19f*variation(wx,wy,7.3f,41221);
        float convergent=ramp(.0001f,.005f,cellAverage(b.flank.c.bowl,mid.x,mid.y));
        float cover=ramp(.19f,.93f,colony+.36f*convergent-.23f*support);
        float active=ramp(.1f,1.3f,bilinear(a.g.fill,u,v));
        float soil=ramp(1.03f,.42f,support)*ramp(3500,2100,f.sample(f.z,px,py));
        float grass=sat(soil*(.51f+.49f*warmth)+.18f*active);
        V sod=blend(rgb(.166f,.139f,.096f),rgb(.067f,.077f,.044f),cover);
        V matrix=blend(rgb(.118f,.109f,.096f),rgb(.17f,.164f,.153f),colony);
        albedo=blend(albedo,blend(matrix,sod,grass),
                     wt*.77f*(1-bilinear(a.l.litter,u,v))*(1-bars));
        float frost=variation(wx,wy,9.3f,82786);
        albedo=albedo*(1+wt*(.17f*(frost-.5f)-.10f*convergent));
    }
    albedo=albedo*(1-.23f*wet);
    // Stand occupancy over the wide footprint. At 4 m, use the actual
    // height samples of the crown library for gaps and shadow lengths.
    float density=f.sample(f.stand,px,py);
    V needles=rgb(.018f,.033f,.025f);
    if(own){
        // stands differ in age, species and closure; gaps from fire, wind throw, wet ground and rock.
        float wx=100*u,wy=100*v;
        float stand=.45f*variation(wx,wy,310,77121)+.33f*variation(wx,wy,105,77122)+.22f*variation(wx,wy,38,77123);
        density*=ramp(.20f,.46f,stand+.12f*(1-ramp(.2f,.9f,grade)));
        needles=blend(rgb(.018f,.031f,.016f),rgb(.044f,.058f,.024f),ramp(.40f,.72f,stand));
    }
    if(f.dx<10){
        V sunDir=solar(-3.65f);
        float shade=0;
        float tree=density;
        for(int k=1;k<=8;k++){
            float u=px+k*sunDir.x,v=py+k*sunDir.y;
            float crown=f.sample(f.stand,u,v);
            float rayDist=f.sample(f.z,px,py)-f.sample(f.z,u,v)+k*sunDir.z*f.dx;
            shade=fmaxf(shade,ramp(1,6,crown)*ramp(-1,5,crown-tree-rayDist));
        }
        density=ramp(.25f,4.6f,tree);
        sun*=1-.83f*shade*(1-.23f*density);
        // A crown facing the sun receives beam before its lower
        // neighbours. Do not light the whole stand with the DEM normal.
        float rise=f.sample(f.stand,px+sunDir.x,py+sunDir.y)-
                   f.sample(f.stand,px-sunDir.x,py-sunDir.y);
        float rim=fminf(.37f,fmaxf(-.37f,rise/(2*f.dx)));
        needles=needles*(.89f+.29f*ramp(2,15,tree)-.65f*rim);
        albedo=blend(albedo,needles,density*.46f*(1-bars));
    }
    albedo=blend(albedo,needles,.88f*density*(1-bars));
    float face=ramp(.56f,1.18f,grade);
    V cliff=blend(rgb(.152f,.149f,.145f),rgb(.081f,.079f,.076f),face);
    if(own)cliff=blend(weathered,fresh,.35f*face); // fresher where steep faces fail
    albedo=blend(albedo,cliff,.79f*face*(1-density));

    if(wt>0){
        Grid g=b.flank.g;
        float3 debris=rockDebris(g,mid.x,mid.y);
        // The exported chip field is cumulative, so cut cells may
        // have already lost the old apron. Incised channels expose
        // the rough substrate and wet gravel below that layer.
        float washed=ramp(.012f,.28f,bilinear(g.gully,mid.x,mid.y)/g.dx);
        float talus=debris.x*(1-density)*(1-.86f*washed);
        // Outcrops occupy protruding faces, declining beneath debris.
        float ledge=f.sample(f.ledge,px,py)/f.dx;
        // Only weathered cover near the surface remains visible.
        // Damp fines at a stable slope foot take root between blocks.
        float stable=ramp(.84f,.36f,support);
        float turf=stable*sat(.28f+.50f*warmth+.22f*wet);
        talus*=sat(1-.84f*turf-1.6f*fmaxf(0,ledge));
        float peel=ramp(.38f,1.1f,grade)*ramp(-.17f,.11f,ledge);
        V bare=own?weathered:rockPatch(g,mid.x,mid.y)*.65f;
        V rubble=own?blend(scree,scree*.72f,debris.y):blend(rgb(.177f,.168f,.153f),rgb(.103f,.103f,.101f),debris.y);
        rubble=rubble*(1-.28f*wet);
        albedo=blend(albedo,bare,wt*.86f*peel);
        albedo=blend(albedo,rubble,wt*talus);
        albedo=albedo*(1+.43f*wt*fminf(.33f,fmaxf(-.51f,ledge)));
        albedo=own?blend(albedo,fresh,.5f*debris.z*wt):albedo*(1-.23f*debris.z*wt);
    }
    // Deep snow buries the small contact steps. Keep the larger
    // relief and cast shadows, but suppress the joint-scale normal.
    normal=norm(blend(normal,parentNormal,.72f*snow));
    // Exposed old snow collects wall dust and darker melt-out
    // material. Attenuate under recent high-elevation accumulation.
    float old=ramp(a.g.firnLine+60,a.g.firnLine-375,f.sample(f.z,px,py));
    float load=.67f*variation(100*u,100*v,28,5452)+.33f*variation(100*v,100*u,8,9394);
    float dirt=old*sat(.19f+.62f*load);
    if(own)dirt=sat(fmaxf(dirt,.16f+.38f*load)+.30f*ramp(1.f,.35f,snow)); // August snow: dust, and dirtier where it thins out
    albedo=blend(albedo,blend(rgb(.74f,.79f,.84f),rgb(.268f,.259f,.251f),dirt),snow);
    V reach=albedo;
    if(wt<1)reach=corridor(a.g,u,v,pixel,albedo);
    if(wt>0)reach=blend(reach,corridor(b.flank.g,mid.x,mid.y,pixel,albedo),wt);
    // A snow-covered drainage path does not expose a summer channel.
    albedo=blend(reach,albedo,ramp(.1f,.72f,snow));
    if(bilinear(a.g.ice,u,v)>0){
        float bed;
        float hIce=b.iceAt(t,mid,b.outside(mid),bed);
        if(hIce>0){
            // Shift the same regional snow line with local retained
            // SWE and the extra direct beam intercepted by the face.
            float exposure=(dot3(parentNormal,solar(-3.65f))*sun-.36f);
            float drift=opticalMargin(a.m.margin,u,v);
            if(wt>0)drift=mixf(drift,opticalMargin(b.flank.m.margin,mid.x,mid.y),wt);
            float line=bed+hIce-a.g.firnLine+135*(drift-.018f)-92*exposure;
            float melt=.66f*variation(100*u,100*v,79,7301)+.34f*variation(100*v,100*u,21,42272);
            float high=ramp(-5,7,line+86*(melt-.55f));
            float clean=ramp(6,52,hIce)*ramp(-760,-266,line);
            // At a terminus the opposite side of the light footprint
            // can be dry. Differentiate the unclipped roof on ice.
            float r=fminf(.30f,.02f+.005f*pixel);
            auto top=a.g.iceTop;
            float dx=smoothField(top,u-r,v)-smoothField(top,u+r,v);
            float dy=smoothField(top,u,v-r)-smoothField(top,u,v+r);
            V face=norm(rgb(dx,dy,200*r));
            V n=norm(blend(face,localNormal,.25f*ramp(2,30,hIce)));
            V surface=glacier(a.g,u,v,high,clean,n);
            return light(surface,n,sun,sky,horizon);
        }
        // Exposed ablation-zone moraines. A drift against a wall
        // can survive, but the basal sediment breaks its continuity.
        float bank=ramp(0,8,bilinear(a.g.ice,u,v))*ramp(-90,-410,bed-a.g.firnLine);
        float clast=variation(100*u,100*v,11,57781);
        V deposit=blend(rgb(.048f,.045f,.041f),rgb(.105f,.103f,.101f),clast);
        albedo=blend(albedo,deposit,bank*.62f);
    }
    // A lake fills its bed to the spill. Neither the rock normal
    // nor a dry-land canopy projects through deep open water.
    float pool=smoothField(a.g.lake,u,v);
    if(wt>0)pool=mixf(pool,smoothField(b.flank.g.lake,mid.x,mid.y),wt);
    float open=own?ramp(1.2f,3.5f,pool):ramp(.12f,1.9f,pool); // shallow hollows are silted up, not open water
    normal=norm(blend(normal,rgb(0,0,1),open));
    albedo=blend(albedo,blend(rgb(.063f,.105f,.108f),rgb(.022f,.051f,.058f),ramp(.15f,8,pool)),open);
    return light(albedo,normal,sun,sky,horizon);
}
