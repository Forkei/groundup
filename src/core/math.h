#pragma once
#include "types.h"

namespace ws::math {
constexpr double pi=3.14159265358979323846;

// Card 06. Positive finite bases in the wind formulas. Binary range
// reduction leaves |y| <= 1/3 in the odd series for ln((1+y)/(1-y)).
constexpr double ln2=.69314718055994530942;
WS_HD inline double natural(double x) {
    if (!(x>0) || x>1.e300) return NAN;
    int scale=0;
    while (x>=2) { x*=.5; ++scale; }
    while (x<1) { x*=2; --scale; }
    double y=(x-1)/(x+1),sum=0;
    for (int j=35;j>0;j-=2) sum=1./j+y*y*sum;
    return scale*ln2+2*y*sum;
}
// Bounded wind exponents. Evaluate the exponential on half a binary octave.
WS_HD inline double exponential(double x) {
    int k=int(x/ln2+(x<0?-.5:.5));
    double t=x-k*ln2,v=1;
    for (int j=16;j>0;--j) v=1+t*v/j;
    for (;k>0;--k) v*=2;
    for (;k<0;++k) v*=.5;
    return v;
}
WS_HD inline double realPower(double base,double exponent) {
    return exponential(exponent*natural(base));
}

// Nearest quadrant then Taylor series on [-pi/4,pi/4]. Input in turns,
// bounded by the number of metamers, well inside the integer range.
WS_HD inline Vec radial(float turns) {
    int quadrant=int(4*turns+(turns<0 ? -.5f : .5f));
    float x=(4*turns-float(quadrant))*float(pi/2);
    float z=-x*x;
    float s=x*(1+z*(1.f/6+z*(1.f/120+z*(1.f/5040+z/362880))));
    float c=1+z*(.5f+z*(1.f/24+z*(1.f/720+z*(1.f/40320+z/3628800))));
    switch (u32(quadrant)&3) {
        case 0: return {c,s,0};
        case 1: return {-s,c,0};
        case 2: return {-c,-s,0};
        default: return {s,-c,0};
    }
}
// Azimuth in [0,1] turns. Reduce atan to |z| <= tan(pi/8).
WS_HD inline float azimuth(float y,float x) {
    float a=x<0?-x:x, b=y<0?-y:y;
    if (a+b==0) return 0;
    float z=a>b?b/a:a/b;
    bool fold=z>.41421356f;
    if (fold) z=(z-1)/(z+1);
    float t=-z*z;
    float angle=z*(1+t*(1.f/3+t*(1.f/5+t*(1.f/7+t*(1.f/9+t*(1.f/11+t/13))))));
    float f=(fold?.125f:0)+angle/float(2*pi);
    if (b>a) f=.25f-f;
    if (x<0) f=.5f-f;
    return y<0?1-f:f;
}
WS_HD inline double power(double x,u32 n) {
    double y=1;
    while (n) {
        if (n&1) y*=x;
        n>>=1;
        if (n) x*=x;
    }
    return y;
}
// Nonnegative finite inputs. Fixed iteration count, used for empirical
// rational exponents and the n=3 pipe check, outside the pixel loop.
WS_HD inline double root(double x,u32 n) {
    if (!x || x==1) return x;
    double lo=0, hi=x>1?x:1;
    for (int i=0;i<60;++i) {
        double m=(lo+hi)/2;
        if (power(m,n)<x) lo=m; else hi=m;
    }
    return (lo+hi)/2;
}
// sRGB exponent 5/12 via fourth root and Newton's cube root, .003..1.
WS_HD inline float gammaTransfer(float x) {
    float q=sqrtf(sqrtf(x));
    float y=1;
    for (int i=0;i<5;++i) y=(2*y+q/(y*y))/3;
    return q*y*y;
}
} // namespace ws::math
