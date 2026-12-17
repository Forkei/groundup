#pragma once
// Shared primitives, compared against WorldSim_lib/laws in lawcheck.py.
// Stream area in m². Power-law solver uses n=1 and divides by link length.
// Ice stresses normalized to 100 kPa, time in years.
namespace physical {
HD double stream(double area,double slope,double K){return K*sqrt(area)*slope;}
HD float melt(float degrees,float factor){return factor*fmaxf(0,degrees);}
HD float sliding(float stress,float warm){
    return 9*warm*(stress*stress*stress);
}
HD float deformation(float stress,float warm,float thickness){
    // Glen n=3, depth-average 2/(n+2), temperate A=7.575e-17 Pa^-3 yr^-1.
    return .0303f*(.22f+.78f*warm)*thickness*(stress*stress*stress);
}
HD float aging(float days){return .5f+.35f*expf(-.24f*days);}
}