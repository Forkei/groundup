#pragma once
#include "core/types.h"

namespace ws::larch::p {
// Single catalogue. Card numbers refer to cards/0*.md. Units for lengths
// and times in the simulation are m and y. Ikonen's pruning fit takes mm.
enum Origin { SOURCED, TUNED, OURS };
struct Row { const char *name,*value,*unit; Origin origin; const char *basis; };
#define PARAMS(P) \
 P(seedV,1.f,"v",OURS,"one vertical seed metamer, no site curve") \
 P(frameSwitch,.9f,"abs cosine",OURS,"switch reference axis for branch and cut frames") \
 P(noiseHalfRange,1.f,"noise",OURS,"uniform [-1,1) before scaling azimuth and insertion angle") \
 P(jitter,.10f,"turn step fraction",OURS,"4 I pine 10% azimuth term applied to golden-angle steps") \
 P(angle,58.4f,"degrees",OURS,"initial relative angle from 4 G final angle to vertical, largest per 0.5 m, Japanese larch") \
 P(angleSD,13.2f,"degrees",OURS,"4 G same final sample SD imposed on uniform initial angles") \
 P(grid,200u,"cells/side",SOURCED,"1 sec 6 example grid") \
 P(cell,.14f,"m",OURS,"fixed grid spacing, larger than most internodes") \
 P(depth,6,"layers",OURS,"filled square pyramid, 1 sec 6 range 4..8") \
 P(shadeUnits,65536.f,"units/Q",OURS,"integer shade per bud per voxel, remove all own node contributions") \
 P(a,.17f,"Q",OURS,"1 sec 4.1 bud shadow strength") \
 P(b,1.55f,"ratio",OURS,"1 sec 4.1 attenuation per layer") \
 P(C,2.60f,"Q",OURS,"open sky exposure at bud or internode tip") \
 P(alpha,2.f,"v/Q",SOURCED,"1 Fig 7 example only, scale depends on a,b,C and internode") \
 P(lambda,.52f,"fraction",SOURCED,"1 Fig 7 first BH example favouring main continuation") \
 P(divergence,.381966f,"turns",OURS,"golden angle along axis, uniform seed phase") \
 P(lightPull,.19f,"weight",OURS,"unit negative shade gradient in 1 sec 4.3") \
 P(lift,.045f,"weight",OURS,"upward tropism on each new branch flush") \
 P(leaderLift,7.f,"weight",OURS,"strong orthotropism of new leader") \
 P(internode,.037f,"m/v",TUNED,"A2 primary length vs 4 G chord, now shared with leader") \
 P(orderScale,.56f,"ratio/order",OURS,"shorter above first order") \
 P(lastOrder,3u,"order",OURS,"finite ramification") \
 P(stemAxillary,1.f,"probability",OURS,"one lateral on every non-final trunk metamer, none at shoot tip") \
 P(axillary,.23f,"probability",OURS,"lateral initiation on non-final branch metamers") \
 P(ground,0.f,"m",OURS,"truncate at soil and stop terminal extension") \
 P(shedQ,.095f,"Q/internode",OURS,"1 sec 4.4 gives criterion only, sample all living ends before flush") \
 P(life,24u,"y",TUNED,"A2 primary lifetime vs 4 G crown ratio, independent of shade") \
 P(n,2u,"exponent",OURS,"area preserving choice in 1 sec 4.5") \
 P(areaPerLength,.0000106185831691335,"m2/m",TUNED,"A2 vs 4 G H/DBH, pi*(.0026/2)^2/(2.5*.20), 2 C pine VF and ML absorbed") \
 P(areaUnits,1.e12,"units/m2",OURS,"round each annual shoot credit to square micrometres at its tip") \
 P(ringMicrons,50u,"um",OURS,"round cumulative start radius, one sector, two u8 widths") \
 P(late,.28f,"width fraction",OURS,"constant late share, no age or weather response") \
 P(dbhHeight,1.3f,"m",OURS,"diameter by linear taper at breast height") \
 P(pruneScale,.2,"ratio",OURS,"fixed low stand limit C1 of 3 C eq 2, no stand data") \
 P(A2,40.,"y",SOURCED,"3 C Ikonen eq 3 Scots pine") \
 P(B2,1500.,"mm^2.7",SOURCED,"3 C Ikonen eq 3 Scots pine") \
 P(C2,1.,"y",SOURCED,"3 C Ikonen eq 3 Scots pine") \
 P(N2,-2.7,"exponent",SOURCED,"3 C Ikonen eq 3 Scots pine") \
 P(stubFactor,.006f,"m/sqrt(mm)",OURS,"parent start radius at pruning + factor * sqrt(branch diameter in mm), 3 C") \
 P(encaseAtDeath,true,"flag",OURS,"death year already encased, last flush still adds wood") \
 P(knotSpeed,.15f,"ratio",OURS,"3 Larsson Appendix A figure example, not fitted") \
 P(influence,2.f,"speed lengths",OURS,"local support beyond branch surface and vertical culling margin") \
 P(ks,2.f,"exponent",OURS,"3 Appendix A outside figure example, not fitted") \
 P(kb,4.f,"exponent",OURS,"3 Appendix A inside figure example, not fitted") \
 P(fillet,.24f,"time",OURS,"interpolate two smooth minima over this half width") \
 P(deadBlend,-.25f,"ratio",OURS,"inverted encased fillet inspired by 3 Fig 21") \
 P(fadeWidth,1.f,"speed lengths",OURS,"smooth death and pruning transitions") \
 P(warp,1.f,"speed lengths",OURS,"damp stem displacement near knots") \
 P(outline,.025f,"fraction",OURS,"3 Appendix A figure example, not fitted") \
 P(encasedLight,.40f,"factor",OURS,"darken encased wood") \
 P(earlyDark,.30f,"fraction",OURS,"quadratic earlywood darkness ramp endpoint") \
 P(lateDark,.68f,"fraction",OURS,"linear latewood darkness ramp start, ends at 1") \
 P(centerLight,.84f,"factor",OURS,"linear brightness rise to 1 at rim") \
 P(cutSpan,2.26f,"radii",OURS,"cut framing including margin") \
 P(cutLight,.17f,"slope",OURS,"diagonal cut lighting") \
 P(stemPale,(Vec{.94f,.646f,.338f}),"RGB",OURS,"stem light endpoint") \
 P(stemDark,(Vec{.32f,.107f,.037f}),"RGB",OURS,"stem dark endpoint") \
 P(knotPale,(Vec{.435f,.172f,.058f}),"RGB",OURS,"knot light endpoint") \
 P(knotDark,(Vec{.101f,.032f,.012f}),"RGB",OURS,"knot dark endpoint") \
 P(rimColor,(Vec{.016f,.007f,.004f}),"RGB",OURS,"encased outline") \
 P(backColor,(Vec{.021f,.034f,.038f}),"RGB",OURS,"cut background")
#define VALUE(name,value,unit,origin,basis) inline constexpr auto name=value;
PARAMS(VALUE)
#undef VALUE
#define ROW(name,value,unit,origin,basis) {#name,#value,unit,origin,basis},
constexpr Row table[]={ PARAMS(ROW) };
#undef ROW
#undef PARAMS

// Counts are catalogue rows, including rendering choices. Formula fixtures live in tests.
constexpr u32 count(Origin origin) {
    u32 total=0;
    for (auto r:table) total+=r.origin==origin;
    return total;
}
} // namespace ws::larch::p
