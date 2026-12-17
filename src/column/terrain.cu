#include "fields.cuh"
#include "relief.cuh"
#include "chutes.cuh"
#include "lawprobe.cuh"

void outwash(Grid);
void valley(Grid g,Work w){
    double t=stamp();
    if(g.dx<100)dissect(g,w);
    if(g.rules&Ice){
        outwash(g);
        route(g,w);
    }
    floodplain(g,g.dx==100?"b0":g.dx==2?"b1":g.dx==25?"upper":"flank",true);
    route(g,w);
    if(g.dx==100)finishSlopes(g,w);
    else relax(g,w,96,0);
    route(g,w);
    printf("shared %.0fm valley %.4f s (included)\n",g.dx,stamp()-t);
}
