// Extra relief on exposed rock, for the view only: ledges, open joints and missing slabs at the
// scale of one to twelve metres. The net volume is zero and the saved land is not changed.
#pragma once
#include "../rock.h"

struct FaceCut {
    float amount = 0, weight = 0;
};
FaceCut cutFace(float x, float y, float h, float grade, float weak, float soil, float rubble,
                float prominence);
void breakFaces(vector<float> &z, const vector<uint> &ground, const vector<uint> &cover,
                const vector<uint> &water);
