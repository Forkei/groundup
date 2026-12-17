// Sample the device functions directly, including a near-critical slope.
__global__ void probeLaws(double* out){
    constexpr double grades[]={0,.35,.69,.6999};
    for(int k=0;k<4;k++){
        out[2*k]=roering(grades[k],.009,.70);
        out[2*k+1]=production(grades[k]);
    }
    out[8]=physical::stream(90000,.32,6.7e-6);
    out[9]=physical::melt(4*5,.0036f);
    out[10]=physical::sliding(2,1);
    out[11]=physical::deformation(2,1,100);
    out[12]=physical::aging(5);
}
void laws(){
    auto p=device<double>(13);
    probeLaws<<<1,1>>>(p);
    auto values=copyBack(p,13);
    ofstream f(dir+"laws.txt");
    f.precision(16);
    const char* names[]={"flux0","production0","flux1","production1","flux2","production2","flux3","production3",
                         "stream","degree","slide","deform","albedo"};
    for(int i=0;i<13;i++)f<<names[i]<<" "<<values[i]<<"\n";
    if(!f)throw runtime_error("law probes");
}
