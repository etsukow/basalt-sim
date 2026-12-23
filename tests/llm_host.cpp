// Execute the same scalar bodies on CPU, emulating 1D launch indices only.
#include "../examples/llm.cu"
#include <vector>
#include <random>
#include <stdexcept>
#include <iostream>

template <class F> void launch(unsigned blocks, unsigned threads, F f) {
    blockDim.x=threads;
    gridDim.x=blocks;
    for (blockIdx.x=0;blockIdx.x<blocks;++blockIdx.x)
        for (threadIdx.x=0;threadIdx.x<threads;++threadIdx.x) f();
}

void near(float x, double expected) {
    if (!std::isfinite(x) || std::abs(x-expected)>2e-5*(1+std::abs(expected)))
        throw std::runtime_error("numerical mismatch");
}

int main() {
    std::mt19937 rng(812);
    auto make=[&](int n){
        std::vector<float> x(n);
        for(auto& v:x)v=(int(rng()%2049)-1024)/512.f;
        return x;
    };
    for(int n:{0,1,2,31,32,63,127,128,129,255,256,257,511,512,513,769,3072,4097}){
        auto x=make(2*n), y=make(n), c=make(n), s=make(n);
        if(n>=2){x[0]=-100.f;x[1]=100.f;}
        std::vector<float> a(2*n+1,333.f),b(a);
        for(int i=0;i<n;++i){c[i]=std::cos(y[i]);s[i]=std::sin(y[i]);}
        launch((n+127)/128,128,[&]{silu_product(x.data(),y.data(),a.data(),n);});
        launch((n+255)/256,128,[&]{silu_product_pair(x.data(),y.data(),b.data(),n);});
        if(a!=b || a[n]!=333.f)return 2;
        for(int i=0;i<n;++i)near(a[i],x[i]*double(y[i])/(1+std::exp(-double(x[i]))));
        launch((n+127)/128,128,[&]{rope_pairs(x.data(),c.data(),s.data(),a.data(),n);});
        for(int i=0;i<n;++i){
            near(a[2*i],double(x[2*i])*c[i]-double(x[2*i+1])*s[i]);
            near(a[2*i+1],double(x[2*i+1])*c[i]+double(x[2*i])*s[i]);
        }
        if(a.back()!=333.f)return 3;
        for(int k:{1,3,10,16}){
            int rows=3;
            auto e=make(n*k*rows), w=make(k*rows), inv=make(rows), skip=make(rows*n);
            std::vector<float> z(n*rows+1,333.f);
            launch(rows,256,[&]{moe_weighted_sum(e.data(),w.data(),z.data(),n,k);});
            for(int r=0;r<rows;++r)for(int col=0;col<n;++col){
                double sum=0;
                for(int j=0;j<k;++j)sum+=double(w[r*k+j])*e[(r*k+j)*n+col];
                near(z[r*n+col],sum);
            }
            launch(rows,256,[&]{rms_affine_skip(e.data(),inv.data(),y.data(),skip.data(),z.data(),n);});
            for(int i=0;i<n*rows;++i)near(z[i],double(e[i])*inv[i/n]*y[i%n]+skip[i]);
            if(z.back()!=333.f)return 4;
        }
    }
    std::cout<<"5 kernel bodies, 18 sizes, 4 expert counts OK\n";
}
