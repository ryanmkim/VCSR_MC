#include "cuda_check.hpp"
#include "vcsr_formats.hpp"
#include "vcsr_mc_fp64.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template<class T> struct DeviceArray {
    T* ptr = nullptr;
    explicit DeviceArray(size_t count) {
        if (count) CUDA_CHECK(hipMalloc(&ptr, count * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
        if (ptr) CUDA_CHECK(hipMemcpy(ptr,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    ~DeviceArray() { if (ptr) hipFree(ptr); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

int positive(const std::string& arg) {
    int n = 0;
    auto r = std::from_chars(arg.data(), arg.data()+arg.size(), n);
    if (r.ec != std::errc{} || r.ptr != arg.data()+arg.size() || n < 1)
        throw std::invalid_argument("Expected positive integer: " + arg);
    return n;
}

int run(int argc, char** argv) {
    int width=128, sw=16, tile=128, repeat=10;
    std::string path, mode="direct", check="cpu";
    for (int i=1; i<argc; ++i) {
        std::string opt=argv[i];
        if (opt=="--help") {
            std::puts("spmm_vcsr_fp64 --mtx FILE [--O 128] [--segw 16] [--tileK 128]"
                      " [--b-load direct|staged] [--check cpu|none] [--repeat 10]");
            return 0;
        }
        if (++i==argc) throw std::invalid_argument("Missing value for "+opt);
        std::string arg=argv[i];
        if (opt=="--mtx") path=arg;
        else if (opt=="--O") width=positive(arg);
        else if (opt=="--segw") sw=positive(arg);
        else if (opt=="--tileK") tile=positive(arg);
        else if (opt=="--repeat") repeat=positive(arg);
        else if (opt=="--b-load") mode=arg;
        else if (opt=="--check") check=arg;
        else throw std::invalid_argument("Unknown option: "+opt);
    }
    if (path.empty() || (mode!="direct" && mode!="staged") || (check!="cpu" && check!="none"))
        throw std::invalid_argument("Invalid FP64 benchmark arguments (see --help)");
    auto csr=coo_to_csr(read_matrix_market_coo<double>(path));
    auto v=csr_to_vcsr_mc_fp64(csr,sw);
    if (size_t(std::max(csr.M,csr.N)) > std::vector<double>().max_size()/width)
        throw std::length_error("Dense operand exceeds addressable size");
    std::vector<double> b(size_t(csr.N)*width);
    std::mt19937_64 rng(20261202);
    std::uniform_real_distribution<double> random(-1.,1.);
    for (double& x:b) x=random(rng);
    DeviceArray<int> begin(v.item_gbeg),end(v.item_gend),offset(v.group_ptr),
                     depth(v.group_depth),seg(v.group_seg_base),rows(v.group_rows);
    DeviceArray<uint8_t> col(v.lcol);
    DeviceArray<double> values(v.val), db(b), dc(size_t(csr.M)*width);
    VcsrFp64View view{begin.ptr,end.ptr,offset.ptr,depth.ptr,seg.ptr,rows.ptr,col.ptr,
                      values.ptr,csr.M,csr.N,int(v.item_gbeg.size()),sw};
    auto launch=[&] {
        CUDA_CHECK(launch_vcsr_mc_fp64(view,db.ptr,dc.ptr,width,tile,
            mode=="direct" ? VcsrFp64BLoad::direct : VcsrFp64BLoad::staged,nullptr));
    };
    hipEvent_t start,stop;
    CUDA_CHECK(hipEventCreate(&start)); CUDA_CHECK(hipEventCreate(&stop));
    for (int i=0;i<3;++i) launch();
    std::vector<float> times(repeat);
    for (float& ms:times) {
        CUDA_CHECK(hipEventRecord(start)); launch(); CUDA_CHECK(hipEventRecord(stop));
        CUDA_CHECK(hipEventSynchronize(stop));
        CUDA_CHECK(hipEventElapsedTime(&ms,start,stop));
    }
    CUDA_CHECK(hipEventDestroy(start)); CUDA_CHECK(hipEventDestroy(stop));
    std::sort(times.begin(),times.end());
    const double ms=0.5*(times[(times.size()-1)/2]+times[times.size()/2]);
    long double error2=0,ref2=0;
    if (check=="cpu") {
        std::vector<double> c(size_t(csr.M)*width);
        CUDA_CHECK(hipMemcpy(c.data(),dc.ptr,c.size()*sizeof(double),hipMemcpyDeviceToHost));
        std::vector<long double> row(width);
        for (int r=0;r<csr.M;++r) {
            std::fill(row.begin(),row.end(),0.L);
            for (int p=csr.row_ptr[r];p<csr.row_ptr[r+1];++p)
                for (int j=0;j<width;++j)
                    row[j]+=static_cast<long double>(csr.val[p])*b[size_t(csr.col[p])*width+j];
            for (int j=0;j<width;++j) {
                const long double delta=c[size_t(r)*width+j]-row[j];
                error2+=delta*delta; ref2+=row[j]*row[j];
            }
        }
    }
    const long double error=ref2>0 ? std::sqrt(error2/ref2) : std::sqrt(error2);
    const bool pass=std::isfinite(error) && error<=1e-10L;
    std::printf("b_load,S,T_K,O,groups,items,ms_median,validation,rel_l2\n"
                "%s,%d,%d,%d,%d,%d,%.8g,%s,%.5Le\n",mode.c_str(),sw,tile,width,v.stats.groups,
                v.stats.items,ms,check=="none" ? "unchecked" : pass ? "pass" : "FAIL",error);
    return pass ? 0 : 1;
}
} // namespace

int main(int argc,char** argv) {
    try { return run(argc,argv); }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}

