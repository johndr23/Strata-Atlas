#include "ncx_vision.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <sys/prctl.h>
#include <signal.h>
#include <unistd.h>

// Private child of Control. Read only paths supplied by its image normalizer.
// Never send pixels to a network service or fall back to a different device.
int main(int argc, char **argv) {
    if (prctl(PR_SET_PDEATHSIG, SIGTERM) || getppid()==1 || argc!=2) return 2;
    int count=0;
    cudaDeviceProp dev{};
    if (cudaGetDeviceCount(&count)!=cudaSuccess || count!=1 ||
        cudaGetDeviceProperties(&dev,0)!=cudaSuccess || cudaSetDevice(0)!=cudaSuccess) return 3;
    std::string id="GPU-";
    for(int i=0;i<16;++i) {
        char hex[3];
        if (i==4||i==6||i==8||i==10) id+='-';
        std::snprintf(hex,sizeof(hex),"%02x",(unsigned char)dev.uuid.bytes[i]);
        id+=hex;
    }
    const char* configured=std::getenv("CUDA_VISIBLE_DEVICES");
    if (!configured || id!=configured) return 4;
    NcxVision vision;
    std::string err;
    if (!vision.load(argv[1],true,err) || !vision.on_gpu()) return 5;
    std::cout << "READY " << id << " " << vision.vram_bytes() << std::endl;
    for(std::string path;std::getline(std::cin,path);) {
        std::vector<float> chw;
        std::vector<uint16_t> emb;
        int h=0,w=0,gh=0,gw=0;
        if(!ncx_load_image_rgb(path,0,0,chw,&h,&w)) {
            std::cout << "INVALID" << std::endl;
            continue;
        }
        if(!vision.encode(chw.data(),h,w,emb,gh,gw,err) ||
           emb.size()!=size_t(gh)*gw*3072) return 6;
        std::cout << "OK " << gh << " " << gw << " " << vision.last_ms[3] << " " << vision.vram_bytes() << '\n';
        std::cout.write((char*)emb.data(),emb.size()*2).flush();
        if (!std::cout) return 7;
    }
}
