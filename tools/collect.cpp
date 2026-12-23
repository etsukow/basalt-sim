// CUPTI 13.3 activity collector for a single private, synthetic GPU test process.
// No memory contents, paths, prompts, launch arguments or pointers are logged.
#include <cupti.h>
#include <sys/prctl.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <map>
#include <array>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <unistd.h>

namespace {
struct Series {
    size_t n=0;
    uint64_t sum=0;
    std::vector<uint64_t> times;
    void add(uint64_t t) {
        ++n; sum+=t;
        if(n<=512)times.push_back(t);
        else {
            // Deterministic reservoir. Keep the original total for exposure.
            uint64_t v=n+0x9e3779b97f4a7c15ull;
            v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
            v=(v^(v>>27))*0x94d049bb133111ebull;
            size_t j=(v^(v>>31))%n;
            if(j<512)times[j]=t;
        }
    }
};
using Key=std::pair<std::string,std::array<long long,14>>;
struct Capture {
    std::mutex lock;
    std::map<Key,Series> rows;
    std::map<unsigned,std::string> cards;
    uint64_t dropped=0,invalid=0;
    std::string path;
    bool closed=false;
};
Capture* state;
void CUPTIAPI allocate(uint8_t** buffer,size_t* size,size_t* records) {
    *records=0; *size=4*1024*1024;
    *buffer=(uint8_t*)std::malloc(*size);
    if(!*buffer)std::_Exit(71);
}
void CUPTIAPI complete(CUcontext context,uint32_t stream,uint8_t* data,size_t,size_t used) {
    size_t dropped=0;
    auto err=cuptiActivityGetNumDroppedRecords(context,stream,&dropped);
    std::lock_guard<std::mutex> g(state->lock);
    if(err!=CUPTI_SUCCESS)++state->invalid;
    state->dropped+=dropped;
    CUpti_Activity* rec=nullptr;
    while(used) {
        auto status=cuptiActivityGetNextRecord(data,used,&rec);
        if(status==CUPTI_ERROR_MAX_LIMIT_REACHED)break;
        if(status!=CUPTI_SUCCESS){++state->invalid;break;}
        if(rec->kind==CUPTI_ACTIVITY_KIND_DEVICE){
            auto* d=(CUpti_ActivityDevice6*)rec;
            if(d->name)state->cards[d->id]=d->name;
        }
        if(rec->kind!=CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && rec->kind!=CUPTI_ACTIVITY_KIND_KERNEL)continue;
        auto* k=(CUpti_ActivityKernel12*)rec;
        if(!k->name || !k->start || k->end<=k->start || state->rows.size()>100000){
            ++state->invalid;continue;
        }
        Key key={k->name,{k->deviceId,k->gridX,k->gridY,k->gridZ,k->blockX,k->blockY,k->blockZ,
            k->registersPerThread,k->staticSharedMemory,k->dynamicSharedMemory,
            k->clusterX,k->clusterY,k->clusterZ,k->graphId!=0}};
        state->rows[key].add(k->end-k->start);
    }
    std::free(data);
}
void finish() {
    auto err=cuptiActivityFlushAll(0);
    std::lock_guard<std::mutex> g(state->lock);
    if(state->closed)return;
    state->closed=true;
    FILE* fp=std::fopen(state->path.c_str(),"wx");
    if(!fp){std::perror("capture");return;}
    std::fprintf(fp,"V1\t%d\t%llu\t%llu\n",int(err),(unsigned long long)state->dropped,(unsigned long long)state->invalid);
    for(auto& d:state->cards)std::fprintf(fp,"D\t%u\t%s\n",d.first,d.second.c_str());
    for(const auto& [key,v]:state->rows){
        std::fprintf(fp,"K\t%s",key.first.c_str());
        for(auto x:key.second)std::fprintf(fp,"\t%lld",x);
        std::fprintf(fp,"\t%zu\t%llu",v.n,(unsigned long long)v.sum);
        for(auto x:v.times)std::fprintf(fp,"\t%llu",(unsigned long long)x);
        std::fputc('\n',fp);
    }
    std::fprintf(fp,"END\t%zu\n",state->rows.size());
    std::fclose(fp);
}
}
extern "C" int InitializeInjection() {
    if(state)return 1;
    const char* path=std::getenv("BS07_OUT");
    if(!path || !*path || prctl(PR_SET_DUMPABLE,0,0,0,0))return 0;
    state=new Capture;
    state->path=path;
    auto enable=[]() {
        return cuptiActivityRegisterCallbacks(allocate,complete)==CUPTI_SUCCESS &&
               cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DEVICE)==CUPTI_SUCCESS &&
               cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)==CUPTI_SUCCESS;
    };
    if(std::getenv("BS07_SNAPSHOT")){
        // No profiler allocations while the application is sizing its working set.
        std::thread([enable](){
            const auto start=state->path+".start";
            while(access(start.c_str(),F_OK))usleep(100000);
            if(!enable())return;
            std::rename(start.c_str(),(state->path+".active").c_str());
            const auto trigger=state->path+".go";
            while(access(trigger.c_str(),F_OK))usleep(100000);
            finish();
            std::rename(trigger.c_str(),(state->path+".done").c_str());
        }).detach();
    }else{
        if(!enable())return 0;
        std::atexit(finish);
    }
    return 1;
}
