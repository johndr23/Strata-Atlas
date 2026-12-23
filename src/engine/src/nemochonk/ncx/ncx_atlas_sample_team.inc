// At most four rows fall back together. The scheduler processes one of them
// itself and waits for three persistent CPU lanes only when they have work.
class AtlasSampleTeam {
    struct Job {
        AtlasRequest* request{};
        const float* logits{};
        int token{};
        bool done{};
    };
    std::array<Job,4> jobs{};
    std::array<std::thread,3> lanes{};
    std::mutex mutex;
    std::condition_variable queued, completed;
    bool stop = false;

    static int choose(const Job& job) {
        auto& r=*job.request;
        auto next=r.rng;
        const int token=ncx_sample_impl(AtlasLogitsView{job.logits,VOCAB},r.temp,r.top_p,r.min_p,r.top_k,next,true);
        r.rng=next;
        return token;
    }
    void lane(int i) {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            queued.wait(lock,[&] { return stop || jobs[i].request; });
            if (stop) return;
            auto job=jobs[i];
            lock.unlock();
            const int token=choose(job);
            lock.lock();
            jobs[i]={nullptr,nullptr,token,true};
            completed.notify_one();
        }
    }
public:
    explicit AtlasSampleTeam(bool parallel) {
        if (parallel)
            for(int i=1;i<4;++i) lanes[i-1]=std::thread([this,i]{lane(i);});
    }
    ~AtlasSampleTeam() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop=true;
        }
        queued.notify_all();
        for(auto& thread:lanes) if(thread.joinable()) thread.join();
    }
    void draw(const std::array<AtlasRequest*,4>& requests,const std::array<int,4>& selected,
              int count,const float* logits,int* tokens) {
        if (!lanes[0].joinable() || count<2) {
            for(int i=0;i<count;++i) {
                const int row=selected[i];
                tokens[row]=choose({requests[row],logits+(size_t)i*VOCAB});
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            for(int i=1;i<count;++i) jobs[i]={requests[selected[i]],logits+(size_t)i*VOCAB};
        }
        queued.notify_all();
        tokens[selected[0]]=choose({requests[selected[0]],logits});
        std::unique_lock<std::mutex> lock(mutex);
        for(int i=1;i<count;++i) {
            completed.wait(lock,[&]{return jobs[i].done;});
            tokens[selected[i]]=jobs[i].token;
        }
    }
};
