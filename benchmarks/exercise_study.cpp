#include "qmc/detail/host_clock.hpp"
#include "qmc/detail/exercise_study.hpp"

#ifdef QMC_WITH_CUDA
#include <cuda_runtime.h>
#endif

#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>

namespace {
using namespace qmc;
namespace fs=std::filesystem;

struct Scenario { std::string_view name; OptionSpec option; };
const std::vector<Scenario> scenarios{
    {"atm-put",{100,100,.05,.2,1,OptionType::Put}},
    {"itm-put",{80,100,.05,.2,1,OptionType::Put}},
    {"otm-put",{120,100,.05,.2,1,OptionType::Put}},
    {"low-vol-put",{100,100,.05,.03,1,OptionType::Put}},
    {"negative-rate-put",{100,100,-.03,.2,1,OptionType::Put}},
    {"negative-rate-call",{110,100,-.03,.2,1,OptionType::Call}},
    {"positive-rate-call",{100,100,.05,.2,1,OptionType::Call}}
};

void help() {
    std::cout<<"Usage: exercise_study [quick|full] [cpu|gpu|both] [CASE|all] [WORKERS] [SEED_BASE] [NEW_DIRECTORY]\n"
        <<"Defaults: quick cpu atm-put 0 100000; output gets a unique directory.\n"
        <<"Workers: 0 selects hardware concurrency, otherwise 1..1024.\n"
        <<"Cases: atm-put, itm-put, otm-put, low-vol-put, negative-rate-put,\n"
        <<"       negative-rate-call, positive-rate-call.\n"
        <<"Writes policies.csv, summary.csv, trees.csv and run.txt.\n"
        <<"Full/all is a substantial experiment. No PDE is implemented.\n";
}

std::uint64_t parse_seed(std::string_view s) {
    std::uint64_t value{};
    const auto [end,error]=std::from_chars(s.data(),s.data()+s.size(),value);
    if (error!=std::errc{} || end!=s.data()+s.size())
        throw std::invalid_argument("seed base must be a uint64 integer");
    return value;
}

unsigned parse_workers(std::string_view s) {
    unsigned value{};
    const auto [end,error]=std::from_chars(s.data(),s.data()+s.size(),value);
    if (error!=std::errc{} || end!=s.data()+s.size() || value>1024)
        throw std::invalid_argument("workers must be an integer in [0,1024]");
    return value;
}

std::ofstream output_file(const fs::path& path) {
    std::ofstream out;
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.open(path);
    out.imbue(std::locale::classic());
    out<<std::setprecision(17);
    return out;
}

double tree_price(const OptionSpec& option, const TreeConfig& config) {
    const auto r=price_binomial(option,config);
    if (!r.ok) throw std::runtime_error(std::string(tree_error_message(r.error)));
    return r.price;
}

#ifdef QMC_WITH_CUDA
void cuda_check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
#endif

struct Reference { unsigned steps{}; double bermudan{}; };

std::map<unsigned,Reference> references(const Scenario& scenario,
    const detail::StudyProfile& p, std::ofstream& out) {
    std::map<unsigned,std::pair<double,double>> bounds;
    for (unsigned steps:p.tree_steps) {
        bounds[steps]={tree_price(scenario.option,{steps,ExerciseStyle::European,{}}),
                      tree_price(scenario.option,{steps,ExerciseStyle::American,{}})};
    }
    auto intervals=p.intervals;
    intervals.push_back(8);
    std::sort(intervals.begin(),intervals.end());
    intervals.erase(std::unique(intervals.begin(),intervals.end()),intervals.end());
    std::map<unsigned,Reference> result;
    for (unsigned count:intervals) {
        const auto contract=detail::study_contract(scenario.option,count);
        bool has_previous=false;
        double previous=0;
        for (unsigned steps:p.tree_steps) {
            const double value=tree_price(scenario.option,detail::aligned_study_tree(contract,steps));
            out<<scenario.name<<','<<count<<','<<steps<<','<<bounds.at(steps).first<<','
               <<value<<','<<bounds.at(steps).second<<',';
            if (has_previous) out<<value-previous;
            out<<'\n';
            previous=value;
            has_previous=true;
            result[count]={steps,value};
        }
    }
    return result;
}

void experiment(const Scenario& scenario, std::string_view study,
    std::size_t training_paths, unsigned degree, unsigned intervals,
    std::uint64_t base_seed, const detail::StudyProfile& profile, unsigned workers,
    bool cpu, BermudanWorkspace* gpu, Reference reference,
    std::ofstream& policies, std::ofstream& summaries) {
    std::vector<BermudanResult> cpu_values,gpu_values;
    detail::Moments training_times;
    const auto contract=detail::study_contract(scenario.option,intervals);
    for (unsigned rep=0; rep<profile.replicates; ++rep) {
        BermudanTrainingConfig t;
        t.n_paths=training_paths; t.degree=degree; t.seed=base_seed+2*rep;
        const auto trained=train_bermudan(contract,t);
        if (!trained.ok) throw std::runtime_error(std::string(bermudan_error_message(trained.error)));
        training_times.add(trained.total_ms);
        std::size_t disabled=0;
        for (const auto& rule:trained.policy.rules) if (!rule.enabled) ++disabled;
        BermudanValuationConfig v;
        v.n_paths=profile.valuation_paths; v.seed=t.seed+1; v.workers=workers;
        auto record=[&](std::string_view backend, const BermudanResult& r) {
            if (!r.ok) throw std::runtime_error(std::string(bermudan_error_message(r.error)));
            if (!std::isfinite(r.kernel_ms) || r.kernel_ms<0 ||
                !std::isfinite(r.total_ms) || r.total_ms<0)
                throw std::runtime_error("invalid study timing");
            policies<<scenario.name<<','<<study<<','<<backend<<','<<rep<<','
                <<training_paths<<','<<v.n_paths<<','<<t.seed<<','<<v.seed<<','
                <<degree<<','<<intervals<<','<<r.n_observations<<','<<r.price<<','
                <<r.std_error<<','<<reference.steps<<','<<reference.bermudan<<','
                <<r.price-reference.bermudan<<','<<disabled<<','<<trained.degree_reductions<<','
                <<trained.training_value<<','<<trained.total_ms<<','<<r.kernel_ms<<','<<r.total_ms<<'\n';
        };
        if (cpu) {
            cpu_values.push_back(price_bermudan_cpu(trained.policy,v));
            record("cpu",cpu_values.back());
        }
#ifdef QMC_WITH_CUDA
        if (gpu) {
            gpu_values.push_back(gpu->price(trained.policy,v));
            record("gpu",gpu_values.back());
        }
#else
        (void)gpu;
#endif
    }
    auto summarize=[&](std::string_view backend, const std::vector<BermudanResult>& values) {
        if (values.empty()) return;
        const auto s=detail::summarize_study(values);
        detail::Moments kernel,total;
        for (const auto& r:values) { kernel.add(r.kernel_ms); total.add(r.total_ms); }
        summaries<<scenario.name<<','<<study<<','<<backend<<','<<training_paths<<','
            <<profile.valuation_paths<<','<<degree<<','<<intervals<<','<<values.size()<<','
            <<s.mean_price<<','<<s.between_run_sd<<','<<s.mean_price_se<<','
            <<s.rms_conditional_se<<','<<s.noise_adjusted_policy_sd<<','<<reference.bermudan<<','
            <<s.mean_price-reference.bermudan<<','<<training_times.mean<<','<<kernel.mean<<','<<total.mean<<'\n';
    };
    summarize("cpu",cpu_values);
    summarize("gpu",gpu_values);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--help") { help(); return 0; }
        if (argc>7) throw std::invalid_argument("too many arguments; use --help");
        const std::string profile_name=argc>1 ? argv[1] : "quick";
        const auto profile=detail::study_profile(profile_name);
        const std::string backend=argc>2 ? argv[2] : "cpu";
        const std::string selected=argc>3 ? argv[3] : "atm-put";
        const unsigned workers=argc>4 ? parse_workers(argv[4]) : 0;
        const std::uint64_t seed_base=argc>5 ? parse_seed(argv[5]) : 100000;
        const std::uint64_t max_offset=100000ULL*(scenarios.size()-1)+2*profile.replicates-1;
        if (seed_base>std::numeric_limits<std::uint64_t>::max()-max_offset)
            throw std::invalid_argument("seed base would overflow the study stream allocation");
        if (backend!="cpu" && backend!="gpu" && backend!="both")
            throw std::invalid_argument("backend must be cpu, gpu or both");
        if (selected!="all" && std::none_of(scenarios.begin(),scenarios.end(),
                [&](const auto& s) { return s.name==selected; }))
            throw std::invalid_argument("unknown case; use --help");
#ifndef QMC_WITH_CUDA
        if (backend!="cpu") throw std::invalid_argument("this build has no CUDA backend");
#endif
        BermudanWorkspace* gpu=nullptr;
#ifdef QMC_WITH_CUDA
        std::unique_ptr<BermudanWorkspace> gpu_owner;
#endif
        std::string gpu_description="unused";
#ifdef QMC_WITH_CUDA
        if (backend!="cpu") {
            cuda_check(cudaSetDevice(0));
            cudaDeviceProp properties{};
            cuda_check(cudaGetDeviceProperties(&properties,0));
            int runtime=0,driver=0;
            cuda_check(cudaRuntimeGetVersion(&runtime));
            cuda_check(cudaDriverGetVersion(&driver));
            gpu_description=std::string(properties.name)+", runtime="+std::to_string(runtime)
                +", driver="+std::to_string(driver);
            gpu_owner=std::make_unique<BermudanWorkspace>();
            gpu=gpu_owner.get();
        }
#endif
        const auto id=std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const fs::path directory=argc>6 ? fs::path(argv[6]) : fs::path("exercise-study-"+std::to_string(id));
        if (!fs::create_directories(directory))
            throw std::invalid_argument("output directory already exists; choose a new directory");
        auto policies=output_file(directory/"policies.csv");
        auto summaries=output_file(directory/"summary.csv");
        auto trees=output_file(directory/"trees.csv");
        auto meta=output_file(directory/"run.txt");
        meta<<"study_version=1\nprofile="<<profile_name<<"\nbackend="<<backend
            <<"\ncase="<<selected<<"\nrequested_workers="<<workers
            <<"\nhardware_concurrency="<<std::thread::hardware_concurrency()
            <<"\nseed_base="<<seed_base<<"\nreplicates="<<profile.replicates<<"\nvaluation_paths="<<profile.valuation_paths
            <<"\nantithetic=1\ncontract_grid=64\ngpu="<<gpu_description<<'\n';
        meta<<"host_clock="<<qmc::detail::HostClock::source()<<'\n';
#ifdef __VERSION__
        meta<<"compiler="<<__VERSION__<<'\n';
#endif
        policies<<"case,study,backend,replicate,training_paths,valuation_paths,training_seed,valuation_seed,degree,exercise_intervals,n_observations,price,conditional_se,tree_steps,tree_bermudan,policy_minus_tree,disabled_rules,degree_reductions,training_value,training_ms,kernel_ms,total_ms\n";
        summaries<<"case,study,backend,training_paths,valuation_paths,degree,exercise_intervals,replicates,mean_price,between_run_sd,mean_price_se,rms_conditional_se,noise_adjusted_policy_sd,tree_bermudan,mean_minus_tree,mean_training_ms,mean_kernel_ms,mean_total_ms\n";
        trees<<"case,exercise_intervals,tree_steps,european,bermudan,american,bermudan_refinement_delta\n";
        for (std::size_t i=0; i<scenarios.size(); ++i) {
            const auto& s=scenarios[i];
            if (selected!="all" && selected!=s.name) continue;
            std::cerr<<"Studying "<<s.name<<" ("<<profile_name<<", "<<backend<<")\n";
            const auto& o=s.option;
            meta<<"scenario."<<s.name<<'='<<o.spot<<','<<o.strike<<','<<o.rate<<','<<o.vol<<','
                <<o.maturity<<','<<(o.type==OptionType::Put ? "put" : "call")<<'\n';
            const auto refs=references(s,profile,trees);
            const std::uint64_t seed=seed_base+100000ULL*i;
            auto run=[&](std::string_view label,std::size_t n,unsigned degree,unsigned dates) {
                experiment(s,label,n,degree,dates,seed,profile,workers,backend!="gpu",
                    gpu,refs.at(dates),policies,summaries);
            };
            for (auto n:profile.training_sizes) run("training",n,2,8);
            for (auto degree:profile.degrees) run("basis",profile.baseline_training,degree,8);
            for (auto dates:profile.intervals) run("exercise",profile.baseline_training,2,dates);
            run("seeds",profile.baseline_training,2,8);
        }
        policies.close(); summaries.close(); trees.close();
        meta<<"status=complete\n";
        meta.close();
        std::cout<<"Results: "<<fs::absolute(directory).string()<<'\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<'\n';
        return 1;
    }
}
