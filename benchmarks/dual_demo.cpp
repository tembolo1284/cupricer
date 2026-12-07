#include "qmc/dual.hpp"
#include "qmc/tree.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/detail/host_clock.hpp"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
std::uint64_t number(std::string_view s) {
    std::uint64_t n{};const auto [end,e]=std::from_chars(s.data(),s.data()+s.size(),n);
    if (e!=std::errc{}||end!=s.data()+s.size()) throw std::invalid_argument("invalid integer");
    return n;
}
}
int main(int argc,char** argv) {
    try {
        if (argc==2&&std::string_view(argv[1])=="--help") {
            std::cout<<"Usage: dual_demo [OUTER] [INNER] [WORKERS] [REPLICATES] [cpu|gpu|both] [SEED_BASE]\n"
                     <<"Defaults: 8192 64 4 3; backend both in CUDA builds, cpu otherwise; seed 100000.\n";
            return 0;
        }
        if (argc>7) throw std::invalid_argument("too many arguments");
        qmc::DualConfig c;
        const auto outer=argc>1?number(argv[1]):8192,inner=argc>2?number(argv[2]):64;
        const auto workers=argc>3?number(argv[3]):4,reps=argc>4?number(argv[4]):3;
#ifdef QMC_WITH_CUDA
        const std::string backend=argc>5?argv[5]:"both";
#else
        const std::string backend=argc>5?argv[5]:"cpu";
#endif
        const auto seed=argc>6?number(argv[6]):100000;
        if (outer<2||outer>(1u<<24)||inner<2||inner>65536||inner%2||workers>1024||
            reps<1||reps>20||seed>std::numeric_limits<std::uint64_t>::max()-2*reps ||
            (backend!="cpu"&&backend!="gpu"&&backend!="both"))
            throw std::invalid_argument("invalid bounds budget, backend or seed range");
#ifndef QMC_WITH_CUDA
        if (backend!="cpu") throw std::invalid_argument("GPU backend unavailable in CPU-only build");
#endif
        c.outer_paths=static_cast<std::size_t>(outer);c.inner_paths=static_cast<unsigned>(inner);
        c.workers=static_cast<unsigned>(workers);c.outer_seed=seed+1;c.inner_seed=seed+2;
        qmc::BermudanContract contract;contract.steps=64;contract.exercise_steps={0,8,16,24,32,40,48,56};
        qmc::BermudanTrainingConfig training;training.seed=seed;training.n_paths=32768;
        const auto fit=qmc::train_bermudan(contract,training);
        if (!fit.ok) throw std::runtime_error(std::string(qmc::bermudan_error_message(fit.error)));
        qmc::TreeConfig t;t.exercise=qmc::ExerciseStyle::Bermudan;
        double reference=0,coarse=0;
        for (unsigned steps:{1024u,2048u}) {
            t.steps=steps;t.exercise_steps.clear();
            for (auto i:contract.exercise_steps)t.exercise_steps.push_back(i*(steps/contract.steps));
            const auto tree=qmc::price_binomial(contract.option,t);
            if (!tree.ok) throw std::runtime_error("tree reference failed");
            if (steps==1024)coarse=tree.price;else reference=tree.price;
        }
        std::cerr<<std::setprecision(17)<<"method=one_step_nested_surrogate_v1\n"
            <<"lower_control=stopped_martingale\nterminal_conditional=analytic_black_scholes\n"
            <<"confidence=joint95_bonferroni_clt_conditional\n"
            <<"training_paths="<<training.n_paths<<" training_seed="<<seed<<" degree="<<training.degree
            <<"\nexercise_intervals=8 contract_grid=64\n"
            <<"tree_1024="<<coarse<<" tree_2048="<<reference<<" refinement_delta="<<reference-coarse
            <<"\nhost_clock="<<qmc::detail::HostClock::source()<<'\n';
        std::cout<<std::setprecision(17)
            <<"backend,replicate,outer_paths,inner_paths,spot,strike,rate,vol,maturity,option_type,exercise_schedule,exercise_intervals,contract_grid,training_paths,degree,training_seed,outer_seed,inner_seed,observations,"
            <<"raw_policy,raw_se,lower,lower_se,upper,upper_se,gap,gap_se,confidence_lower,confidence_upper,"
            <<"terminal_martingale,martingale_se,tree_bermudan,tree_coarse,tree_refinement_delta,lower_minus_tree,upper_minus_tree,blocks,kernel_ms,total_ms,host_clock\n";
        auto report=[&](const char* name,std::uint64_t replicate,const qmc::DualResult& r) {
            if (!r.ok) throw std::runtime_error(std::string(qmc::dual_error_message(r.error)));
            std::cout<<name<<','<<replicate<<','<<outer<<','<<inner<<','
                <<contract.option.spot<<','<<contract.option.strike<<','<<contract.option.rate<<','
                <<contract.option.vol<<','<<contract.option.maturity<<','<<static_cast<int>(contract.option.type)<<','
                <<"0;8;16;24;32;40;48;56;64"<<','<<8<<','<<contract.steps<<','<<training.n_paths<<','<<training.degree<<','<<seed<<','
                <<c.outer_seed<<','<<c.inner_seed<<','<<r.observations<<','
                <<r.raw_policy.value<<','<<r.raw_policy.std_error<<','
                <<r.lower.value<<','<<r.lower.std_error<<','<<r.upper.value<<','<<r.upper.std_error<<','
                <<r.gap.value<<','<<r.gap.std_error<<','<<r.confidence_lower<<','<<r.confidence_upper<<','
                <<r.terminal_martingale.value<<','<<r.terminal_martingale.std_error<<','<<reference<<','
                <<coarse<<','<<reference-coarse<<','
                <<r.lower.value-reference<<','<<r.upper.value-reference<<','<<r.blocks<<','
                <<r.kernel_ms<<','<<r.total_ms<<','<<qmc::detail::HostClock::source()<<'\n';
        };
#ifdef QMC_WITH_CUDA
        std::unique_ptr<qmc::DualWorkspace> gpu;
        if (backend!="cpu") {
            gpu=std::make_unique<qmc::DualWorkspace>();const auto warm=gpu->price(fit.policy,c);
            if (!warm.ok) throw std::runtime_error(std::string(qmc::dual_error_message(warm.error)));
        }
#endif
        for (std::uint64_t repeat=0;repeat<reps;++repeat) {
            c.outer_seed=seed+1+2*repeat;c.inner_seed=seed+2+2*repeat;
            if (backend!="gpu") {
                const auto requested=c.workers;c.workers=1;
                report("cpu-serial",repeat,qmc::bermudan_bounds_cpu(fit.policy,c));c.workers=requested;
                report("cpu-parallel",repeat,qmc::bermudan_bounds_cpu(fit.policy,c));
            }
#ifdef QMC_WITH_CUDA
            if (gpu)report("gpu-reused",repeat,gpu->price(fit.policy,c));
#endif
        }
        return 0;
    } catch (const std::exception& e) { std::cerr<<"Error: "<<e.what()<<'\n';return 1; }
}
