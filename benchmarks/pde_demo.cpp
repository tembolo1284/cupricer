#include "qmc/pde.hpp"
#include "qmc/tree.hpp"
#include "qmc/black_scholes.hpp"
#include "qmc/bermudan.hpp"
#include "qmc/detail/host_clock.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

unsigned number(std::string_view s) {
    unsigned n{};
    const auto [end,error]=std::from_chars(
        s.data(),s.data()+s.size(),n);

    if (error!=std::errc{}||end!=s.data()+s.size())
        throw std::invalid_argument("invalid integer");

    return n;
}

} // namespace

int main(int argc,char** argv) {
    try {
        if (argc==2 &&
            std::string_view(argv[1])=="--help")
        {
            std::cout
                <<"Usage: pde_demo [SPACE_INTERVALS] "
                <<"[TIME_STEPS] [BATCH]\n"
                <<"Defaults: 256 512 16\n";
            return 0;
        }

        if (argc>4)
            throw std::invalid_argument("too many arguments");

        qmc::PdeConfig c;
        c.space_steps=argc>1?number(argv[1]):256;
        c.time_steps=argc>2?number(argv[2]):512;
        const unsigned batch=argc>3?number(argv[3]):16;

        if (!batch||batch>4096)
            throw std::invalid_argument(
                "batch must be 1..4096");

        std::vector<qmc::PdeRequest> requests;

        for (unsigned i=0;i<batch;++i) {
            requests.push_back({
                {
                    100,
                    100+5.0*((i/4)%3),
                    .05,.2,1,
                    i%4<2
                        ?qmc::OptionType::Put
                        :qmc::OptionType::Call
                },
                i%2
                    ?qmc::PdeExercise::European
                    :qmc::PdeExercise::American
            });
        }

        const auto cpu=
            qmc::price_pde_cpu_batch(requests,c);

        if (!cpu.ok)
            throw std::runtime_error(
                std::string(
                    qmc::pde_error_message(cpu.error)));

        std::vector<double> reference;
        std::vector<const char*> kind;

        for (const auto& p:requests) {
            if (p.exercise==qmc::PdeExercise::European) {
                reference.push_back(
                    qmc::black_scholes_price(p.option));
                kind.push_back("black_scholes");
            } else {
                qmc::TreeConfig t;
                t.steps=2048;
                t.exercise=qmc::ExerciseStyle::American;

                const auto tree=
                    qmc::price_binomial(p.option,t);

                if (!tree.ok)
                    throw std::runtime_error(
                        "tree reference failed");

                reference.push_back(tree.price);
                kind.push_back("crr_american_2048");
            }
        }

        std::cout
            <<std::setprecision(12)
            <<"backend,index,exercise,kind,"
            <<"spot,strike,rate,vol,maturity,"
            <<"space_steps,time_steps,s_max,price,residual,"
            <<"reference_kind,reference,difference,"
            <<"device_ms,batch_total_ms,host_clock\n";

        auto report=[
            &
        ](const char* backend,const qmc::PdeBatchResult& r) {
            if (!r.ok)
                throw std::runtime_error(
                    std::string(
                        qmc::pde_error_message(r.error)));

            for (std::size_t i=0;i<r.values.size();++i) {
                const auto& x=r.values[i];
                const auto& p=requests[i];

                std::cout
                    <<backend<<','<<i<<','
                    <<(p.exercise==qmc::PdeExercise::American
                        ?"american":"european")<<','
                    <<(p.option.type==qmc::OptionType::Put
                        ?"put":"call")<<','
                    <<p.option.spot<<','
                    <<p.option.strike<<','
                    <<p.option.rate<<','
                    <<p.option.vol<<','
                    <<p.option.maturity<<','
                    <<c.space_steps<<','
                    <<c.time_steps<<','
                    <<x.s_max<<','
                    <<x.price<<','
                    <<x.residual<<','
                    <<kind[i]<<','
                    <<reference[i]<<','
                    <<x.price-reference[i]<<','
                    <<r.device_ms<<','
                    <<r.total_ms<<','
                    <<qmc::detail::HostClock::source()
                    <<'\n';
            }
        };

        report("cpu-splitting",cpu);

#ifdef QMC_WITH_CUDA
        qmc::PdeWorkspace workspace;

        // Warmup grows buffers; only the subsequent batch is reported.
        const auto warm=workspace.price(requests,c);

        if (!warm.ok)
            throw std::runtime_error(
                std::string(
                    qmc::pde_error_message(warm.error)));

        report(
            "gpu-splitting-reused",
            workspace.price(requests,c));
#endif

        c.solver=qmc::PdeSolver::Psor;
        const auto psor=
            qmc::price_pde_cpu(requests.front(),c);

        if (!psor.ok)
            throw std::runtime_error(
                std::string(
                    qmc::pde_error_message(psor.error)));

        std::cerr
            <<std::setprecision(12)
            <<"psor_first_price="<<psor.price
            <<" residual="<<psor.residual
            <<" max_iterations="
            <<psor.max_iterations_used<<'\n';

        qmc::BermudanContract berm;
        berm.steps=64;
        berm.exercise_steps={0,8,16,24,32,40,48,56};
        berm.option=requests.front().option;

        qmc::BermudanTrainingConfig train;
        train.n_paths=32768;
        const auto fit=qmc::train_bermudan(berm,train);

        if (!fit.ok)
            throw std::runtime_error(
                "policy training failed");

        qmc::BermudanValuationConfig v;
        v.n_paths=65536;
        v.workers=2;

        const auto lower=
            qmc::price_bermudan_cpu(fit.policy,v);

        if (!lower.ok)
            throw std::runtime_error(
                "policy valuation failed");

        std::cerr
            <<"bermudan_first_policy="<<lower.price
            <<" conditional_se="<<lower.std_error
            <<" exercise_intervals=8 host_clock="
            <<qmc::detail::HostClock::source()<<'\n';

        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<'\n';
        return 1;
    }
}
