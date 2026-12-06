#include "qmc/bermudan.hpp"
#include "qmc/tree.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
std::size_t number(const char* text) {
    std::string_view s(text);
    std::size_t value=0;
    const auto [end,error]=std::from_chars(s.data(),s.data()+s.size(),value);
    if (error!=std::errc{} || end!=s.data()+s.size() || !value)
        throw std::invalid_argument("arguments must be positive integers");
    return value;
}
void show(const char* name, const qmc::BermudanResult& r) {
    if (!r.ok) throw std::runtime_error(std::string(qmc::bermudan_error_message(r.error)));
    std::cout<<name<<": price="<<r.price<<" se="<<r.std_error
        <<" conditional_95pct=["<<r.price-1.96*r.std_error<<", "<<r.price+1.96*r.std_error
        <<"] observations="<<r.n_observations<<" kernel_ms="<<r.kernel_ms
        <<" total_ms="<<r.total_ms<<'\n';
}
}

int main(int argc, char** argv) {
    try {
        if (argc>4) throw std::invalid_argument("usage: bermudan_demo [training_paths] [valuation_paths] [workers]");
        qmc::BermudanTrainingConfig train;
        qmc::BermudanValuationConfig value;
        if (argc>1) train.n_paths=number(argv[1]);
        if (argc>2) value.n_paths=number(argv[2]);
        if (argc>3) {
            const auto workers=number(argv[3]);
            if (workers>1024) throw std::invalid_argument("workers must be <= 1024");
            value.workers=static_cast<unsigned>(workers);
        }
        qmc::BermudanContract c;
        const auto fitted=qmc::train_bermudan(c,train);
        if (!fitted.ok) throw std::runtime_error(std::string(qmc::bermudan_error_message(fitted.error)));
        std::cout<<std::setprecision(10)
            <<"Bermudan put: S=100 K=100 r=0.05 vol=0.2 T=1\n"
            <<"Exercise at 0.1, 0.2, ..., 0.9, 1.0 years; time zero excluded\n"
            <<"training_paths="<<train.n_paths<<" training_ms="<<fitted.total_ms
            <<" degree_reductions="<<fitted.degree_reductions
            <<" in_sample_diagnostic="<<fitted.training_value<<'\n';
        show("cpu",qmc::price_bermudan_cpu(fitted.policy,value));
#ifdef QMC_WITH_CUDA
        qmc::BermudanWorkspace gpu;
        show("gpu",gpu.price(fitted.policy,value));
#endif
        for (unsigned steps:{1000u,2000u}) {
            qmc::TreeConfig tree;
            tree.steps=steps;
            for (auto style:{qmc::ExerciseStyle::European,qmc::ExerciseStyle::Bermudan,qmc::ExerciseStyle::American}) {
                tree.exercise=style;
                tree.exercise_steps.clear();
                if (style==qmc::ExerciseStyle::Bermudan)
                    for (auto step:c.exercise_steps) tree.exercise_steps.push_back(step*(steps/c.steps));
                const auto r=qmc::price_binomial(c.option,tree);
                if (!r.ok) throw std::runtime_error(std::string(qmc::tree_error_message(r.error)));
                const char* name=style==qmc::ExerciseStyle::European ? "European" :
                    style==qmc::ExerciseStyle::Bermudan ? "Bermudan" : "American";
                std::cout<<"tree steps="<<steps<<" style="<<name<<" price="<<r.price<<'\n';
            }
        }
        std::cout<<"SE conditions on one fitted policy. Tree discretization and policy error are separate.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<'\n';
        return 1;
    }
}
