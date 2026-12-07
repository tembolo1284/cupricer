#include "qmc/detail/host_clock.hpp"
#include "qmc/bermudan.hpp"
#include "qmc/detail/exercise_study.hpp"
#include "qmc/detail/timing_probe.hpp"
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <thread>

namespace {

using namespace qmc;
namespace fs=std::filesystem;

constexpr std::array<const char*,3> modes{
    "plain","bracketed","anchored"
};
constexpr std::array<unsigned,2> schedules{8,64};

void check(cudaError_t status) {
    if (status!=cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Events {
    cudaEvent_t begin{},end{};

    Events() {
        check(cudaEventCreate(&begin));
        const auto status=cudaEventCreate(&end);
        if (status!=cudaSuccess) {
            cudaEventDestroy(begin);
            check(status);
        }
    }

    ~Events() {
        cudaEventDestroy(end);
        cudaEventDestroy(begin);
    }

    Events(const Events&)=delete;
    Events& operator=(const Events&)=delete;

    double elapsed() const {
        float ms=0;
        check(cudaEventElapsedTime(&ms,begin,end));
        return ms;
    }
};

std::size_t number(std::string_view s) {
    std::size_t value{};
    const auto [end,error]=std::from_chars(
        s.data(),s.data()+s.size(),value);

    if (error!=std::errc{} || end!=s.data()+s.size())
        throw std::invalid_argument(
            "arguments must be nonnegative integers");

    return value;
}

std::ofstream output(const fs::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit|std::ios::badbit);
    stream.open(path);
    stream.imbue(std::locale::classic());
    stream<<std::setprecision(17);
    return stream;
}

void require_price(const BermudanResult& r) {
    if (!r.ok)
        throw std::runtime_error(
            std::string(bermudan_error_message(r.error)));

    if (!std::isfinite(r.price) ||
        !std::isfinite(r.std_error) ||
        r.std_error<0 ||
        !std::isfinite(r.kernel_ms) ||
        !std::isfinite(r.total_ms))
        throw std::runtime_error("non-finite result in timing probe");
}

struct Sample {
    unsigned mode{},intervals{};
    BermudanResult result;
    detail::HostDurations host;
    std::optional<double> outer_ms;
    bool repeat_matches{};
};

void calibration(
    Events& events,
    std::string_view phase,
    std::ofstream& csv)
{
    for (unsigned i=0; i<3; ++i) {
        check(cudaDeviceSynchronize());
        check(cudaEventRecord(events.begin));
        check(cudaEventSynchronize(events.begin));

        const auto a=detail::host_stamp();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto b=detail::host_stamp();

        check(cudaEventRecord(events.end));
        check(cudaEventSynchronize(events.end));

        const auto h=detail::host_durations(a,b);
        csv<<phase<<','<<i<<",50,"
            <<h.steady_ms<<','<<h.wall_ms<<',';

        if (h.raw_ms)
            csv<<*h.raw_ms;

        csv<<','<<events.elapsed()<<'\n';
    }
}

} // namespace

int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--help") {
            std::cout
                <<"Usage: timing_probe [PATHS] [REPETITIONS] "
                <<"[WARMUPS] [BLOCKS] [NEW_DIRECTORY]\n"
                <<"Defaults: 262144 20 3 128; "
                <<"zero blocks requests automatic sizing.\n"
                <<"GPU-only diagnostic. Frozen ATM-put policies: "
                <<"8 and 64 intervals.\n"
                <<"Modes: plain, bracketed, anchored. "
                <<"No pricing/timing values are clamped.\n";
            return 0;
        }

        if (argc>6)
            throw std::invalid_argument(
                "too many arguments; use --help");

        const std::size_t paths=argc>1 ? number(argv[1]) : 262144;
        const std::size_t repetitions=argc>2 ? number(argv[2]) : 20;
        const std::size_t warmups=argc>3 ? number(argv[3]) : 3;
        const std::size_t blocks=argc>4 ? number(argv[4]) : 128;

        if (paths<4 || paths%2 ||
            repetitions<2 || repetitions>10000 ||
            !warmups || warmups>10000 ||
            blocks>std::numeric_limits<unsigned>::max())
            throw std::invalid_argument(
                "need even paths >=4, repetitions 2..10000, "
                "warmups 1..10000 and unsigned blocks");

        check(cudaSetDevice(0));

        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties,0));

        if (blocks>static_cast<std::size_t>(properties.maxGridSize[0]))
            throw std::invalid_argument(
                "requested blocks exceed device grid limit");

        char pci_bus_id[32]{};
        check(cudaDeviceGetPCIBusId(
            pci_bus_id,sizeof(pci_bus_id),0));

        int runtime=0,driver=0;
        check(cudaRuntimeGetVersion(&runtime));
        check(cudaDriverGetVersion(&driver));

        const auto id=
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count();

        const fs::path directory=argc>5
            ? fs::path(argv[5])
            : fs::path("timing-probe-"+std::to_string(id));

        if (!fs::create_directories(directory))
            throw std::invalid_argument(
                "output directory already exists");

        auto csv=output(directory/"calls.csv");
        auto summaries=output(directory/"summary.csv");
        auto checks=output(directory/"checks.csv");
        auto calibrations=output(directory/"calibration.csv");
        auto meta=output(directory/"run.txt");

        meta<<"probe_version=2\npaths="<<paths
            <<"\nrepetitions="<<repetitions
            <<"\nwarmups="<<warmups
            <<"\nblocks_requested="<<blocks
            <<"\nthreads_per_block=128"
            <<"\nantithetic=1"
            <<"\ntraining_paths=65536"
            <<"\ndegree=2"
            <<"\ntraining_seed=100000"
            <<"\nvaluation_seed=100001"
            <<"\ngpu="<<properties.name
            <<"\npci_bus_id="<<pci_bus_id
            <<"\nsm_count="<<properties.multiProcessorCount
            <<"\ncuda_runtime="<<runtime
            <<"\ncuda_driver="<<driver
            <<"\nraw_available="
            <<detail::host_stamp().raw_available<<'\n';

        meta<<"host_clock="<<qmc::detail::HostClock::source()<<'\n';
#ifdef __VERSION__
        meta<<"compiler="<<__VERSION__<<'\n';
#endif

        csv
            <<"sequence,round,mode,exercise_intervals,epoch_ms,"
            <<"price,conditional_se,n_observations,"
            <<"reported_kernel_ms,reported_total_ms,"
            <<"wrapper_steady_ms,wrapper_wall_ms,wrapper_raw_ms,"
            <<"outer_event_ms,repeat_matches\n";

        summaries
            <<"mode,exercise_intervals,metric,count,"
            <<"min_ms,median_ms,p95_ms,max_ms\n";

        checks
            <<"mode,exercise_intervals,count,repeat_mismatches,"
            <<"kernel_gt_reported_total,material_kernel_gt_steady,"
            <<"material_kernel_gt_raw,"
            <<"material_reported_total_gt_selected_wrapper\n";

        calibrations
            <<"phase,sample,requested_sleep_ms,"
            <<"steady_ms,wall_ms,raw_ms,event_ms\n";

        Events events;
        calibration(events,"before",calibrations);

        std::array<BermudanPolicy,2> policies;
        std::array<BermudanResult,2> expected;
        BermudanWorkspace workspace;
        BermudanValuationConfig cfg;

        cfg.n_paths=paths;
        cfg.seed=100001;
        cfg.antithetic=true;
        cfg.threads_per_block=128;
        cfg.blocks=static_cast<unsigned>(blocks);

        for (std::size_t c=0; c<schedules.size(); ++c) {
            BermudanTrainingConfig training;
            training.n_paths=65536;
            training.degree=2;
            training.seed=100000;

            auto fitted=train_bermudan(
                detail::study_contract(
                    {100,100,.05,.2,1,OptionType::Put},
                    schedules[c]),
                training);

            if (!fitted.ok)
                throw std::runtime_error(
                    std::string(
                        bermudan_error_message(fitted.error)));

            policies[c]=std::move(fitted.policy);
        }

        for (std::size_t i=0; i<warmups; ++i) {
            for (std::size_t c=0; c<schedules.size(); ++c) {
                const auto r=workspace.price(policies[c],cfg);
                require_price(r);

                if (!i)
                    expected[c]=r;
                else if (
                    r.price!=expected[c].price ||
                    r.std_error!=expected[c].std_error)
                    throw std::runtime_error(
                        "price changed during fixed-seed warmup");
            }
        }

        for (std::size_t c=0; c<schedules.size(); ++c)
            meta<<"policy."<<schedules[c]
                <<".warm_price="<<expected[c].price<<'\n';

        check(cudaDeviceSynchronize());

        std::vector<Sample> samples;
        samples.reserve(
            repetitions*modes.size()*schedules.size());

        for (std::size_t round=0; round<repetitions; ++round) {
            // Rotate mode order and reverse schedule order to reduce position bias.
            for (std::size_t position=0;
                 position<modes.size(); ++position)
            {
                const unsigned mode=static_cast<unsigned>(
                    (round+position)%modes.size());

                for (std::size_t offset=0;
                     offset<schedules.size(); ++offset)
                {
                    const std::size_t c=round%2
                        ? schedules.size()-1-offset
                        : offset;

                    if (mode) {
                        check(cudaEventRecord(events.begin));
                        if (mode==2)
                            check(cudaEventSynchronize(events.begin));
                    }

                    const auto a=detail::host_stamp();
                    const auto r=workspace.price(policies[c],cfg);
                    const auto b=detail::host_stamp();

                    std::optional<double> outer;
                    if (mode) {
                        check(cudaEventRecord(events.end));
                        check(cudaEventSynchronize(events.end));
                        outer=events.elapsed();
                    }

                    require_price(r);

                    const auto host=detail::host_durations(a,b);
                    const bool same=
                        r.price==expected[c].price &&
                        r.std_error==expected[c].std_error &&
                        r.n_observations==paths/2;

                    const auto epoch=
                        std::chrono::duration_cast<
                            std::chrono::milliseconds>(
                            a.wall.time_since_epoch())
                            .count();

                    csv<<samples.size()<<','
                        <<round<<','
                        <<modes[mode]<<','
                        <<schedules[c]<<','
                        <<epoch<<','
                        <<r.price<<','
                        <<r.std_error<<','
                        <<r.n_observations<<','
                        <<r.kernel_ms<<','
                        <<r.total_ms<<','
                        <<host.steady_ms<<','
                        <<host.wall_ms<<',';

                    if (host.raw_ms)
                        csv<<*host.raw_ms;

                    csv<<',';
                    if (outer)
                        csv<<*outer;

                    csv<<','<<same<<'\n';

                    samples.push_back({
                        mode,schedules[c],r,host,outer,same
                    });
                }
            }
        }

        calibration(events,"after",calibrations);

        std::size_t price_failures=0,material_event_flags=0;

        for (unsigned mode=0; mode<modes.size(); ++mode) {
            for (unsigned schedule:schedules) {
                std::array<std::vector<double>,6> metrics;
                std::size_t count=0,mismatches=0,kernel_gt=0;
                std::size_t steady_gt=0,raw_gt=0,total_gt=0;

                for (const auto& s:samples) {
                    if (s.mode!=mode || s.intervals!=schedule)
                        continue;

                    ++count;
                    mismatches+=!s.repeat_matches;
                    kernel_gt+=
                        s.result.kernel_ms>s.result.total_ms;
                    steady_gt+=detail::materially_larger(
                        s.result.kernel_ms,s.host.steady_ms);
                    raw_gt+=s.host.raw_ms &&
                        detail::materially_larger(
                            s.result.kernel_ms,*s.host.raw_ms);
                    total_gt+=qmc::detail::HostClock::uses_raw()
                    ? (s.host.raw_ms && detail::materially_larger(s.result.total_ms,*s.host.raw_ms))
                    : detail::materially_larger(s.result.total_ms,s.host.steady_ms);

                    metrics[0].push_back(s.result.kernel_ms);
                    metrics[1].push_back(s.result.total_ms);
                    metrics[2].push_back(s.host.steady_ms);
                    metrics[3].push_back(s.host.wall_ms);

                    if (s.host.raw_ms)
                        metrics[4].push_back(*s.host.raw_ms);
                    if (s.outer_ms)
                        metrics[5].push_back(*s.outer_ms);
                }

                checks<<modes[mode]<<','
                    <<schedule<<','
                    <<count<<','
                    <<mismatches<<','
                    <<kernel_gt<<','
                    <<steady_gt<<','
                    <<raw_gt<<','
                    <<total_gt<<'\n';

                price_failures+=mismatches;
                material_event_flags+=steady_gt;

                constexpr std::array<const char*,6> names{
                    "reported_kernel",
                    "reported_total",
                    "wrapper_steady",
                    "wrapper_wall",
                    "wrapper_raw",
                    "outer_event"
                };

                for (std::size_t i=0; i<metrics.size(); ++i) {
                    if (metrics[i].empty())
                        continue;

                    const auto x=detail::timing_summary(metrics[i]);
                    summaries<<modes[mode]<<','
                        <<schedule<<','
                        <<names[i]<<','
                        <<metrics[i].size()<<','
                        <<x.minimum<<','
                        <<x.median<<','
                        <<x.p95<<','
                        <<x.maximum<<'\n';
                }
            }
        }

        csv.close();
        summaries.close();
        checks.close();
        calibrations.close();

        meta<<"repeat_mismatches="<<price_failures
            <<"\nmaterial_event_gt_steady="
            <<material_event_flags
            <<"\nstatus=complete\n";
        meta.close();

        std::cout
            <<"Results: "<<fs::absolute(directory).string()
            <<"\nRepeat mismatches: "<<price_failures
            <<"\nMaterial event/host discrepancies: "
            <<material_event_flags<<'\n';

        return price_failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr<<"Error: "<<e.what()<<'\n';
        return 1;
    }
}
