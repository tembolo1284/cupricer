"""Check the dual CLI output without treating tree approximations as exact bounds."""
import csv
import io
import math
import subprocess
import sys


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def main():
    executable,backend=sys.argv[1:3]
    command=[executable,'128','8','2','2',backend,'500000']
    run=subprocess.run(command,check=True,capture_output=True,text=True)
    rows=list(csv.DictReader(io.StringIO(run.stdout)))
    names={'cpu-serial','cpu-parallel'} | ({'gpu-reused'} if backend=='both' else set())
    require(len(rows)==2*len(names),'wrong row count')
    require({r['backend'] for r in rows}==names,'wrong backend set')
    require('terminal_conditional=analytic_black_scholes' in run.stderr,'missing method metadata')
    for row in rows:
        for key,value in row.items():
            if key not in ('backend','host_clock','exercise_schedule'):
                require(math.isfinite(float(value)),f'non-finite {key}')
        require(row['host_clock']=='std::chrono::steady_clock','wrong host clock')
        require(row['exercise_schedule']=='0;8;16;24;32;40;48;56;64','wrong exercise schedule')
        require(int(row['observations'])==128,'inner samples counted as observations')
        replicate=int(row['replicate'])
        require(int(row['outer_seed'])==500001+2*replicate,'outer seed mapping changed')
        require(int(row['inner_seed'])==500002+2*replicate,'inner seed mapping changed')
        lower,upper,gap=(float(row[k]) for k in ('lower','upper','gap'))
        require(math.isclose(gap,upper-lower,abs_tol=1e-11),'incorrect gap mean')
        require(gap>=-1e-12,'controlled sample ordering failed')
        for field in ('raw_se','lower_se','upper_se','gap_se','martingale_se','kernel_ms','total_ms'):
            require(float(row[field])>=0,f'negative {field}')
        for key,expected in (
            ('confidence_lower',lower-1.959963984540054*float(row['lower_se'])),
            ('confidence_upper',upper+1.959963984540054*float(row['upper_se']))):
            require(math.isclose(float(row[key]),expected,abs_tol=1e-11),'incorrect confidence endpoint')
    for replicate in ('0','1'):
        pair=[r for r in rows if r['replicate']==replicate and r['backend'].startswith('cpu-')]
        for field in ('raw_policy','raw_se','lower','upper','gap','gap_se'):
            require(pair[0][field]==pair[1][field],'CPU worker-count invariance failed')
    bad=subprocess.run([executable,'128','3','2','1','cpu'],capture_output=True,text=True)
    require(bad.returncode!=0,'odd inner sample count accepted')
    print('Dual CLI metadata, seeds, paired endpoints and CPU determinism passed')


if __name__=='__main__':
    main()
