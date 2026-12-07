parser.add_argument('csvs',nargs='+',type=Path)
    parser.add_argument('--backend',choices=['cpu-serial','cpu-parallel','gpu-reused'])
    parser.add_argument('--pde',type=Path,help='Optional fine American PDE CSV')
    parser.add_argument('--pde-coarse',type=Path,help='Optional coarse American PDE CSV')
    parser.add_argument('--output',type=Path,default=Path('dual-study-plot/bounds.svg'))
    args=parser.parse_args()
    if args.pde_coarse and not args.pde:
        parser.error('--pde-coarse requires --pde')
    rows=[r for path in args.csvs for r in read(path)]
    backend=args.backend or ('gpu-reused' if any(r['backend']=='gpu-reused' for r in rows) else 'cpu-parallel')
    rows=[r for r in rows if r['backend']==backend]
    if not rows:raise ValueError('No rows for the selected backend')
    rows.sort(key=lambda r:(int(r['inner_paths']),int(r['training_seed']),int(r['replicate'])))
    market=rows[0]
    for r in rows:
        if not same_market(r,market) or any(r[k]!=market[k] for k in ('option_type','exercise_schedule','exercise_intervals','contract_grid')):
            raise ValueError('Do not combine different contracts/exercise schedules in this plot')
        for k in ('lower','lower_se','upper','upper_se','gap','gap_se','tree_bermudan','tree_coarse'):
            if not math.isfinite(float(r[k])):raise ValueError('Non-finite plotted statistic')
        for k in ('lower_se','upper_se','gap_se'):
            if float(r[k])<0:raise ValueError('Negative standard error')
    refs=[float(r['tree_bermudan']) for r in rows]
    if max(refs)-min(refs)>1e-10:raise ValueError('Inconsistent Bermudan tree references')
    american=pde_price(args.pde,market) if args.pde else None
    coarse=pde_price(args.pde_coarse,market) if args.pde_coarse else None
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit('Plotting optionally requires matplotlib; the pricing build does not.') from e
    z=1.959963984540054
    y=list(range(len(rows)))
    fig,(prices,gaps)=plt.subplots(1,2,figsize=(12,max(4,2.5+.48*len(rows))),
                                  sharey=True,gridspec_kw={'width_ratios':[2,1]})
    for key,color,label in [('lower','tab:blue','Controlled lower'),('upper','tab:orange','Dual upper')]:
        values=[float(r[key]) for r in rows]
        errors=[z*float(r[key+'_se']) for r in rows]
        prices.errorbar(values,y,xerr=errors,fmt='o',color=color,capsize=3,label=label)
    for i,r in enumerate(rows):
        prices.plot([float(r['lower']),float(r['upper'])],[i,i],color='0.7',zorder=0)
    ref=refs[0]
    prices.axvline(ref,color='black',linestyle='--',label='Aligned Bermudan tree')
    width=abs(ref-float(market['tree_coarse']))
    if width:prices.axvspan(ref-width,ref+width,color='black',alpha=.06)
    if american is not None:
        prices.axvline(american,color='tab:red',linestyle=':',label='American PDE: different exercise set')
        if coarse is not None:
            width=abs(american-coarse)
            prices.axvspan(american-width,american+width,color='tab:red',alpha=.06)
    gaps.errorbar([float(r['gap']) for r in rows],y,
                  xerr=[z*float(r['gap_se']) for r in rows],fmt='o',color='tab:green',capsize=3)
    gaps.axvline(0,color='black',linewidth=.8)
    labels=[f"inner={r['inner_paths']}, rep={r['replicate']}, train={r['training_seed']}" for r in rows]
    prices.set_yticks(y,labels=labels);prices.invert_yaxis()
    prices.set_xlabel('Price');gaps.set_xlabel('Paired upper minus controlled lower')
    prices.set_title('Endpoint means and MC uncertainty');gaps.set_title('Gap and its own MC uncertainty')
    prices.legend(loc='best',fontsize=8)
    for ax in (prices,gaps):ax.grid(axis='x',alpha=.2)
    fig.suptitle(f"Bermudan primal-dual estimates ({backend})")
    fig.text(.02,.015,'Bars: +/-1.96 SE, conditional on fitted policies. Joint bound envelope uses the outer endpoint ends.\n'
             'Shading shows grid-refinement differences, not certified error bounds. A Bermudan upper need not exceed an American PDE.',fontsize=8)
    fig.tight_layout(rect=[0,.09,1,.95])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160);plt.close(fig)
    print(args.output)


if __name__=='__main__':
    main()
