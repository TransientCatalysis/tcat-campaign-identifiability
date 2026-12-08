"""Plot Fig. progressive_v2 (barrier recovery, CO oxidation and RWGS) from the campaign results.

Run from a campaign checkout:
    python figures/build_progressive_tcat.py . results/figures/progressive_recovery_tcat.pdf \
        --preview results/figures/progressive_recovery_tcat.png
Adapted from the Overleaf scripts/build_progressive.py (c3b6d05), which pinned campaign 9d4581b,
when the fifth L4 start was missing. Changes: coox_levels_v3.jsonl is re-pinned to the file that
holds all 15 CO-oxidation fits, panel (a) expects 5/5 at L4 and labels it so, and the default
outputs go to results/figures/. The look and the archived inputs (the shaded E1+E8 column and the
archived RWGS fits in panel b) are still read and hash-checked for the audit file, but since
the 2026-12-03 restructure only the TCAT fits are drawn, with plain-language design labels. Renders stored fits only; runs no forward model.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from figure_style import WIDTH, apply_style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

INPUTS = {
    'frozen/results_v2_levels.json': 'a1f9a595713a703b1cc07165ead5eb5a466ac501ba49327aac1ead0d8c2bd57a',
    'frozen/results_rwgs_reconciled.json': 'dc05c43cf78c244ab74b41b8cf44968b6dedbba37738952b16a5b7f7ed5a8dd7',
    'results/coox_levels_v3.jsonl': '9679b5ee8a129dd072a77d8fba2ff032b73d1435645f5a03f4cfc99e6faff29a',
    'results/rwgs_fits_v3.json': 'cc17c7a44688fff7994c2445e04ebf57252bf1f866bafb91207764687430aa5b',
}
DESIGNS = {'L1':'E1', 'L2':'E1 + E8', 'L3':'E2 + E4', 'L4':'E2 + E4 + E9'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(campaign, path):
    raw = (campaign / path).read_bytes()
    if digest(raw) != INPUTS[path]:
        raise ValueError(f'SHA-256 mismatch for {path}')
    if path.endswith('.jsonl'):
        return [json.loads(line) for line in raw.splitlines()]
    return json.loads(raw)


def co_rows(archive, new):
    truth = np.array(archive['meta']['Ea_true'])
    evidence = []
    for source, levels in [('archived', archive['levels']), ('TCAT', None)]:
        for level in DESIGNS:
            fits = (levels[level]['per_seed'] if levels else
                    [row for row in new if row['ok'] and row['level'] == level])
            seeds = set()
            for row in fits:
                fitted = np.asarray(row['Ea_fit'])
                np.testing.assert_allclose(abs(fitted - truth), row['abs_dEa'], atol=1e-14, rtol=0)
                assert row['seed'] not in seeds
                seeds.add(row['seed'])
                for i, step in enumerate(('R2', 'R3'), 1):
                    evidence.append(dict(source=source, level=level, step=step, seed=row['seed'],
                                         barrier_eV=float(fitted[i]), truth_eV=float(truth[i]),
                                         abs_error_eV=float(abs(fitted[i]-truth[i])),
                                         chi2_per_N=row['chi2_per_N'], status=row.get('status')))
            expected = (set(range(5)) if source == 'archived' or level in ('L1','L3','L4') else set())
            assert seeds == expected, (source, level, seeds)
    return evidence


def rwgs_rows(archive, fixed):
    reaction_range = list(range(4,7))
    truth = np.asarray(archive['config']['Ea_true_eV'])
    evidence = []
    for source, rows in [('archived', [(p, row) for p, arm in enumerate(('fit3_no_prior', 'fit3_with_prior'))
                                      for row in archive[arm]['per_seed']]),
                         ('TCAT fixed', [(int(row['prior']), row) for row in fixed['fit3']])]:
        for penalty, row in rows:
            fitted = np.asarray(row['Ea'])
            errors = fitted-truth
            np.testing.assert_allclose(errors, row['dEa'], atol=1e-14, rtol=0)
            for i in reaction_range:
                evidence.append(dict(source=source, penalty=bool(penalty), step=f'R{i+1}', seed=row['seed'],
                                     barrier_eV=float(fitted[i]), truth_eV=float(truth[i]),
                                     signed_error_eV=float(errors[i])))
    assert len({(r['source'],r['penalty'],r['step'],r['seed']) for r in evidence}) == len(evidence) == 60
    return evidence


def summarize(co):
    stats = []
    for source in ('archived', 'TCAT'):
        for level in DESIGNS:
            rows = [r for r in co if r['source'] == source and r['level'] == level]
            if not rows:
                stats.append(dict(source=source,level=level,returned=0))
                continue
            steps = [[r for r in rows if r['step'] == step] for step in ('R2','R3')]
            stats.append(dict(source=source, level=level, returned=len(steps[0]),
                              by_step={s[0]['step']:dict(mean_abs_error_eV=float(np.mean([r['abs_error_eV'] for r in s])),
                                                       sd_abs_error_eV=float(np.std([r['abs_error_eV'] for r in s]))) for s in steps},
                              mean_chi2_per_N=float(np.mean([r['chi2_per_N'] for r in steps[0]])),
                              chi2_per_N_range=[float(f(r['chi2_per_N'] for r in steps[0])) for f in (min,max)]))
    return stats


def marker(symbol, edge, fill, label):
    return Line2D([],[],ls='none',marker=symbol,ms=4,mec=edge,mfc=fill,mew=.8,label=label)


def plot(co, rwgs, output_pdf, preview):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.5,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    apply_style()
    fig,(left,right) = plt.subplots(1,2,figsize=(WIDTH,3.55),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.088,right=.988,bottom=.20,top=.72,wspace=.41)
    colors = ('#28647e','#a14822')
    base_gray = '#606568'
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dfe4e6',lw=.6)
        ax.tick_params(length=3,color='#5e676a')
        for side in ('left','bottom'):
            ax.spines[side].set_color('#778086')

    shown = ('L1', 'L3', 'L4')
    for row in co:
        if row['source'] != 'TCAT' or row['level'] not in shown:
            continue
        i,j = shown.index(row['level']), int(row['step'][1:])-2
        x = i + (j-.5)*.40 + (row['seed']-2)*.059
        left.plot(x,row['abs_error_eV'],ls='none',marker='os'[j],ms=4.3,mew=.9,
                  mec=colors[j],mfc=colors[j])
    left.set_yscale('log')
    left.set_ylim(.000155,.39)
    left.set_xlim(-.46,2.46)
    labels = ['Gas\n500 K', 'Gas\n450 + 550 K', 'Gas 450 + 550 K\n+ IR bands']
    left.set_xticks(range(3),labels,fontsize=8)
    left.set_ylabel('Absolute barrier error (eV)')
    left.set_title('(a) CO oxidation',loc='left',fontweight='medium',pad=36)
    left.legend(handles=[marker('o',colors[0],colors[0],'R2 (O$_2$ dissociation)'),
                         marker('s',colors[1],colors[1],'R3 (CO* + O*)')],
                loc='lower left',bbox_to_anchor=(-.017,1.025),frameon=False,ncol=1,
                fontsize=8,columnspacing=.8,handletextpad=.11,borderpad=0)

    for row in rwgs:
        if row['source'] != 'TCAT fixed':
            continue
        i = int(row['step'][1:])-5
        j = int(row['penalty'])
        color = '#377f83'
        x = i + (j-.5)*.36 + (row['seed']-2)*.045
        right.plot(x,row['signed_error_eV'],ls='none',marker='os'[j],ms=3.6,mew=.8,
                   mec=color,mfc=color if j else 'white')
    right.set_yscale('symlog',linthresh=.0025)
    right.set_ylim(-.87,.00035)
    right.set_yticks([-.5,-.1,-.01,-.002,0],['−0.5','−0.1','−0.01','−0.002','0'])
    right.axhline(0,color='#646e71',lw=.8)
    right.set_xlim(-.46,2.46)
    right.set_xticks(range(3),['R5','R6','R7'])
    right.set_ylabel('Fitted − generating barrier (eV)')
    right.set_title('(b) Reverse water–gas shift',loc='left',fontweight='medium',pad=36)
    right.legend(handles=[marker('o','#377f83','white','No prefactor penalty'),
                          marker('s','#377f83','#377f83','Eyring prefactor penalty')],
                 loc='lower left',bbox_to_anchor=(-.014,1.023),frameon=False,ncol=1,
                 fontsize=8,columnspacing=.80,handletextpad=.13,borderpad=0)
    fig.savefig(output_pdf,metadata={'CreationDate':None,'ModDate':None})
    if preview:
        fig.savefig(preview,dpi=170)
    plt.close(fig)


def load(campaign):
    """Read and hash-check the four inputs; return (co_rows, rwgs_rows)."""
    archive_co,archive_rwgs,returned_co,fixed_rwgs = [read(Path(campaign),name) for name in INPUTS]
    return co_rows(archive_co,returned_co), rwgs_rows(archive_rwgs,fixed_rwgs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('output_pdf',type=Path)
    parser.add_argument('--preview',type=Path)
    parser.add_argument('--audit',type=Path)
    args = parser.parse_args()
    co, rwgs = load(args.campaign)
    plot(co,rwgs,args.output_pdf,args.preview)
    if args.audit:
        result = dict(input_sha256=INPUTS, co_summary=summarize(co),
                      CO_oxidation=co, RWGS=rwgs, figure_sha256=digest(args.output_pdf.read_bytes()))
        args.audit.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
