"""Build a CPU-only, executable evidence notebook, including unfinished probes."""
import argparse
import ast
from pathlib import Path
import textwrap

import nbformat as nbf

from question_lab import HERE, digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cells=[]
    def md(text): cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(text):
        text=textwrap.dedent(text).strip();ast.parse(text)
        cells.append(nbf.v4.new_code_cell(text))
    md("""# Avaz v1: sampling changes versus the frozen product checkpoint
    ## tl;dr
    Run every cell to obtain the current result. Unfinished probes remain explicitly
    pending. ASR WER, pitch or an exported checkpoint do not prove natural speech.
    No option or checkpoint is automatically promoted by this notebook.
    """)
    md("""## Context & Methods
    Decision: whether sampling settings justify further native listening or should
    be withheld from the live product. Unit: one text/seed take, paired by both IDs.
    Repeated seeds stay within their text in a 5,000-draw bootstrap (seed 0).
    All texts are already-used development probes excluded from training, not an
    independent confirmation test. The live PC never loads another model here.

    ### Key Assumptions
    Run/analysis completion markers, exact keys, model/corpus/reference hashes,
    waveform hashes, ASR weight hash, dependencies and scorer hash must agree.
    WER is recomputed from saved hypotheses, not trusted from rounded metrics.
    Historical analysis did not hash the ASR tokenizer/configuration, a provenance
    limitation. No claim about subjective intonation follows from WER.
    """)
    code(f"""
    import sys, json, datetime, html
    from pathlib import Path
    sys.path.insert(0, {str(HERE)!r})
    from audit_question_ablations import load_run, compare
    from question_lab import digest
    ROOT = Path({str(args.root)!r})
    AUDITOR = Path({str(HERE/'audit_question_ablations.py')!r})
    EXPECTED_AUDITOR_SHA256 = {digest(HERE/'audit_question_ablations.py')!r}
    assert digest(AUDITOR) == EXPECTED_AUDITOR_SHA256, 'Auditor changed; rebuild the notebook to record the change'
    AS_OF_UTC = datetime.datetime.now(datetime.timezone.utc).isoformat()
    PROFILES = {{
        'exaggeration .70 + CFG .35': 'question-ex070-cfg035-20261019',
        'exaggeration .85 + CFG .35': 'question-ex085-cfg035-20261019',
        'CFM 5 steps': 'question-cfm5-20261019',
        'temperature .65': 'question-temp065-20261019',
    }}
    print('As of UTC:', AS_OF_UTC)
    """)
    md("""## Data
    Reference: frozen Avaz checkpoint, hybrid male reference, exaggeration .5,
    CFG .5, temperature .8, default CFM. Challenger subsets use 12 texts and two
    seeds. The reference contains 24 texts with three seeds; only exact matching
    challenger text/seed pairs enter each comparison.
    """)
    code("""
    control = load_run(ROOT/'question-control-20261019-seeds012')
    results, pending, integrity_failures = {}, [], {}
    for label, directory in PROFILES.items():
        path = ROOT/directory
        if not (path/'analysis_complete.json').exists():
            pending.append(label)
            continue
        try:
            results[label] = compare(control, load_run(path))
        except (ValueError, KeyError, OSError) as error:
            integrity_failures[label] = str(error)
    print('Reference takes:', len(control['rows']))
    print('Completed comparisons:', len(results), '/', len(PROFILES))
    print('Pending:', pending)
    print('Integrity failures:', integrity_failures)
    assert not integrity_failures, 'Fix provenance or matching before interpreting any failed profile'
    """)
    md("""## Results
    Macro WER weights matched takes equally. Micro WER pools the independently
    reconstructed word-error numerators and reference-word denominators.
    Intervals concern the small observed text sample, not all Azerbaijani speech.
    """)
    code("""
    from IPython.display import HTML, display
    table = []
    for label, result in results.items():
        ci = result['text_cluster_bootstrap_95_interval']
        table.append([label, result['texts'], result['paired_takes'],
                      f"{result['control']['macro_wer']:.2%}", f"{result['challenger']['macro_wer']:.2%}",
                      f"{result['macro_wer_delta']*100:+.2f} pp",
                      f"[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] pp" if ci else 'unavailable',
                      f"{result['control']['word_errors']} / {result['control']['reference_words']}",
                      f"{result['challenger']['word_errors']} / {result['challenger']['reference_words']}"])
    columns = ['Profile','Texts','Takes','Control macro WER','Challenger macro WER','Difference',
               'Text-bootstrap 95% interval','Control errors / words','Challenger errors / words']
    display(HTML('<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in columns)+
                 '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+
                 '</tr>' for row in table)+'</tbody></table>'))
    for label, result in results.items():
        assert result['paired_takes'] == len(result['pairs'])
        assert result['control']['reference_words'] == result['challenger']['reference_words']
        assert not result['automatic_promotion'] and not result['intonation_improvement_proven']
    """)
    md("""### Native feedback is separate evidence
    A relative A/B choice need not mean that either take is good. Preserve the
    explicit 'neither' option, notes and unknown absolute-quality labels.
    """)
    code("""
    from collections import Counter
    votes = json.loads((ROOT/'question-control-20261019-seeds012/human_votes-validated.json').read_text())['votes']
    decisions = Counter(v['choice'] for v in votes)
    print('Original native review decisions:', dict(decisions), 'out of', len(votes))
    assert all(v['eligible_for_training'] is False for v in votes)
    assert all(v['absolute_quality_approved'] is None for v in votes)
    print('These evaluation recordings never become training preference pairs.')
    """)
    md("""## Takeaways
    Conclusions below are generated only after successful checks. They are scoped
    to ASR observations and do not claim that Avaz already sounds more natural.
    """)
    code("""
    for label, result in results.items():
        delta = result['macro_wer_delta']
        finding = 'higher' if delta > 0 else 'lower' if delta < 0 else 'unchanged'
        print(label+': '+finding+' ASR macro WER in this matched development sample. No production promotion.')
    if pending:
        print('Still running or not yet analyzed:', ', '.join(pending))
    print('Next: evaluate targeted native recordings, retain statement/question pairs together,')
    print('then train an isolated pilot and compare against independent held-out audio/text.')
    """)
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    nbf.validate(nb)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(nb,args.out)
    print(args.out)


if __name__ == "__main__":main()
