"""Create the auditable, descriptive CPU codec-bottleneck experiment companion."""
import argparse
import ast
import json
from pathlib import Path
import textwrap

import nbformat as nbf

from question_lab import HERE,digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--native-root",type=Path,required=True)
    parser.add_argument("--auditor",type=Path,default=HERE/'audit_question_codec.py')
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    observed=json.loads((args.analysis/'summary.json').read_text())
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
    def code(text):
        text=textwrap.dedent(text).strip();ast.parse(text)
        cells.append(nbf.v4.new_code_cell(text))
    md("""# Avaz v1: does the acoustic path retain native question contours?
    ## tl;dr
    This experiment bypasses T3. Native recordings pass through the already loaded
    S3 tokenizer and decoder with the server's original reference. It is a diagnostic,
    not evidence that a new checkpoint sounds better. Run all cells for observed
    values and explicit uncertainty; never use these proxy values to approve a release.
    """)
    md(f"""Observed: **{observed['source_utterances']} native utterances and
    {observed['converted_takes']} converted takes**. Strict ASR macro WER is
    {observed['asr_macro_wer']['native']:.1%} on source speech and
    {observed['asr_macro_wer']['codec']:.1%} after conversion. Both terminal pitch
    estimates are reliable in {observed['both_terminal_pitch_reliable_pairs']} of
    {observed['converted_takes']} comparisons. This small diagnostic flags acoustic-path
    robustness for investigation, not a definitive component diagnosis or release score.
    """)
    md("""## Context & Methods
    Eight utterances form four same-word statement/question pairs. Each is converted
    twice through the resident PC `/vc` endpoint while Studio is idle. Source WAVs
    are the actual 16 kHz antialiased inputs; outputs are 24 kHz. Original 48 kHz
    takes remain immutable. Conversion bypasses T3, not the S3 speech tokenizer.

    ### Key Assumptions and Limitations
    The default reference differs from hybrid TTS, and VC exposes no RNG/CFM controls.
    A failure cannot be localized to tokenizer, decoder or reference alone.
    pYIN/Praat agree on the voiced frames used for shape comparison; missing pitch
    stays missing. Both curves are median-centered in semitones to remove a global
    register shift, then compared at relative-duration points within 20 ms of voiced
    frames. No dynamic time warping or interpolation through silence is used.
    Correlation is not a naturalness score. Repeats are not independent utterances.
    """)
    code(f"""
    import json,datetime,statistics,sys,math
    from pathlib import Path
    sys.path.insert(0,{str(HERE)!r})
    from question_lab import digest,read_jsonl
    ANALYSIS=Path({str(args.analysis)!r})
    RUN=Path({str(args.run)!r})
    NATIVE_ROOT=Path({str(args.native_root)!r})
    AUDITOR=Path({str(args.auditor)!r})
    assert digest(AUDITOR)=={digest(args.auditor)!r},'Auditor changed; rebuild the notebook'
    print('As of UTC:',datetime.datetime.now(datetime.timezone.utc).isoformat())
    """)
    md("""## Data
    Check completion, unique text/repeat grain, input/output waveform identity,
    measurement hash and source protocol before inspecting summary values.
    Source and converted word errors are ASR proxies, including errors on real speech.
    """)
    code("""
    summary=json.loads((ANALYSIS/'summary.json').read_text())
    config=json.loads((ANALYSIS/'analysis_config.json').read_text())
    run=json.loads((RUN/'run.json').read_text())['identity']
    complete=json.loads((RUN/'complete.json').read_text())
    rows=read_jsonl(RUN/'conversions.jsonl')
    measurements=read_jsonl(ANALYSIS/'measurements.jsonl')
    natives={r['prompt_id']:r for r in read_jsonl(NATIVE_ROOT/'manifest.jsonl')}
    assert complete['identity']==run
    assert digest(ANALYSIS/'measurements.jsonl')==summary['measurements_sha256']
    assert digest(ANALYSIS/'analysis_config.json')==summary['config_sha256']
    assert digest(RUN/'conversions.jsonl')==config['conversions_sha256']
    assert digest(RUN/'run.json')==config['run_sha256']
    assert digest(AUDITOR)==config['code_sha256'][AUDITOR.name]
    assert digest(NATIVE_ROOT/'manifest.jsonl')==run['manifest_sha256']
    assert len(rows)==len({(r['prompt_id'],r['repeat']) for r in rows})==complete['completed']
    expected={(item,repeat) for item in run['items'] for repeat in range(run['repeats'])}
    assert {(r['prompt_id'],r['repeat']) for r in rows}==expected
    for row in rows:
        assert digest(RUN/row['audio'])==row['audio_sha256']
        native=natives[row['prompt_id']]
        assert digest(NATIVE_ROOT/native['audio'])==native['audio_sha256']==row['source_sha256']
    measured={r['key']:r for r in measurements}
    expected_keys={item+':native' for item in run['items']}|{
        item+':codec:'+str(repeat) for item,repeat in expected}
    assert set(measured)==expected_keys and len(measured)==len(measurements)
    assert all(r['eligible_for_training'] is False for r in measurements)
    for row in rows:
        assert measured[row['prompt_id']+':codec:'+str(row['repeat'])]['audio_sha256']==row['audio_sha256']
    for item in run['items']:
        assert measured[item+':native']['audio_sha256']==natives[item]['audio_sha256']
    assert run['T3_bypassed'] is True and run['eligible_for_training'] is False
    assert summary['automatic_naturalness_approval'] is False
    print('Native utterances:',summary['source_utterances'])
    print('Converted takes:',summary['converted_takes'])
    print('Reference:',summary['target_reference'])
    print('ASR macro WER:',summary['asr_macro_wer'])
    """)
    md("""### Recompute the descriptive metrics
    Recalculate word-error numerators from saved transcripts and denominator words.
    Strict transcript WER includes ASR's tendency to expand colloquial suffixes;
    it is not a verified pronunciation error or a naturalness rating.
    """)
    code("""
    import jiwer
    from rerank import words
    for row in measurements:
        result=jiwer.process_words(words(row['text']),words(row['hypothesis']))
        assert result.substitutions+result.deletions+result.insertions==row['word_errors']
        assert result.hits+result.substitutions+result.deletions==row['reference_words']
        assert math.isclose(result.wer,row['asr_wer'],abs_tol=1e-12)
    for kind in ('native','codec'):
        subset=[r for r in measurements if r['kind']==kind]
        assert math.isclose(statistics.mean(r['asr_wer'] for r in subset),
                            summary['asr_macro_wer'][kind],abs_tol=1e-12)
        print(kind,':',len(subset),'takes,',sum(r['word_errors'] for r in subset),
              'ASR word errors /',sum(r['reference_words'] for r in subset),'reference words')
    """)
    md("""## Results
    Duration ratio compares the converted WAV with its actual codec input. Terminal
    movement is reported only where both final contours pass reliability checks.
    The full-shape comparison uses only cross-checked voiced frames.
    """)
    code("""
    print('prompt | repeat | duration ratio | pitch correlation | shape difference (st) | terminal reliable')
    for pair in summary['pairs']:
        fmt=lambda value:'unavailable' if value is None else f'{value:.3f}'
        print(pair['prompt_id'],pair['repeat'],fmt(pair['duration_ratio']),fmt(pair['pitch_correlation']),
              fmt(pair['median_abs_shape_difference_st']),pair['terminal_pitch_both_reliable'],sep=' | ')
    assert len(summary['pairs'])==summary['converted_takes']
    assert {(p['prompt_id'],p['repeat']) for p in summary['pairs']}==expected
    for pair in summary['pairs']:
        source=measured[pair['prompt_id']+':native']
        converted=measured[pair['prompt_id']+':codec:'+str(pair['repeat'])]
        assert math.isclose(pair['duration_ratio'],converted['duration_s']/source['duration_s'],abs_tol=1e-12)
        assert pair['terminal_pitch_both_reliable']==(source['contour']['reliable'] and converted['contour']['reliable'])
    assert statistics.median(p['duration_ratio'] for p in summary['pairs'])==summary['median_duration_ratio']
    assert sum(p['terminal_pitch_both_reliable'] for p in summary['pairs'])==summary['both_terminal_pitch_reliable_pairs']
    print('Median duration ratio:',summary['median_duration_ratio'])
    print('Reliable terminal pairs:',summary['both_terminal_pitch_reliable_pairs'],'/',summary['converted_takes'])
    """)
    md("""## Takeaways
    The measurements below describe this fixed acoustic-path probe. Deciding whether
    question intent survives requires native listening, not just word accuracy or F0.
    This probe is not the held-out assessment of the pending fine-tuned checkpoint.
    """)
    code("""
    print(summary['assessment'])
    for caveat in summary['caveats']:print('*',caveat)
    print('Next: native contour-retention listening, then compare initialization versus the trained checkpoint')
    print('with frozen tokenizer/references/settings on separate held-out development and confirmation sets.')
    """)
    notebook=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    nbf.validate(notebook)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    nbf.write(notebook,args.out)
    print(args.out)


if __name__ == "__main__":main()
