"""Build a small, executable companion for the paired CPU reference diagnostic."""
import argparse
import ast
import json
from pathlib import Path
import textwrap

import nbformat as nbf

from question_lab import HERE,digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','analysis','native-root','out'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    observed={label:json.loads((args.analysis/label/'summary.json').read_text()) for label in ('original','clean')}
    reliable={label:{(p['prompt_id'],p['repeat']) for p in observed[label]['pairs']
                     if p['terminal_pitch_both_reliable']} for label in observed}
    valid_pairs=len(reliable['original']&reliable['clean'])
    total_pairs=len(observed['original']['pairs'])
    cells=[]
    def md(value):cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(value).strip()))
    def code(value):
        value=textwrap.dedent(value).strip();ast.parse(value)
        cells.append(nbf.v4.new_code_cell(value))
    md("""# Avaz v1: matched decoder-reference diagnostic
    ## tl;dr
    Two native utterances, **one statement/question lexical pair**, are decoded with
    original and clean owner references, two fixed seeds and ten CFM steps. This
    isolates a reference comparison more tightly than the preceding resident-VC
    probe. It does not establish naturalness or justify a product release.
    Observed values and terminal-pitch availability are printed in Results.
    """)
    md(f"""**Observed result: {valid_pairs}/{total_pairs} paired terminal-pitch comparisons are reliable.**
    Converted-speech ASR macro WER is {observed['original']['asr_macro_wer']['codec']:.2%}
    with the original reference and {observed['clean']['asr_macro_wer']['codec']:.2%}
    with the clean reference. These are tiny-sample diagnostic values, not evidence
    of improved naturalness. No reference winner or model promotion is established.
    """)
    md("""## Context & Methods
    S3Gen runs on CPU in an isolated, memory-limited PC process. T3 is not loaded.
    Identical content-token hashes, seeds, decoder weights and step counts are
    verified across references. Decoder reference preparation mirrors the installed
    Chatterbox `prepare_conditionals` path. Original recordings remain immutable.

    ### Key Assumptions and Limitations
    This is a diagnostic minimal pair, not an independent held-out model benchmark.
    Repeats are not independent texts. Equal seeds do not guarantee equal latent
    noise arrays if reference lengths differ. CPU arithmetic and PCM encoding are
    not identical to the earlier resident GPU probe, so those probes cannot form a
    matched causal comparison. Runtime package versions and selected source hashes
    are recorded, not an exhaustive environment lock. ASR and F0 are proxies;
    uncertain final contours stay unavailable. Native listening is still required.
    """)
    code(f"""
    import datetime,json,math,statistics,sys
    from pathlib import Path
    sys.path.insert(0,{str(HERE)!r})
    import jiwer
    from question_lab import digest,read_jsonl
    from rerank import words
    RUN=Path({str(args.run)!r})
    ANALYSIS=Path({str(args.analysis)!r})
    NATIVE=Path({str(args.native_root)!r})
    PROBE=Path({str(HERE/'question_codec_matched.py')!r})
    AUDITOR=Path({str(HERE/'audit_question_codec.py')!r})
    assert digest(PROBE)=={digest(HERE/'question_codec_matched.py')!r}
    assert digest(AUDITOR)=={digest(HERE/'audit_question_codec.py')!r}
    print('As of UTC:',datetime.datetime.now(datetime.timezone.utc).isoformat())
    """)
    md("""## Data
    Check completion, paired keys, native and converted waveform hashes, measured
    transcript numerators and common inference provenance before looking at results.
    """)
    code("""
    common=json.loads((RUN/'matched_complete.json').read_text())
    natives={r['prompt_id']:r for r in read_jsonl(NATIVE/'manifest.jsonl')}
    runs,conversions,measurements,summaries={},{},{},{}
    for label in ('original','clean'):
        folder=RUN/label;analysis=ANALYSIS/label
        identity=json.loads((folder/'run.json').read_text())['identity']
        expected={(item,i) for item in identity['items'] for i in range(len(identity['seeds']))}
        complete=json.loads((folder/'complete.json').read_text())
        assert complete['identity']==identity and complete['completed']==len(expected)
        assert {k:v for k,v in identity.items() if k not in ('target_reference','target_reference_sha256')}==common['identity']
        assert identity['schema']=='matched_cpu_codec_v1' and identity['device']=='cpu'
        assert identity['T3_bypassed'] is True and identity['eligible_for_training'] is False
        assert identity['cfm_steps']==10 and identity['target_reference']==label
        assert identity['probe_code_sha256']==digest(PROBE)
        assert identity['manifest_sha256']==digest(NATIVE/'manifest.jsonl')
        rows=read_jsonl(folder/'conversions.jsonl')
        indexed={(r['prompt_id'],r['repeat']):r for r in rows}
        assert len(rows)==len(indexed)==len(expected) and set(indexed)==expected
        for (item,repeat),row in indexed.items():
            assert row['reference']==label and row['seed']==identity['seeds'][repeat]
            assert row['source_sha256']==natives[item]['audio_sha256']==digest(NATIVE/natives[item]['audio'])
            assert row['audio_sha256']==digest(folder/row['audio'])
        config=json.loads((analysis/'analysis_config.json').read_text())
        summary=json.loads((analysis/'summary.json').read_text())
        assert config['run_sha256']==digest(folder/'run.json')
        assert config['conversions_sha256']==digest(folder/'conversions.jsonl')
        assert config['code_sha256'][AUDITOR.name]==digest(AUDITOR)
        assert summary['measurements_sha256']==digest(analysis/'measurements.jsonl')
        assert summary['config_sha256']==digest(analysis/'analysis_config.json')
        assert summary['automatic_naturalness_approval'] is False
        rows_scored=read_jsonl(analysis/'measurements.jsonl')
        measured={r['key']:r for r in rows_scored}
        keys={item+':native' for item in identity['items']}|{item+':codec:'+str(i) for item,i in expected}
        assert len(rows_scored)==len(measured)==len(keys) and set(measured)==keys
        for row in rows_scored:
            assert row['eligible_for_training'] is False
            result=jiwer.process_words(words(row['text']),words(row['hypothesis']))
            assert result.substitutions+result.deletions+result.insertions==row['word_errors']
            assert result.hits+result.substitutions+result.deletions==row['reference_words']
            assert math.isclose(result.wer,row['asr_wer'],abs_tol=1e-12)
        for item,i in expected:
            assert measured[item+':codec:'+str(i)]['audio_sha256']==indexed[item,i]['audio_sha256']
        for item in identity['items']:
            assert measured[item+':native']['audio_sha256']==natives[item]['audio_sha256']
        runs[label]=identity;conversions[label]=indexed;measurements[label]=measured;summaries[label]=summary
    assert common['completed']==sum(len(rows) for rows in conversions.values())
    assert set(conversions['original'])==set(conversions['clean'])
    for key,left in conversions['original'].items():
        right=conversions['clean'][key]
        for field in ('text','question_type','source_sha256','seed','content_tokens_sha256','content_tokens'):
            assert left[field]==right[field],(key,field)
    for item in common['identity']['items']:
        assert measurements['original'][item+':native']==measurements['clean'][item+':native']
    print('Native texts:',len(common['identity']['items']),'Converted WAVs:',common['completed'])
    print('Seed list:',common['identity']['seeds'],'CFM steps:',common['identity']['cfm_steps'])
    """)
    md("""## Results
    Terminal movement is reported only if the individual pitch estimate passes its
    reliability checks. A paired terminal difference is available only when both
    references and native input pass. Values are semitones, not naturalness ratings.
    """)
    code("""
    fmt=lambda x:'unavailable' if x is None else f'{x:.3f}'
    print('prompt | seed | native final (st) | original final (st) | clean final (st) | paired reliable')
    paired=[]
    for item,repeat in sorted(conversions['original']):
        native=measurements['original'][item+':native']['contour']
        left=measurements['original'][item+':codec:'+str(repeat)]
        right=measurements['clean'][item+':codec:'+str(repeat)]
        end=lambda c:c.get('final_delta_st') if c['reliable'] else None
        reliable=native['reliable'] and left['contour']['reliable'] and right['contour']['reliable']
        seed=conversions['original'][item,repeat]['seed']
        print(item,seed,fmt(end(native)),fmt(end(left['contour'])),fmt(end(right['contour'])),reliable,sep=' | ')
        paired.append({'prompt':item,'seed':seed,'both_reference_and_native_reliable':reliable,
            'original_terminal_st':end(left['contour']),'clean_terminal_st':end(right['contour'])})
    print('Valid paired terminal comparisons:',sum(p['both_reference_and_native_reliable'] for p in paired),'/',len(paired))
    for label in ('original','clean'):
        converted=[r for r in measurements[label].values() if r['kind']=='codec']
        macro=statistics.mean(r['asr_wer'] for r in converted)
        assert math.isclose(macro,summaries[label]['asr_macro_wer']['codec'],abs_tol=1e-12)
        print(label,'ASR word errors:',sum(r['word_errors'] for r in converted),'/',
              sum(r['reference_words'] for r in converted),'macro WER:',fmt(macro))
    """)
    md("""## Takeaways
    Treat the executed table as a narrow reference-sensitivity diagnostic. Do not
    select a global product reference using this single minimal pair. A lower ASR
    error or a larger pitch rise is not enough: native listeners must evaluate
    intelligibility, voice consistency and question intent. The pending training
    pilot still requires its separate held-out checkpoint comparison.
    """)
    code("""
    print('Automatic production promotion: false')
    print('Automatic training-data approval: false')
    print('Native listening and held-out checkpoint evaluation: still required')
    """)
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
    nbf.validate(notebook);args.out.parent.mkdir(parents=True,exist_ok=True);nbf.write(notebook,args.out)
    print(args.out)


if __name__=='__main__':main()
