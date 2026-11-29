"""Private long-question boundary ablation through the resident TTS service.

Only keep_clause_comma changes. No server restart, new model, denoising or
training. This is a new development diagnostic, not the sealed confirmation set.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

REPO = Path('/home/user/azcall/repo')
sys.path.insert(0, str(REPO/'training/tts'))
sys.path.insert(0, str(REPO/'tools/tts-server'))
from question_lab import get_json, wait_idle, digest, write_json, read_jsonl
from client import TTSClient, save_wav

TEXTS = [
    ('Q_ALT', 'Sifarişinizi bu gün göstərdiyiniz ünvanda təhvil almaq istəyirsiniz, yoxsa sabah səhər gətirməyimiz sizə daha uyğun olar?'),
    ('Q_YN', 'Müraciətinizlə bağlı bütün məlumatları indi bir daha dəqiqləşdirdikdən sonra, sizə cavabı bu nömrəyə göndərməyimizə razısınız?'),
    ('Q_WH', 'Əgər çatdırılma zamanı göstərdiyiniz ünvanda heç kim olmayacaqsa, sifarişi təhlükəsiz şəkildə kimə təhvil verməyimizi istəyirsiniz?'),
    ('Q_ALT', 'Sizin üçün ayrılmış qəbul vaxtını bu gün günortadan sonraya dəyişək, yoxsa gələn həftə səhər saatlarında gəlmək istəyirsiniz?'),
    ('Q_YN', 'Bu gün sizinlə danışdığımız ödəniş qaydaları barədə əlavə məlumat göndərsəm, qərar verməzdən əvvəl onunla tanış ola bilərsiniz?'),
    ('Q_WH', 'İnternet bağlantınızın hansı vaxtlarda kəsildiyini daha dəqiq başa düşmək üçün, son dəfə bu problemi nə zaman yaşadığınızı deyə bilərsiniz?'),
]


def main(out):
    server, studio = 'http://127.0.0.1:8000', 'http://127.0.0.1:8900'
    corpus = [{'id':f'clause-dev-{i+1:02d}', 'question_type':kind, 'text':text,
               'split':'development_diagnostic', 'eligible_for_training':False,
               'label_source':'authored_text_not_acoustic_gold'}
              for i,(kind,text) in enumerate(TEXTS)]
    assert all(len(row['text'].split())>14 and row['text'].endswith('?') and ', ' in row['text'] for row in corpus)
    health = wait_idle(server, studio, 5)
    assets = [Path(health['ckpt'])/'t3_mtl23ls_v2.safetensors',
              Path(health['ckpt'])/'grapheme_mtl_merged_expanded_v1.json',
              Path(health['ref']), REPO/'work/tts-data/chatterbox-v1/refs/arif-clean.wav',
              REPO/'tools/tts-server/server.py',
              REPO/'training/tts/chatterbox/cb_models.py',
              Path(importlib.metadata.distribution('chatterbox-tts').locate_file('chatterbox/mtl_tts.py'))]
    options = {'voice':'arif-hybrid','cache':False,'verify':False,'best_of':1,
               'temperature':.8,'cfg_weight':.5,'exaggeration':.5,'cfm_steps':0,
               'lead_ms':180,'max_words':14,'pause_sentence_ms':300,'pause_clause_ms':150}
    identity = {'schema':'clause-boundary-development-v1','model':health['model'],
                'assets_sha256':{str(p):digest(p) for p in assets},
                'runner_sha256':digest(Path(__file__)), 'seeds':[0,1], 'options':options,
                'profiles':{'close_clause':False,'continue_clause':True},
                'corpus':corpus,'duration_retries':health['retries'],
                'repetition_guard':health['repetition_guard'],
                'automatic_promotion':False,'naturalness_improvement_proven':False}
    out.mkdir(parents=True, exist_ok=True)
    if (out/'run.json').exists():
        assert json.loads((out/'run.json').read_text())['identity']==identity, 'Preserve old run; inputs changed'
    else:
        write_json(out/'run.json',{'identity':identity,'started_utc':time.strftime('%FT%TZ',time.gmtime())})
    journal = out/'synthesis.jsonl'
    prior = read_jsonl(journal) if journal.exists() else []
    done = {(r['id'],r['seed'],r['profile']) for r in prior}
    assert len(done)==len(prior)
    for row in prior:
        assert digest(out/row['audio'])==row['audio_sha256']
    tts = TTSClient('ws://127.0.0.1:8000/ws',timeout=180)
    last_uptime = health['uptime_s']
    try:
        for row in corpus:
            for seed in identity['seeds']:
                for profile,keep in identity['profiles'].items():
                    key=(row['id'],seed,profile)
                    if key in done:
                        continue
                    current=wait_idle(server,studio,5)
                    assert current['model']==identity['model']
                    assert current['uptime_s']>=last_uptime, 'Server restarted; preserve interrupted run and investigate'
                    last_uptime=current['uptime_s']
                    assert current['retries']==identity['duration_retries'] and current['repetition_guard']==identity['repetition_guard']
                    started=time.monotonic()
                    pcm=tts.synthesize(row['text'],seed=seed,keep_clause_comma=keep,**options)
                    events=tts.events[:]
                    tts.close()
                    assert pcm and events[-1]['type']=='done' and not events[-1].get('cancelled')
                    start=next(event for event in events if event['type']=='start')
                    assert len(start['chunks'])>=2, 'Boundary treatment was not exercised'
                    audio=out/f"{row['id']}-s{seed}-{profile}.wav"
                    assert not audio.exists(), 'Preserve unjournaled waveform; investigate interrupted write'
                    save_wav(str(audio),pcm)
                    result={**row,'seed':seed,'profile':profile,'keep_clause_comma':keep,
                            'audio':audio.name,'audio_sha256':digest(audio),
                            'wall_s':round(time.monotonic()-started,3),'events':events}
                    with journal.open('a') as handle:
                        handle.write(json.dumps(result,ensure_ascii=False)+'\n')
                        handle.flush()
                    done.add(key)
                    print(json.dumps({'completed':len(done),'total':24,'id':row['id'],'seed':seed,'profile':profile}),flush=True)
    finally:
        tts.close()
    expected={(r['id'],seed,p) for r in corpus for seed in identity['seeds'] for p in identity['profiles']}
    assert done==expected
    rows=read_jsonl(journal)
    paired={}
    for row in rows:
        paired.setdefault((row['id'],row['seed']),{})[row['profile']]=next(e for e in row['events'] if e['type']=='start')
    for pair in paired.values():
        a,b=pair['close_clause'],pair['continue_clause']
        assert a['normalized']==b['normalized']
        assert len(a['chunks'])==len(b['chunks'])>=2
        assert a['chunks']!=b['chunks']
        assert [c.rstrip(' ,') for c in a['chunks']]==[c.rstrip(' ,') for c in b['chunks']]
    write_json(out/'synthesis_complete.json',{'identity':identity,'completed':len(done),'journal_sha256':digest(journal)})
    print('CLAUSE_BOUNDARY_SYNTHESIS_COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
