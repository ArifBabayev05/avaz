from __future__ import annotations

import json
import mimetypes
import re
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .adjudication import build_adjudicated_gold, compare_annotations
from .evaluation import is_production_gold, validate_gold
from .gold_quality import audit_gold_quality, confirmed_quality_call_ids


REVIEW_HTML = r"""<!doctype html>
<html lang="az">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>AzCall məxfi gold review</title>
  <style>
    :root{font-family:Inter,system-ui,sans-serif;color:#18201f;background:#f3f6f5}body{margin:0}
    header{position:sticky;top:0;z-index:3;background:#103f37;color:#fff;padding:14px 22px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
    header h1{font-size:18px;margin:0 auto 0 0}button,select,input,textarea{font:inherit}button{cursor:pointer;border:0;border-radius:8px;padding:8px 11px;background:#176b5c;color:#fff}
    button.secondary{background:#dce7e4;color:#173d37}main{max-width:1500px;margin:auto;padding:20px}.notice{padding:10px 12px;border-radius:8px;background:#fff4cc;margin-bottom:14px}
    .card{background:#fff;border:1px solid #dce5e2;border-radius:12px;padding:16px;margin-bottom:14px;box-shadow:0 2px 12px #16372f0a}
    .top{display:grid;grid-template-columns:minmax(240px,1fr) 2fr;gap:18px}.meta{line-height:1.7}.bad{color:#a13b2c;font-weight:700}.good{color:#176b5c;font-weight:700}audio{width:100%;margin-top:8px}
    table{width:100%;border-collapse:collapse}th,td{border-bottom:1px solid #e4ebe9;padding:8px;vertical-align:top;text-align:left}th{font-size:12px;text-transform:uppercase;color:#57726c}
    input[type=number]{width:76px}.role{width:112px}textarea{width:100%;min-height:64px;box-sizing:border-box;resize:vertical}.candidate{font-size:13px;line-height:1.45;max-width:330px}.candidate button{font-size:11px;padding:4px 7px;margin:3px 3px 0 0}.candidate-content{display:none}.show-candidates .candidate-content{display:block}
    .actions{white-space:nowrap}.actions button{display:block;margin-bottom:5px}.status{font-weight:650}.privacy{font-size:12px;opacity:.86}.hidden{display:none}@media(max-width:900px){.top{grid-template-columns:1fr}.candidate{max-width:none}table,thead,tbody,tr,th,td{display:block}thead{display:none}tr{border-bottom:2px solid #ccd9d5;padding:10px 0}td{border:0}}
  </style>
</head>
<body>
<header>
  <h1>AzCall · məxfi gold review</h1>
  <label>Annotator <input id="annotator" value="reviewer-a" autocomplete="off"></label>
  <span id="progress" class="privacy">0/0 saxlanıb</span>
  <select id="callSelect"></select>
  <button id="prev" class="secondary">← Əvvəlki</button><button id="next" class="secondary">Növbəti →</button>
  <button id="save">Gold-u saxla</button>
  <button id="reveal" class="secondary">Namizədləri göstər (gold-dan çıxarır)</button>
  <button id="adjudicate" class="secondary">Adjudication →</button>
</header>
<main>
  <div class="notice"><b>Blind production gold:</b> əvvəl audioya qulaq asıb mətni və rolu özünüz seçin. Model mətnləri və rol konsensusu default gizlidir. Namizədləri açmaq draftı assisted-review kimi işarələyir və onu production accuracy ölçümündən çıxarır. Audio və mətn xarici serverə göndərilmir.</div>
  <section class="card top">
    <div class="meta" id="meta"></div>
    <div><audio id="audio" controls preload="metadata"></audio><p><button id="playSpan" class="secondary">Seçilmiş intervalı səsləndir</button> <span id="status" class="status"></span></p></div>
  </section>
  <section class="card"><table><thead><tr><th>Zaman</th><th>Rol</th><th>Gold mətn</th><th>Model namizədləri</th><th>Bayraqlar</th><th>Əməl</th></tr></thead><tbody id="rows"></tbody></table></section>
</main>
<script>
const params=new URLSearchParams(location.search),token=params.get('token'),requestedAnnotator=params.get('annotator');let manifest,current=0,selectedRow=0,candidatesRevealed=false,draftTimer=null;
const $=id=>document.getElementById(id);const api=path=>path+(path.includes('?')?'&':'?')+'token='+encodeURIComponent(token||'');
async function init(){if(requestedAnnotator&&/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(requestedAnnotator))$('annotator').value=requestedAnnotator;const response=await fetch(api('/api/tasks'),{cache:'no-store'});if(!response.ok)throw new Error('Review sessiyası açılmadı');manifest=await response.json();manifest.calls.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.call_id;$('callSelect').append(o)});await refreshProgress();await render(0)}
async function refreshProgress(){if(!manifest)return;const annotator=$('annotator').value.trim();if(!annotator)return;try{const r=await fetch(api('/api/progress'),{cache:'no-store'});if(!r.ok)return;const body=await r.json(),saved=body.draft_counts?.[annotator]||0;$('progress').textContent=`${saved}/${manifest.call_count} saxlanıb`}catch(error){}}
function overlapText(segments,start,end){return segments.filter(s=>Math.min(end,s.end)>Math.max(start,s.start)).map(s=>s.text).join(' ').trim()}
function input(type,value,cls){const e=document.createElement('input');e.type=type;e.value=value;if(cls)e.className=cls;return e}
async function render(index){current=index;candidatesRevealed=false;document.body.classList.remove('show-candidates');$('reveal').textContent='Namizədləri göstər (gold-dan çıxarır)';$('callSelect').value=index;const call=manifest.calls[index];const rc=call.role_consensus;$('meta').innerHTML='';[call.call_id,`Müddət: ${call.audio_duration_sec.toFixed(1)} s`].forEach(line=>{const d=document.createElement('div');d.textContent=line;$('meta').append(d)});const modelMeta=document.createElement('div');modelMeta.className='candidate-content';[`Rol konsensusu: ${rc.decision}`,`Razılaşan model: ${rc.metrics.agreeing_models}/${rc.metrics.model_count}`,`Orta rol etibarı: ${(rc.metrics.mean_agreeing_role_confidence*100).toFixed(1)}%`].forEach((line,i)=>{const d=document.createElement('div');d.textContent=line;if(i===0)d.className=rc.decision==='accepted'?'good':'bad';modelMeta.append(d)});$('meta').append(modelMeta);$('audio').src=api('/api/audio/'+call.call_id);$('status').textContent='';$('rows').innerHTML='';call.review_rows.forEach((row,i)=>addRowElement(row,i));selectedRow=0;await loadExistingDraft();syncOverlapFlags()}
function draftKey(){const call=manifest.calls[current],annotator=$('annotator').value.trim();return `azcall-gold-draft-v1:${call.source_id}:${annotator}`}
function persistLocalDraft(){if(!manifest||!$('annotator').value.trim())return;syncOverlapFlags();const call=manifest.calls[current];try{localStorage.setItem(draftKey(),JSON.stringify({source_id:call.source_id,annotator:$('annotator').value.trim(),model_candidates_revealed:candidatesRevealed,segments:serializeRows()}))}catch(error){/* Server save remains available when browser storage is disabled. */}}
function scheduleLocalDraft(){clearTimeout(draftTimer);draftTimer=setTimeout(persistLocalDraft,150)}
function clearLocalDraft(){try{localStorage.removeItem(draftKey())}catch(error){}}
function restoreLocalDraft(){let body;try{body=JSON.parse(localStorage.getItem(draftKey())||'null')}catch(error){return false}const call=manifest.calls[current],annotator=$('annotator').value.trim();if(!body||body.source_id!==call.source_id||body.annotator!==annotator||!Array.isArray(body.segments))return false;$('rows').innerHTML='';body.segments.forEach((row,i)=>addRowElement({...row,_existingDraft:true},i));if(body.model_candidates_revealed)revealCandidates(true);$('status').textContent='Lokal qaralama bərpa edildi';$('status').className='status good';return true}
async function loadExistingDraft(){const annotator=$('annotator').value.trim();if(!annotator)return;const call=manifest.calls[current],r=await fetch(api('/api/gold/'+call.call_id+'?annotator='+encodeURIComponent(annotator)),{cache:'no-store'});if(r.status!==404){const body=await r.json();if(!r.ok){$('status').textContent='Draft yüklənmədi: '+body.error;$('status').className='status bad';return}$('rows').innerHTML='';body.segments.forEach((row,i)=>addRowElement({...row,_existingDraft:true},i));if(body.annotation_provenance?.model_candidates_revealed)revealCandidates(true);$('status').textContent='Mövcud draft bərpa edildi';$('status').className='status good'}restoreLocalDraft()}
function addRowElement(row,index,afterNode){const call=manifest.calls[current],tr=document.createElement('tr');tr.dataset.index=index;const time=document.createElement('td'),start=input('number',row.start),end=input('number',row.end);start.step=end.step='0.01';time.append(start,' – ',end);const roleTd=document.createElement('td'),role=document.createElement('select');role.className='role';[['','Rol seçin'],['operator','operator'],['customer','customer'],['system','system']].forEach(([v,label])=>{const o=document.createElement('option');o.value=v;o.textContent=label;if(row._existingDraft&&v===row.role)o.selected=true;role.append(o)});roleTd.append(role);const textTd=document.createElement('td'),text=document.createElement('textarea');text.value=row._existingDraft?(row.text||''):'';textTd.append(text);const candTd=document.createElement('td');candTd.className='candidate';const candidateContent=document.createElement('div');candidateContent.className='candidate-content';for(const name of manifest.model_names){const value=overlapText(call.candidates[name],Number(start.value),Number(end.value));const d=document.createElement('div'),b=document.createElement('button');b.className='secondary';b.textContent='Köçür '+name;b.type='button';b.onclick=()=>{text.value=value;text.focus();scheduleLocalDraft()};const span=document.createElement('span');span.textContent=value||'—';d.append(b,span);candidateContent.append(d)}candTd.append(candidateContent);const flags=document.createElement('td'),ov=document.createElement('input'),un=document.createElement('input');ov.type=un.type='checkbox';ov.checked=!!row._existingDraft&&!!row.overlap;ov.disabled=true;ov.title='Fərqli rolların kəsişən intervallarından avtomatik hesablanır';un.checked=!!row._existingDraft&&!!row.unintelligible;flags.append(ov,' overlap',document.createElement('br'),un,' anlaşılmır');const actions=document.createElement('td');actions.className='actions';const play=document.createElement('button'),add=document.createElement('button'),del=document.createElement('button');play.textContent='▶';add.textContent='＋';del.textContent='Sil';add.className=del.className='secondary';play.onclick=()=>playRange(Number(start.value),Number(end.value));add.onclick=()=>{const fresh={start:Number(end.value),end:Number(end.value)+1,text:'',overlap:false,unintelligible:false};addRowElement(fresh,0,tr);syncOverlapFlags();scheduleLocalDraft()};del.onclick=()=>{tr.remove();syncOverlapFlags();scheduleLocalDraft()};actions.append(play,add,del);tr.append(time,roleTd,textTd,candTd,flags,actions);tr.onclick=()=>{selectedRow=[...$('rows').children].indexOf(tr)};if(afterNode)afterNode.after(tr);else $('rows').append(tr)}
function playRange(start,end){const a=$('audio');a.currentTime=start;a.play();const stop=()=>{if(a.currentTime>=end){a.pause();a.removeEventListener('timeupdate',stop)}};a.addEventListener('timeupdate',stop)}
function serializeRows(){return [...$('rows').children].map(tr=>{const nums=tr.querySelectorAll('input[type=number]'),checks=tr.querySelectorAll('input[type=checkbox]');return{start:Number(nums[0].value),end:Number(nums[1].value),role:tr.querySelector('select').value,text:tr.querySelector('textarea').value.trim(),overlap:checks[0].checked,unintelligible:checks[1].checked}}).filter(row=>row.role||row.text||row.unintelligible).sort((a,b)=>a.start-b.start)}
function syncOverlapFlags(){const rows=[...$('rows').children].map(tr=>{const nums=tr.querySelectorAll('input[type=number]');return{tr,start:Number(nums[0].value),end:Number(nums[1].value),role:tr.querySelector('select').value}});rows.forEach((row,index)=>{const overlap=rows.some((other,otherIndex)=>otherIndex!==index&&row.role&&other.role&&row.role!==other.role&&Math.min(row.end,other.end)>Math.max(row.start,other.start));row.tr.querySelector('input[type=checkbox]').checked=overlap})}
function revealCandidates(restoring=false){if(!restoring&&!confirm('Bu draft production accuracy gold-u olmayacaq. Model namizədlərini yenə də açmaq istəyirsiniz?'))return;candidatesRevealed=true;document.body.classList.add('show-candidates');$('reveal').textContent='Namizədlər açılıb · assisted review'}
async function save(){const call=manifest.calls[current];syncOverlapFlags();persistLocalDraft();$('status').textContent='Saxlanır…';const response=await fetch(api('/api/gold/'+call.call_id),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({annotator:$('annotator').value.trim(),model_candidates_revealed:candidatesRevealed,segments:serializeRows()})});const body=await response.json();if(response.ok){clearLocalDraft();await refreshProgress()}$('status').textContent=response.ok?'Saxlandı: '+body.file:'Xəta: '+body.error+' · lokal qaralama qorundu';$('status').className='status '+(response.ok?'good':'bad')}
  $('callSelect').onchange=e=>render(Number(e.target.value));$('annotator').onchange=async()=>{await refreshProgress();await render(current)};$('prev').onclick=()=>render((current-1+manifest.calls.length)%manifest.calls.length);$('next').onclick=()=>render((current+1)%manifest.calls.length);$('save').onclick=save;$('playSpan').onclick=()=>{const tr=$('rows').children[selectedRow];if(tr){const n=tr.querySelectorAll('input[type=number]');playRange(Number(n[0].value),Number(n[1].value))}};
$('reveal').onclick=revealCandidates;
$('adjudicate').onclick=()=>{location.href=api('/adjudicate')};
$('rows').addEventListener('input',()=>{syncOverlapFlags();scheduleLocalDraft()});$('rows').addEventListener('change',()=>{syncOverlapFlags();scheduleLocalDraft()});
init().catch(error=>{$('status').textContent=error.message;$('status').className='status bad'});
</script>
</body></html>"""


ADJUDICATION_HTML = r"""<!doctype html>
<html lang="az"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AzCall məxfi adjudication</title><style>
:root{font-family:Inter,system-ui,sans-serif;color:#18201f;background:#f3f6f5}body{margin:0}header{position:sticky;top:0;z-index:3;background:#412b56;color:white;padding:12px 18px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}header h1{font-size:18px;margin:0 auto 0 0}button,input,select,textarea{font:inherit}button{border:0;border-radius:8px;padding:8px 10px;background:#6e448a;color:white;cursor:pointer}.secondary{background:#e7deed;color:#3c2850}main{max-width:1600px;margin:auto;padding:18px}.notice,.card{background:white;border:1px solid #ded7e4;border-radius:11px;padding:14px;margin-bottom:14px}.notice{background:#fff4cc}.top{display:grid;grid-template-columns:1fr 2fr;gap:18px}.good{color:#16705d;font-weight:700}.bad{color:#a13b2c;font-weight:700}audio{width:100%}table{width:100%;border-collapse:collapse}th,td{border-bottom:1px solid #e7e1eb;padding:7px;vertical-align:top;text-align:left}th{font-size:11px;text-transform:uppercase;color:#695b70}input[type=number]{width:72px}textarea{width:100%;min-height:58px;box-sizing:border-box}.draft{max-width:330px;font-size:13px;line-height:1.4}.draft button{font-size:11px;padding:3px 6px;margin-right:4px}.actions{white-space:nowrap}.actions button{display:block;margin-bottom:4px}.status{font-weight:700}@media(max-width:950px){.top{grid-template-columns:1fr}table,thead,tbody,tr,th,td{display:block}thead{display:none}tr{border-bottom:2px solid #d5cadc;padding:8px 0}td{border:0}}
</style></head><body><header><h1>AzCall · iki annotator adjudication</h1>
<label>A <input id="first" value="reviewer-a"></label><label>B <input id="second" value="reviewer-b"></label><label>Adjudicator <input id="adjudicator" value="reviewer-c"></label>
<select id="callSelect"></select><button id="load">Draft-ları yüklə</button><button id="save">Adjudicated gold saxla</button><button id="back" class="secondary">← Annotasiya</button></header>
<main><div class="notice"><b>Qayda:</b> A və B müstəqil annotator olmalıdır; adjudicator üçüncü şəxsdir. Sistem razılaşmanı göstərir, lakin final mətni özü seçmir.</div>
<section class="card top"><div id="meta"></div><div><audio id="audio" controls preload="metadata"></audio><p><span id="status" class="status"></span></p></div></section>
<section class="card"><table><thead><tr><th>Zaman</th><th>Final rol</th><th>Final mətn</th><th>Annotator A</th><th>Annotator B</th><th>Bayraqlar</th><th>Əməl</th></tr></thead><tbody id="rows"></tbody></table></section></main>
<script>
const token=new URLSearchParams(location.search).get('token');let manifest,current=0,pair=null;const $=id=>document.getElementById(id);const api=path=>path+(path.includes('?')?'&':'?')+'token='+encodeURIComponent(token||'');
async function init(){const r=await fetch(api('/api/tasks'),{cache:'no-store'});if(!r.ok)throw new Error('Sessiya açılmadı');manifest=await r.json();manifest.calls.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.call_id;$('callSelect').append(o)});current=0;setAudio()}
function setAudio(){const call=manifest.calls[current];$('audio').src=api('/api/audio/'+call.call_id)}function overlapText(segments,start,end){return segments.filter(s=>Math.min(end,s.end)>Math.max(start,s.start)).map(s=>s.text).join(' ').trim()}function overlapRole(segments,start,end){const s=segments.find(s=>Math.min(end,s.end)>Math.max(start,s.start));return s?s.role:'customer'}
async function loadPair(){current=Number($('callSelect').value);setAudio();$('status').textContent='Yüklənir…';const call=manifest.calls[current],query='?first='+encodeURIComponent($('first').value.trim())+'&second='+encodeURIComponent($('second').value.trim());const r=await fetch(api('/api/adjudication/'+call.call_id+query),{cache:'no-store'});const b=await r.json();if(!r.ok){$('status').textContent='Xəta: '+b.error;$('status').className='status bad';return}pair=b;$('rows').innerHTML='';pair.first.segments.forEach(s=>addRow(s));const m=pair.comparison.metrics;$('meta').innerHTML='';[`Qərar: ${pair.comparison.decision}`,`Token razılaşması: ${(m.token_agreement*100).toFixed(1)}%`,`Rol-token razılaşması: ${(m.role_token_agreement*100).toFixed(1)}%`,`Fərqli interval: ${m.disagreement_region_count} / ${m.disagreement_duration_sec.toFixed(1)} s`,`Rəqəmlər eyni: ${m.numeric_exact?'bəli':'xeyr'}`].forEach((x,i)=>{const d=document.createElement('div');d.textContent=x;if(i===0)d.className=pair.comparison.decision==='agreed'?'good':'bad';$('meta').append(d)});$('status').textContent='Draft-lar yükləndi';$('status').className='status good'}
function ninput(v){const e=document.createElement('input');e.type='number';e.step='0.01';e.value=v;return e}function addRow(s,after){const tr=document.createElement('tr'),time=document.createElement('td'),start=ninput(s.start),end=ninput(s.end);time.append(start,' – ',end);const roleTd=document.createElement('td'),role=document.createElement('select');['operator','customer','system'].forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;if(v===s.role)o.selected=true;role.append(o)});roleTd.append(role);const textTd=document.createElement('td'),text=document.createElement('textarea');text.value=s.text||'';textTd.append(text);const aTd=document.createElement('td'),bTd=document.createElement('td');aTd.className=bTd.className='draft';const aText=s.text||'',bText=pair?overlapText(pair.second.segments,Number(start.value),Number(end.value)):'';for(const [td,label,value] of [[aTd,'A →',aText],[bTd,'B →',bText]]){const btn=document.createElement('button'),span=document.createElement('span');btn.className='secondary';btn.textContent=label;btn.onclick=()=>{text.value=value;text.focus()};span.textContent=value||'—';td.append(btn,span)}const flags=document.createElement('td'),ov=document.createElement('input'),un=document.createElement('input');ov.type=un.type='checkbox';ov.checked=!!s.overlap;un.checked=!!s.unintelligible;flags.append(ov,' overlap',document.createElement('br'),un,' anlaşılmır');const act=document.createElement('td');act.className='actions';const play=document.createElement('button'),add=document.createElement('button'),del=document.createElement('button');play.textContent='▶';add.textContent='＋';del.textContent='Sil';add.className=del.className='secondary';play.onclick=()=>playRange(Number(start.value),Number(end.value));add.onclick=()=>addRow({start:Number(end.value),end:Number(end.value)+1,role:overlapRole(pair.second.segments,Number(end.value),Number(end.value)+1),text:'',overlap:false,unintelligible:false},tr);del.onclick=()=>tr.remove();act.append(play,add,del);tr.append(time,roleTd,textTd,aTd,bTd,flags,act);if(after)after.after(tr);else $('rows').append(tr)}
function playRange(start,end){const a=$('audio');a.currentTime=start;a.play();const stop=()=>{if(a.currentTime>=end){a.pause();a.removeEventListener('timeupdate',stop)}};a.addEventListener('timeupdate',stop)}function segments(){return [...$('rows').children].map(tr=>{const n=tr.querySelectorAll('input[type=number]'),c=tr.querySelectorAll('input[type=checkbox]');return{start:Number(n[0].value),end:Number(n[1].value),role:tr.querySelector('select').value,text:tr.querySelector('textarea').value.trim(),overlap:c[0].checked,unintelligible:c[1].checked}}).sort((a,b)=>a.start-b.start)}
async function save(){if(!pair){$('status').textContent='Əvvəl draft-ları yükləyin';return}const call=manifest.calls[current],payload={first_annotator:$('first').value.trim(),second_annotator:$('second').value.trim(),adjudicator:$('adjudicator').value.trim(),segments:segments()};$('status').textContent='Saxlanır…';const r=await fetch(api('/api/adjudication/'+call.call_id),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const b=await r.json();$('status').textContent=r.ok?'Saxlandı: '+b.file:'Xəta: '+b.error;$('status').className='status '+(r.ok?'good':'bad')}
$('callSelect').onchange=()=>{current=Number($('callSelect').value);pair=null;$('rows').innerHTML='';setAudio()};$('load').onclick=loadPair;$('save').onclick=save;$('back').onclick=()=>{location.href=api('/')};init().catch(e=>{$('status').textContent=e.message;$('status').className='status bad'});
</script></body></html>"""


def normalize_review_overlaps(segments: object) -> object:
    """Derive overlap flags from simultaneous segments with different roles."""
    if not isinstance(segments, list):
        return segments
    normalized = [dict(segment) if isinstance(segment, dict) else segment for segment in segments]
    normalized = [
        segment
        for segment in normalized
        if not (
            isinstance(segment, dict)
            and not str(segment.get("role", "")).strip()
            and not str(segment.get("text", "")).strip()
            and not bool(segment.get("unintelligible"))
        )
    ]
    intervals: list[tuple[int, float, float, str]] = []
    for index, segment in enumerate(normalized):
        if not isinstance(segment, dict):
            continue
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError):
            continue
        role = str(segment.get("role", "")).strip().lower()
        if end > start and role:
            intervals.append((index, start, end, role))
    for index, start, end, role in intervals:
        normalized[index]["overlap"] = any(
            other_index != index
            and other_role != role
            and min(end, other_end) > max(start, other_start)
            for other_index, other_start, other_end, other_role in intervals
        )
    return normalized


def build_gold(call: dict, payload: dict) -> dict:
    gold = {
        "schema_version": 2,
        "annotation_guideline_version": 2,
        "source_id": call["source_id"],
        "annotator": str(payload.get("annotator", "")).strip(),
        "review_status": "draft",
        "annotation_provenance": {
            "workflow": "blind_text_and_role_v2",
            "presegmented_timestamps": True,
            "model_candidates_revealed": bool(
                payload.get("model_candidates_revealed", False)
            ),
        },
        "segments": normalize_review_overlaps(payload.get("segments")),
    }
    validate_gold(gold)
    return gold


def safe_annotator_id(value: object) -> str:
    annotator = str(value or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}", annotator):
        raise ValueError(
            "Annotator ID must be 2-64 characters using letters, digits, dot, dash or underscore"
        )
    return annotator


def load_draft(packet_dir: Path, annotator: str, call_id: str) -> dict:
    annotator = safe_annotator_id(annotator)
    path = packet_dir / "gold" / "drafts" / annotator / f"{call_id}.json"
    if not path.is_file():
        raise ValueError(f"Draft is unavailable for {annotator}/{call_id}")
    draft = json.loads(path.read_text(encoding="utf-8"))
    validate_gold(draft)
    if draft.get("annotator") != annotator:
        raise ValueError("Draft annotator does not match its directory")
    return draft


def create_review_server(
    packet_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, str]:
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("Review server may only bind to a loopback host")
    packet_dir = packet_dir.resolve()
    manifest_path = packet_dir / "tasks.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("private") is not True:
        raise ValueError("Review packet must be marked private")
    calls = {call["call_id"]: call for call in manifest.get("calls", [])}
    token = secrets.token_urlsafe(24)
    dashboard_origins = {
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _authorized(self) -> bool:
            query = parse_qs(urlparse(self.path).query)
            return secrets.compare_digest(query.get("token", [""])[0], token)

        def _headers(
            self,
            status: int,
            content_type: str,
            length: int,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            origin = self.headers.get("Origin")
            if origin in dashboard_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
                self.send_header(
                    "Access-Control-Expose-Headers",
                    "Accept-Ranges, Content-Length, Content-Range",
                )
                self.send_header("Vary", "Origin")
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()

        def _send_json(self, status: int, value: dict) -> None:
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self._headers(status, "application/json; charset=utf-8", len(body))
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            origin = self.headers.get("Origin")
            if origin not in dashboard_origins:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "origin not allowed"})
                return
            self._headers(HTTPStatus.NO_CONTENT, "text/plain; charset=utf-8", 0)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/session":
                origin = self.headers.get("Origin")
                if origin not in dashboard_origins:
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "dashboard origin required"},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"token": token})
                return
            if parsed.path == "/" and self._authorized():
                body = REVIEW_HTML.encode("utf-8")
                self._headers(HTTPStatus.OK, "text/html; charset=utf-8", len(body))
                self.wfile.write(body)
                return
            if parsed.path == "/adjudicate" and self._authorized():
                body = ADJUDICATION_HTML.encode("utf-8")
                self._headers(HTTPStatus.OK, "text/html; charset=utf-8", len(body))
                self.wfile.write(body)
                return
            if not self._authorized():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid session"})
                return
            if parsed.path == "/api/tasks":
                self._send_json(HTTPStatus.OK, manifest)
                return
            if parsed.path == "/api/progress":
                drafts_root = packet_dir / "gold" / "drafts"
                draft_counts: dict[str, int] = {}
                blind_draft_counts: dict[str, int] = {}
                assisted_draft_counts: dict[str, int] = {}
                quality_review_call_ids: dict[str, list[str]] = {}
                quality_warnings: dict[str, dict[str, list[dict]]] = {}
                if drafts_root.is_dir():
                    for directory in drafts_root.iterdir():
                        if not directory.is_dir():
                            continue
                        total = 0
                        blind = 0
                        annotator_quality_warnings: dict[str, list[dict]] = {}
                        confirmed = confirmed_quality_call_ids(
                            packet_dir,
                            annotator=directory.name,
                            known_call_ids=set(calls),
                        )
                        for call_id, call in calls.items():
                            path = directory / f"{call_id}.json"
                            if not path.is_file():
                                continue
                            try:
                                draft = json.loads(path.read_text(encoding="utf-8"))
                                validate_gold(draft)
                            except (OSError, ValueError, json.JSONDecodeError):
                                continue
                            if (
                                draft.get("source_id") != call.get("source_id")
                                or draft.get("annotator") != directory.name
                                or draft.get("review_status") != "draft"
                            ):
                                continue
                            total += 1
                            audit = audit_gold_quality(draft, task=call)
                            if audit["warnings"] and call_id not in confirmed:
                                annotator_quality_warnings[call_id] = audit["warnings"]
                            provenance = draft.get("annotation_provenance")
                            blind += int(
                                isinstance(provenance, dict)
                                and provenance.get("workflow")
                                == "blind_text_and_role_v2"
                                and provenance.get("model_candidates_revealed")
                                is False
                            )
                        draft_counts[directory.name] = total
                        blind_draft_counts[directory.name] = blind
                        assisted_draft_counts[directory.name] = total - blind
                        quality_review_call_ids[directory.name] = sorted(
                            annotator_quality_warnings
                        )
                        quality_warnings[directory.name] = dict(
                            sorted(annotator_quality_warnings.items())
                        )
                adjudicated_root = packet_dir / "gold" / "adjudicated"
                adjudicated_count = 0
                production_adjudicated_count = 0
                if adjudicated_root.is_dir():
                    for call_id, call in calls.items():
                        path = adjudicated_root / f"{call_id}.json"
                        if not path.is_file():
                            continue
                        try:
                            gold = json.loads(path.read_text(encoding="utf-8"))
                            validate_gold(gold)
                        except (OSError, ValueError, json.JSONDecodeError):
                            continue
                        if gold.get("source_id") != call.get("source_id"):
                            continue
                        adjudicated_count += 1
                        production_adjudicated_count += int(
                            is_production_gold(gold)
                        )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "call_count": len(calls),
                        "draft_counts": draft_counts,
                        "blind_draft_counts": blind_draft_counts,
                        "assisted_draft_counts": assisted_draft_counts,
                        "quality_review_call_ids": quality_review_call_ids,
                        "quality_warnings": quality_warnings,
                        "adjudicated_count": adjudicated_count,
                        "production_adjudicated_count": (
                            production_adjudicated_count
                        ),
                    },
                )
                return
            gold_prefix = "/api/gold/"
            if parsed.path.startswith(gold_prefix):
                call = calls.get(parsed.path[len(gold_prefix) :])
                if call is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown call"})
                    return
                query = parse_qs(parsed.query)
                try:
                    draft = load_draft(
                        packet_dir,
                        query.get("annotator", [""])[0],
                        call["call_id"],
                    )
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    status = (
                        HTTPStatus.NOT_FOUND
                        if "unavailable" in str(error)
                        else HTTPStatus.BAD_REQUEST
                    )
                    self._send_json(status, {"error": str(error)})
                    return
                self._send_json(HTTPStatus.OK, draft)
                return
            adjudication_prefix = "/api/adjudication/"
            if parsed.path.startswith(adjudication_prefix):
                call = calls.get(parsed.path[len(adjudication_prefix) :])
                if call is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown call"})
                    return
                query = parse_qs(parsed.query)
                try:
                    first = load_draft(
                        packet_dir, query.get("first", [""])[0], call["call_id"]
                    )
                    second = load_draft(
                        packet_dir, query.get("second", [""])[0], call["call_id"]
                    )
                    comparison = compare_annotations(call, first, second)
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "call_id": call["call_id"],
                        "comparison": comparison.to_dict(),
                        "first": first,
                        "second": second,
                    },
                )
                return
            prefix = "/api/audio/"
            if parsed.path.startswith(prefix):
                call = calls.get(parsed.path[len(prefix) :])
                if call is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown call"})
                    return
                audio_path = (packet_dir / call["audio_file"]).resolve()
                if packet_dir not in audio_path.parents or not audio_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "audio unavailable"})
                    return
                content_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
                total_size = audio_path.stat().st_size
                start = 0
                end = total_size - 1
                status = HTTPStatus.OK
                range_header = self.headers.get("Range")
                if range_header:
                    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                    try:
                        if not match or not any(match.groups()):
                            raise ValueError
                        first, last = match.groups()
                        if first:
                            start = int(first)
                            end = int(last) if last else total_size - 1
                        else:
                            suffix_length = int(last)
                            if suffix_length <= 0:
                                raise ValueError
                            start = max(0, total_size - suffix_length)
                            end = total_size - 1
                        if start >= total_size or end < start:
                            raise ValueError
                        end = min(end, total_size - 1)
                    except ValueError:
                        self._headers(
                            HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                            content_type,
                            0,
                            {
                                "Accept-Ranges": "bytes",
                                "Content-Range": f"bytes */{total_size}",
                            },
                        )
                        return
                    status = HTTPStatus.PARTIAL_CONTENT

                length = max(0, end - start + 1)
                headers = {"Accept-Ranges": "bytes"}
                if status == HTTPStatus.PARTIAL_CONTENT:
                    headers["Content-Range"] = f"bytes {start}-{end}/{total_size}"
                self._headers(status, content_type, length, headers)
                with audio_path.open("rb") as audio:
                    audio.seek(start)
                    body = audio.read(length)
                self.wfile.write(body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if not self._authorized():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid session"})
                return
            adjudication_prefix = "/api/adjudication/"
            if parsed.path.startswith(adjudication_prefix):
                call = calls.get(parsed.path[len(adjudication_prefix) :])
                if call is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown call"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 2_000_000:
                        raise ValueError("Invalid request size")
                    payload = json.loads(self.rfile.read(length))
                    first_name = safe_annotator_id(payload.get("first_annotator"))
                    second_name = safe_annotator_id(payload.get("second_annotator"))
                    adjudicator = safe_annotator_id(payload.get("adjudicator"))
                    first = load_draft(packet_dir, first_name, call["call_id"])
                    second = load_draft(packet_dir, second_name, call["call_id"])
                    comparison = compare_annotations(call, first, second)
                    gold = build_adjudicated_gold(
                        call,
                        first,
                        second,
                        adjudicator=adjudicator,
                        segments=payload.get("segments"),
                    )
                    gold["adjudication_audit"] = comparison.to_dict()
                    destination_dir = packet_dir / "gold" / "adjudicated"
                    destination_dir.mkdir(parents=True, exist_ok=True)
                    destination = destination_dir / f"{call['call_id']}.json"
                    temporary = destination.with_suffix(".json.tmp")
                    temporary.write_text(
                        json.dumps(gold, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    temporary.replace(destination)
                except (ValueError, TypeError, json.JSONDecodeError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {"file": destination.relative_to(packet_dir).as_posix()},
                )
                return

            prefix = "/api/gold/"
            call = calls.get(parsed.path[len(prefix) :]) if parsed.path.startswith(prefix) else None
            if call is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown call"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2_000_000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                annotator = safe_annotator_id(payload.get("annotator"))
                payload["annotator"] = annotator
                gold = build_gold(call, payload)
                destination_dir = packet_dir / "gold" / "drafts" / annotator
                destination_dir.mkdir(parents=True, exist_ok=True)
                destination = destination_dir / f"{call['call_id']}.json"
                temporary = destination.with_suffix(".json.tmp")
                temporary.write_text(
                    json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                temporary.replace(destination)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return
            self._send_json(
                HTTPStatus.OK,
                {"file": destination.relative_to(packet_dir).as_posix()},
            )

    server = ThreadingHTTPServer((host, port), Handler)
    return server, token


def serve_review_packet(
    packet_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    server, token = create_review_server(packet_dir, host=host, port=port)
    print(f"AzCall private review: http://{host}:{server.server_port}/?token={token}")
    print("Audio and transcripts remain local. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
