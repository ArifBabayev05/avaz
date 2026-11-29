import {encodeWav, inspectSamples} from './question_audio.mjs';
const $ = id => document.getElementById(id);
const names = {DECL:'Xəbər cümləsi',Q_YN:'Hə / yox sualı',Q_WH:'Məlumat soruşan sual',Q_ALT:'İki variant arasında seçim',Q_TAG:'Təsdiq istəyən sual',REPLY:'Operatorun cavabı (2-3 cümlə)',WARM:'İsti, empatik cümlə',Q_ECHO:'Eşitdiyinə təəccüblə reaksiya'};
let state, index = 0, mode = 'idle', blob = null, blobURL = null, settings = {}, recording;
let heard = false;
const status = (message, error=false) => {$('status').textContent=message; $('status').dataset.error=String(error);};
async function api(path, payload) {
  const response = await fetch(path, payload ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)} : {});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Sorğu alınmadı');
  return result;
}
function controls() {
  const active = mode !== 'idle';
  for (const id of ['choose','prev','next','consent']) $(id).disabled=active;
  $('record').disabled = (mode !== 'idle' && mode !== 'recording') || !$('consent').checked;
  $('save').disabled = active || !blob || !heard || !$('checked').checked || !$('consent').checked;
  $('checked').disabled = active || !blob || !heard;
  $('record').classList.toggle('recording', mode === 'recording');
  $('record').textContent = mode === 'recording' ? '■ Dayandır' : blob ? '● Yenidən yaz' : '● Səsi yaz';
}
function render() {
  const prompt = state.prompts[index];
  $('text').textContent = prompt.text;
  $('context').textContent = 'Vəziyyət: ' + prompt.context;
  $('type').textContent = `${index+1} / ${state.prompts.length} · ${names[prompt.type]}`;
  $('choose').replaceChildren(...state.prompts.map((p,i)=>new Option(`${state.latest[p.id]?'✓ ':''}${i+1}. ${names[p.type]}`,String(i))));
  $('choose').value=String(index);
  $('count').textContent=`${state.completed} / ${state.prompts.length} saxlanılıb`;
  $('takes').textContent=`${state.takes} take`;
  $('progress').style.width=100*state.completed/state.prompts.length+'%';
  blob = null; heard = false; $('checked').checked=false;
  $('playback').pause();
  if (blobURL) URL.revokeObjectURL(blobURL);
  blobURL=null;
  const latest=state.latest[prompt.id];
  $('playback').hidden=!latest;
  if (latest) $('playback').src=`/api/audio/${latest.id}`;
  else {$('playback').removeAttribute('src'); $('playback').load();}
  $('download').hidden=!latest;
  if (latest) {$('download').href=`/api/audio/${latest.id}`; $('download').download=prompt.id+'.wav';}
  $('timer').textContent='0:00'; $('level').style.width='0';
  controls();
}
async function begin() {
  mode='starting'; controls(); $('playback').pause();
  let stream, ctx, source, tap, mute;
  try {
    stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
    ctx=new AudioContext(); await ctx.resume();
    await ctx.audioWorklet.addModule('/question_worklet.js');
    source=ctx.createMediaStreamSource(stream); tap=new AudioWorkletNode(ctx,'question-capture');
    mute=ctx.createGain(); mute.gain.value=0;
    source.connect(tap); tap.connect(mute); mute.connect(ctx.destination);
    const rate=ctx.sampleRate, chunks=[]; let resolveStopped;
    const stopped=new Promise(resolve=>{resolveStopped=resolve;});
    settings=stream.getAudioTracks()[0].getSettings();
    tap.port.onmessage=({data})=>{
      if (data.stopped) {resolveStopped(); return;}
      if (!data.samples) return;
      chunks.push(data.samples);
      let peak=0; for (const s of data.samples) peak=Math.max(peak,Math.abs(s));
      $('level').style.width=Math.min(100,peak*140)+'%';
      $('level').style.background=peak>.98?'#c73232':'#648c29';
    };
    const started=performance.now();
    blob=null; heard=false; $('checked').checked=false; $('playback').hidden=true; $('download').hidden=true;
    recording={stream,ctx,source,tap,mute,chunks,rate,stopped,started};
    recording.tick=setInterval(()=>{
      const seconds=Math.floor((performance.now()-started)/1000);
      $('timer').textContent=`${Math.floor(seconds/60)}:${String(seconds%60).padStart(2,'0')}`;
    },100);
    recording.limit=setTimeout(()=>finish().catch(e=>status(e.message,true)),29000);
    mode='recording'; controls();
    $('format').textContent=`${(rate/1000).toFixed(1)} kHz · mono PCM16 WAV`;
    status('Yazılır. Cümləni təbii de, sonra Dayandır düyməsinə bas.');
  } catch(error) {
    stream?.getTracks().forEach(t=>t.stop());
    if (ctx && ctx.state !== 'closed') await ctx.close();
    mode='idle'; controls(); status('Mikrofon açılmadı: '+error.message,true);
  }
}
async function finish() {
  if (mode !== 'recording') return;
  mode='stopping'; controls();
  const r=recording; clearInterval(r.tick); clearTimeout(r.limit);
  r.tap.port.postMessage('stop');
  try {await Promise.race([r.stopped,new Promise((_,reject)=>setTimeout(()=>reject(new Error('Audio tamamlanmadı; yenidən yazın')),2000))]);}
  finally {r.stream.getTracks().forEach(t=>t.stop()); r.source.disconnect(); r.tap.disconnect(); r.mute.disconnect(); await r.ctx.close(); recording=null; mode='idle'; controls();}
  const samples=new Float32Array(r.chunks.reduce((n,c)=>n+c.length,0)); let offset=0;
  for (const c of r.chunks) {samples.set(c,offset); offset+=c.length;}
  const info=inspectSamples(samples,r.rate);
  if (info.seconds<.6 || info.rms<.003 || info.peak<.02 || info.clipped_fraction>.001) {
    status('Səs çox qısa, zəif və ya kəsilmişdir. Mikrofon məsafəsini yoxlayıb yenidən yaz.',true); return;
  }
  blob=new Blob([encodeWav(samples,r.rate)],{type:'audio/wav'});
  if (blobURL) URL.revokeObjectURL(blobURL);
  blobURL=URL.createObjectURL(blob); heard=false; $('checked').checked=false;
  $('playback').src=blobURL; $('playback').hidden=false;
  $('download').href=blobURL; $('download').download=state.prompts[index].id+'.wav'; $('download').hidden=false;
  controls(); status(`${info.seconds.toFixed(1)} saniyə yazıldı. Dinlə, bəyənsən təsdiqləyib saxla.`);
}
async function save() {
  if ($('save').disabled) return;
  mode='saving'; controls();
  try {
    const wavBase64=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=reject;reader.readAsDataURL(blob);});
    await api('/api/save',{prompt_id:state.prompts[index].id,prompts_sha256:state.prompts_sha256,consent:$('consent').checked,
      self_checked:heard&&$('checked').checked,wav_base64:wavBase64,capture_settings:settings});
    state=await api('/api/state');
    const next=state.prompts.findIndex((p,i)=>i>index&&!state.latest[p.id]);
    const unfinished=state.prompts.findIndex(p=>!state.latest[p.id]);
    index=next>=0?next:unfinished>=0?unfinished:index;
    mode='idle'; render();
    status(state.completed===state.prompts.length?'Hamısı saxlanıldı. Çox sağ ol! Yazılar kompüterdədir, buradan götürüb yoxlayacağam.':'Saxlanıldı. Növbəti cümlə hazırdır.');
  } catch(error) {mode='idle'; controls(); status(error.message,true);}
}
$('record').onclick=()=>{if (mode==='recording') finish().catch(e=>status(e.message,true)); else if(mode==='idle') begin();};
$('save').onclick=save;
$('playback').onended=()=>{if(blob){heard=true;controls();}};
$('checked').onchange=controls; $('consent').onchange=controls;
function navigate(i){if(mode==='idle'){index=Math.max(0,Math.min(state.prompts.length-1,i));render();status(state.latest[state.prompts[index].id]?'Bu cümlə saxlanılıb. Dinləyə və istəsən əlavə take yaza bilərsən.':'Cümlə hazırdır.');}}
$('choose').onchange=()=>navigate(Number($('choose').value));
$('prev').onclick=()=>navigate(index-1); $('next').onclick=()=>navigate(index+1);
window.addEventListener('pagehide',()=>recording?.stream.getTracks().forEach(t=>t.stop()));
try {state=await api('/api/state');index=Math.max(0,state.prompts.findIndex(p=>!state.latest[p.id]));render();}
catch(error){status('Səhifə yüklənmədi: '+error.message,true);}
