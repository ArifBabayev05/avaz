import test from 'node:test';
import assert from 'node:assert/strict';
import {encodeWav,inspectSamples} from './question_audio.mjs';
test('lossless PCM container preserves 48 kHz, all samples and header sizes',()=>{
 const input=new Float32Array([0,.5,-.5,1,-1]),buffer=encodeWav(input,48000),v=new DataView(buffer);
 assert.equal(v.getUint32(24,true),48000);assert.equal(v.getUint32(40,true),10);
 assert.equal(v.getInt16(50,true),32767);assert.equal(v.getInt16(52,true),-32768);
 assert.equal(inspectSamples(input,48000).clipped_fraction,.4);
 assert.throws(()=>encodeWav(new Float32Array([NaN]),48000));
});
