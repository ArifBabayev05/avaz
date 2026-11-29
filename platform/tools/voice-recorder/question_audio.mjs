// Preserve the browser's original sample rate. No lossy codec or denoising.
export function encodeWav(samples, rate) {
  if (!(samples instanceof Float32Array) || !samples.length || !Number.isInteger(rate) || rate < 16000 || rate > 192000) throw new Error('Yanlış səs formatı');
  const buffer = new ArrayBuffer(44 + samples.length * 2), view = new DataView(buffer);
  const text = (offset, value) => [...value].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE'); text(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) throw new Error('Səsdə etibarsız rəqəm var');
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(s < 0 ? s * 32768 : s * 32767), true);
  }
  return buffer;
}

export function inspectSamples(samples, rate) {
  let peak = 0, clipped = 0, energy = 0;
  for (const sample of samples) {
    peak = Math.max(peak, Math.abs(sample));
    if (Math.abs(sample) >= .999) clipped++;
    energy += sample * sample;
  }
  return {sample_rate: rate, seconds: samples.length / rate, peak,
    rms: Math.sqrt(energy / Math.max(1, samples.length)), clipped_fraction: clipped / Math.max(1, samples.length)};
}
