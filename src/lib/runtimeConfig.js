import { safeUrl } from './contract.js';

// Only A076 is redirected; the shared course platform's other methods are unchanged.
export function withRuntimeEndpoint(method, endpoint) {
  if (method.id !== 'a076_audio_watermark' || !endpoint) return method;
  return { ...method, adapter: { ...method.adapter, endpoint: safeUrl(endpoint) } };
}
