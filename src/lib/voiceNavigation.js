export const voiceId = 'n019';
export const voiceRoutes = ['/methods/n019','/methods/n019/process','/methods/n019/paper'];

export function resolveMethod(route) {
  const section = voiceRoutes.indexOf(route.replace(/^\/methods\/du-orig-nt(?=\/|$)/, '/methods/n019'));
  if (section >= 0) return {id: voiceId, section};
  const match = route.match(/^\/methods\/([a-z0-9_]+)$/);
  return {id: match?.[1], section: 0};
}

export function switchPosition(position, duration) {
  return Math.max(0, Math.min(position, duration - 1/16000));
}
