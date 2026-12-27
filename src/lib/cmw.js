export const cmwModes = ['t005_embed', 't005_recover'];

export function cmwPath(id, section = '') {
  return '#/methods/' + id + (section ? '/' + section : '');
}

export function cmwRoute(route) {
  const match = route.match(/^\/methods\/(t005_embed|t005_recover)(?:\/(process|paper))?$/);
  return match && { id: match[1], section: match[2] || '' };
}

export function coverage(hits, range) {
  const detected = hits.reduce((sum, hit) => sum + Number(hit), 0);
  if (!range) return { detected, iou: null };
  const [start, end] = range;
  const matched = hits.slice(start, end).filter(Boolean).length;
  return { detected, iou: matched / (end - start + detected - matched) };
}
