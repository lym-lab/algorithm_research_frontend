export function Selection({data}){
  if(!data)return null;
  const {reference_frames:ref,frames,selected_index:best,frame_ms:ms}=data;
  const seconds=n=>(n*ms/1000).toFixed(2);
  return <section className="length-result" aria-live="polite">
    <div><strong>句长筛选</strong><span>参考 {seconds(ref)} 秒</span></div>
    <div>{frames.map((n,i)=><div key={i} data-win={i===best}>
      <small>{i===best?'已选':'候选'} {i+1}</small>
      <b>{seconds(n)} s</b>
    </div>)}</div>
    <small>与参考句长相差 {seconds(Math.abs(frames[best]-ref))} 秒</small>
  </section>;
}
